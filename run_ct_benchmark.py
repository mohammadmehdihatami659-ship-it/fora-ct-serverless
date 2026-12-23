#!/usr/bin/env python3
"""Timed wrapper around the official FORA CT inference pipeline (--no-report).

Calls the exact functions from inference/ct/ct_inputs.py and ct_pipeline.py
while recording per-stage wall-clock runtime, peak GPU VRAM, and GPU metadata
into timings.json alongside result.json.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shlex
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _poll_nvidia_smi(interval: float, stop_evt: threading.Event, stats: dict) -> None:
    import subprocess
    while not stop_evt.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total,name", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                first = out.splitlines()[0].split(",")
                used_mb = float(first[0].strip())
                total_mb = float(first[1].strip())
                stats["gpu_name"] = first[2].strip()
                stats["gpu_total_mib"] = total_mb
                stats["peak_vram_mib"] = max(stats.get("peak_vram_mib", 0.0), used_mb)
        except Exception:
            pass
        stop_evt.wait(interval)


def main() -> None:
    p = argparse.ArgumentParser(description="Timed FORA CT --no-report runner")
    p.add_argument("--fora-root", type=Path, default=Path("/workspace/FORA"))
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--timings", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--cads-command", required=True)
    p.add_argument("--measurements", choices=["on", "off"], default="on")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    infer_ct_dir = args.fora_root.resolve() / "inference" / "ct"
    sys.path.insert(0, str(infer_ct_dir))
    sys.path.insert(0, str(args.fora_root.resolve()))

    import torch
    import ct_inputs
    import ct_pipeline
    import infer as ct_infer

    config_json = json.loads((args.fora_root / "inference" / "configs" / "ct.json").read_text())
    assets = ct_pipeline.Assets(args.weights, config_json)
    work = ct_infer.check_work(args.work)

    vram_stats: dict = {"peak_vram_mib": 0.0}
    stop_evt = threading.Event()
    poller = threading.Thread(target=_poll_nvidia_smi, args=(0.5, stop_evt, vram_stats), daemon=True)
    poller.start()

    stages: list[dict] = []
    t_total0 = time.time()

    try:
        # 1. DICOM reading & NIfTI staging
        t0 = time.time()
        data = ct_inputs.prepare_input(args.study.resolve(), work)
        stages.append({"stage": "1. DICOM Prep & NIfTI Resampling", "seconds": round(time.time() - t0, 2)})

        # 2. CADS 9-task whole-body organ segmentation (shared across same-acquisition reconstructions)
        t0 = time.time()
        if data["needs_cads"]:
            cads_map: list[int] | None = None
            summary_path = args.study.resolve().parent / "series_summary.json"
            if summary_path.exists():
                try:
                    cads_map = json.loads(summary_path.read_text(encoding="utf-8")).get("selected_cads_map")
                except Exception:
                    cads_map = None

            if isinstance(cads_map, list) and len(cads_map) == len(data["series"]):
                for idx, canon_idx in enumerate(cads_map):
                    if canon_idx != idx:
                        link_path = work / "cads_in" / f"series{idx:03d}.nii.gz"
                        if link_path.exists() or link_path.is_symlink():
                            link_path.unlink()

            cads_args = list(config_json["cads"]["args"])
            cpu_cnt = min(8, os.cpu_count() or 4)
            os.environ.setdefault("OMP_NUM_THREADS", str(cpu_cnt))
            for k in range(len(cads_args) - 1):
                if cads_args[k] in ("-np", "-ns"):
                    cads_args[k + 1] = str(cpu_cnt)

            ct_pipeline.run_cads(work, shlex.split(args.cads_command), cads_args)

            if isinstance(cads_map, list) and len(cads_map) == len(data["series"]):
                import nibabel as nib
                import numpy as np
                from scipy.ndimage import affine_transform

                def _copy_or_resample_task(job_args: tuple[int, int, int]) -> None:
                    sec_idx, canon_idx, task_id = job_args
                    found = sorted((work / "cads_out").rglob(f"*series{canon_idx:03d}*part_{task_id}*.nii.gz"))
                    if not found:
                        found = sorted((work / "cads_out").rglob(f"*series{canon_idx:03d}*{task_id}*.nii.gz"))
                    if not found:
                        return
                    src_img = nib.load(str(found[0]))
                    tgt_img = nib.load(str(work / f"raw_{sec_idx:03d}.nii.gz"))
                    tgt_shape = tuple(tgt_img.shape[:3])
                    tgt_aff = np.asarray(tgt_img.affine, dtype=np.float64)
                    src_aff = np.asarray(src_img.affine, dtype=np.float64)

                    if tuple(src_img.shape[:3]) == tgt_shape and np.allclose(src_aff, tgt_aff, rtol=0, atol=1e-3):
                        out_arr = np.asarray(src_img.dataobj, dtype=np.uint8)
                    else:
                        src_arr = np.asarray(src_img.dataobj, dtype=np.uint8)
                        M = np.linalg.inv(src_aff) @ tgt_aff
                        out_arr = affine_transform(
                            src_arr,
                            M[:3, :3],
                            offset=M[:3, 3],
                            output_shape=tgt_shape,
                            order=0,
                            mode="constant",
                            cval=0,
                            output=np.uint8,
                        )
                    out_dir_sec = work / "cads_out" / f"series{sec_idx:03d}"
                    out_dir_sec.mkdir(parents=True, exist_ok=True)
                    out_file = out_dir_sec / f"series{sec_idx:03d}_part_{task_id}.nii.gz"
                    out_nii = nib.Nifti1Image(out_arr, tgt_aff)
                    with gzip.open(out_file, "wb", compresslevel=1) as gzf:
                        gzf.write(out_nii.to_bytes())

                copy_jobs = [
                    (idx, canon_idx, task_id)
                    for idx, canon_idx in enumerate(cads_map)
                    if canon_idx != idx
                    for task_id in range(551, 560)
                ]
                if copy_jobs:
                    with ThreadPoolExecutor(max_workers=min(4, len(copy_jobs))) as pool:
                        list(pool.map(_copy_or_resample_task, copy_jobs))
        stages.append({"stage": "2. CADS Organ Segmentation (9 tasks / 167 structures)", "seconds": round(time.time() - t0, 2)})

        device = ct_infer.select_device(args.device)
        ct_pipeline.set_numerics("classifier", assets)
        config_path, mil_config = ct_pipeline.mil_config(assets, work)

        # 3. 3D DINOv3 ViT-L Encoder + Region Bit Mapping
        t0 = time.time()
        case = ct_pipeline.extract(data, work, assets, mil_config, device)
        stages.append({"stage": "3. 3D ViT-L Encoder (Blocks 1-23) & Token Caching", "seconds": round(time.time() - t0, 2)})

        # 4. Organ-Routed MIL Classifier (1,028 concepts)
        t0 = time.time()
        logits, labels = ct_pipeline.classify(case, work, assets, mil_config, device)
        calibration = json.loads(assets.calibration.read_text())
        assert labels == calibration["labels"], "Calibration / MIL label order mismatch"
        selection, probs = ct_pipeline.plan_selection(assets, labels, logits)
        stages.append({"stage": "4. Organ-Routed MIL Classifier (1,028 findings)", "seconds": round(time.time() - t0, 2)})

        result = dict(
            schema_version=ct_infer.SCHEMA_VERSION,
            study_id=data["study_id"],
            model=config_json["model"],
            models=config_json["models"],
            measurements=args.measurements,
            study_type_ids=data["study_type_ids"],
            warnings=data["warnings"],
            windows=[dict(series=v["series"], **v["window"], body_tokens=v["n_tokens"]) for v in case["views"]],
            findings=ct_infer.finding_records(labels, logits, probs, selection, calibration),
            plan=dict(
                confident=[labels[i] for i in selection.confident],
                possible=[labels[i] for i in selection.possible],
            ),
        )

        # 5. Spatial Evidence, Renderings, CADS Anatomy Measurements & DINOv2 Calipers
        t0 = time.time()
        uid = data["study_id"]
        targets = sorted(set(selection.confident) | set(selection.possible))
        anatomy = ct_pipeline.anatomy_measurements(work, assets, targets) if args.measurements == "on" else None
        if anatomy is None:
            ct_pipeline.no_measurements(work, uid)
        ct_pipeline.evidence(
            work, config_path, assets, targets, labels, uid, device, with_measurements=False
        )
        ct_pipeline.cleanup_gpu()
        if targets and args.measurements == "on":
            try:
                from fora.reportgen.measure.lesion_measure import run as lesion_calipers

                mcfg = config_json["measurements"]["calipers"]
                groups = json.loads(assets.caliper_groups.read_text())
                common = [
                    "--cases", work / "cases.jsonl",
                    "--h5-root", work / "measure",
                    "--regions-dir", work / "regions",
                    "--encoder-ckpt", assets.encoder,
                    "--mil-ckpt", assets.mil,
                    "--mil-config", config_path,
                    "--normalization", assets.normalization,
                    "--dino2d", assets.dinov2,
                ]
                if mcfg.get("ln_short_axis"):
                    common.append("--ln-short-axis")
                lesion_text = lesion_calipers(
                    work / "extent",
                    work / "calipers",
                    schema=json.loads(assets.measurement_schema.read_text()),
                    groups=groups,
                    heads={g: assets.caliper_head(g) for g in groups},
                    scales={g: json.loads(assets.caliper_scale(g).read_text()) for g in groups},
                    common_args=common,
                    workers=int(mcfg.get("workers", 2)),
                )
                anatomy_text = json.loads((work / "measurement_text.json").read_text())
                ct_inputs.save_json(work / "measurement_text.json", dict(lesion_text, **anatomy_text))
            except Exception as cal_err:
                print(f"[caliper_warn] Lesion calipers skipped after cleanup: {cal_err}", flush=True)
                for log_f in sorted((work / "calipers").glob("*.log")):
                    print(f"--- {log_f.name} ---\n{log_f.read_text(errors='replace')[-4000:]}", flush=True)
            finally:
                ct_pipeline.cleanup_gpu()
        region_names = json.loads(assets.region_names.read_text())
        result["evidence"] = ct_pipeline.evidence_foci(work, labels, region_names, case["views"])
        lesion_path = work / "calipers/measurements.json"
        result["measurements_output"] = (
            None
            if anatomy is None
            else dict(
                records=anatomy["records"],
                reference=anatomy.get("ref", {}),
                errors=anatomy["err"],
                lesions=json.loads(lesion_path.read_text()) if lesion_path.exists() else [],
            )
        )
        stages.append({"stage": "5. Spatial Evidence, Renders & Measurements", "seconds": round(time.time() - t0, 2)})

        total_sec = round(time.time() - t_total0, 2)
        result["seconds"] = total_sec
        ct_inputs.save_json(work / "result.json", result)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    finally:
        stop_evt.set()
        poller.join(timeout=2.0)

    pytorch_peak_mib = round(torch.cuda.max_memory_allocated() / 1024**2, 1) if torch.cuda.is_available() else 0.0
    timings = {
        "total_seconds": total_sec,
        "stages": stages,
        "gpu_name": vram_stats.get("gpu_name", "Unknown"),
        "gpu_total_gib": round(vram_stats.get("gpu_total_mib", 0.0) / 1024.0, 2),
        "peak_vram_nvidia_smi_gib": round(vram_stats.get("peak_vram_mib", 0.0) / 1024.0, 2),
        "peak_vram_pytorch_mib": pytorch_peak_mib,
    }
    args.timings.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
