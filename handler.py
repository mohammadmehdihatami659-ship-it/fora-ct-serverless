#!/usr/bin/env python3
"""RunPod Serverless worker for FORA CT + CADS (Zero Network Volume / $0 idle cost).

- Downloads only FORA CT + Caliper + DINOv2-large weights (~skipping Gemma-4-31B)
  into ephemeral Container Disk on cold start using HF_TOKEN env var.
- Accepts `dicom_zip_url` (single or multi-folder CT study .zip with e.g. Mediastinal + Lung folders).
- Recursively discovers all valid axial CT series across subfolders, runs CADS + FORA CT,
  post-processes clusters with `fora_clinical_postprocess.py`, and returns `web-pacs` ready JSON
  plus an optional gzipped semantic CADS NIfTI mask (`cads_mask_nii_gz_b64`).
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import runpod

APP_DIR = Path("/app")
FORA_ROOT = APP_DIR / "FORA"
WEIGHTS_REPO_DIR = Path(os.environ.get("FORA_WEIGHTS_DIR", "/app/fora_weights"))
WEIGHTS_DIR = WEIGHTS_REPO_DIR / "weights"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from ct_prepare_pacs import inspect_and_prepare
from fora_clinical_postprocess import build_academic_report

FINDING_PALETTE = (
    "#ef4444",
    "#a855f7",
    "#06b6d4",
    "#10b981",
    "#eab308",
    "#ec4899",
    "#f97316",
    "#3b82f6",
    "#14b8a6",
    "#f43f5e",
)


def _configure_fast_hf_transfer() -> None:
    """Enable high-speed Rust/Xet transfers before huggingface_hub constants are evaluated."""
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    try:
        import importlib.metadata
        ver = importlib.metadata.version("huggingface_hub")
        major = int(str(ver).split(".", 1)[0])
        if major < 1:
            import hf_transfer  # noqa: F401
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    except Exception:
        os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)


def ensure_weights() -> float:
    """Download FORA CT + Calipers + DINOv2-large into Container Disk once per worker lifecycle."""
    marker = WEIGHTS_DIR / "ct"
    if marker.exists() and any(marker.iterdir()):
        return 0.0
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Missing HF_TOKEN environment variable on RunPod Serverless endpoint.")
    t0 = time.time()
    _configure_fast_hf_transfer()
    from huggingface_hub import constants as hf_constants, snapshot_download

    print("[init] Downloading FORA CT + DINOv2-large weights to container disk (fast transfer enabled)...")
    WEIGHTS_REPO_DIR.mkdir(parents=True, exist_ok=True)
    dl_kwargs = {
        "repo_id": "Forithmus/FORA",
        "repo_type": "dataset",
        "allow_patterns": ["weights/ct/**", "weights/dinov2-large/**"],
        "ignore_patterns": ["weights/ct/writer.pt", "**/*.md", "**/.gitattributes"],
        "local_dir": str(WEIGHTS_REPO_DIR),
        "token": token,
        "max_workers": 16,
    }
    try:
        snapshot_download(**dl_kwargs)
    except Exception as dl_err:
        if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") or getattr(hf_constants, "HF_HUB_ENABLE_HF_TRANSFER", False):
            print(f"[init] Fast HF transfer fallback ({dl_err}); retrying standard download...")
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
            if hasattr(hf_constants, "HF_HUB_ENABLE_HF_TRANSFER"):
                hf_constants.HF_HUB_ENABLE_HF_TRANSFER = False
            snapshot_download(**dl_kwargs)
        else:
            raise
    elapsed = round(time.time() - t0, 2)
    print(f"[init] FORA CT weights ready in {elapsed}s.")
    return elapsed


def _build_semantic_cads_nifti_b64(work: Path) -> str | None:
    """Pack CADS tasks (551-558) into a compact uint8 NIfTI-1 .nii.gz preserving individual abdominal organs.

    Coarse groups (backward-compatible): 1=Lungs, 2=Heart/Vessels, 3=Adrenals/Other Abd, 4=Airway/Esoph,
    5=Spine/Bones, 6=Brain/Head/Neck.
    Individual abdominal/pelvic organs: 10=Stomach, 11=Liver, 12=Gallbladder, 13=Spleen, 14=Pancreas,
    15=Kidneys, 16=Duodenum, 17=Small Bowel, 18=Colon/Rectosigmoid, 19=Urinary Bladder.
    """
    ct_candidates = sorted((work / "cads_in").glob("series000*.nii*"))
    if not ct_candidates:
        ct_candidates = sorted(work.glob("series000*.nii*"))
    if not ct_candidates:
        return None

    ct_nii = nib.as_closest_canonical(nib.load(str(ct_candidates[0])))
    shape = ct_nii.shape[:3]

    def _load(task_id: int) -> np.ndarray | None:
        found = sorted((work / "cads_out").rglob(f"*series000*{task_id}*.nii*"))
        if not found:
            return None
        seg_nii = nib.as_closest_canonical(nib.load(str(found[0])))
        arr = np.asarray(seg_nii.dataobj, dtype=np.int32)
        return arr if arr.shape == shape else None

    m551, m552, m553, m555 = _load(551), _load(552), _load(553), _load(555)
    m556, m557, m558 = _load(556), _load(557), _load(558)
    if all(m is None for m in (m551, m552, m553, m555, m556, m557, m558)):
        return None

    sem = np.zeros(shape, dtype=np.uint8)
    if m552 is not None:
        sem[m552 > 0] = 5
    if m555 is not None:
        sem[m555 > 0] = 5
    if m556 is not None:
        sem[m556 > 0] = 6
    if m557 is not None:
        sem[m557 > 0] = 6
    if m558 is not None:
        sem[m558 > 0] = 6
    if m551 is not None:
        sem[np.isin(m551, [11, 12])] = 3  # adrenals / other abdominal
        sem[np.isin(m551, [7, 8, 9])] = 2  # aorta, IVC, portal/splenic vein
        sem[np.isin(m551, [13, 14, 15, 16, 17])] = 1  # lung lobes
    if m553 is not None:
        sem[np.isin(m553, [1, 2])] = 4  # esophagus, trachea
        sem[np.isin(m553, [3, 4, 5, 6, 7, 8])] = 2  # heart chambers, pulmonary artery
        sem[m553 == 9] = 6  # brain

    # Individual abdominal & pelvic organs (overwrite coarse groups so Stomach etc. stay exact!)
    if m556 is not None:
        sem[np.isin(m556, [5, 6])] = 18  # sigmoid, rectum
    if m553 is not None:
        sem[m553 == 14] = 17  # small_bowel
        sem[m553 == 15] = 16  # duodenum
        sem[m553 == 16] = 18  # colon
        sem[m553 == 17] = 19  # urinary_bladder
    if m551 is not None:
        sem[m551 == 1] = 13  # spleen
        sem[np.isin(m551, [2, 3])] = 15  # kidney_right, kidney_left
        sem[m551 == 4] = 12  # gallbladder
        sem[m551 == 5] = 11  # liver
        sem[m551 == 6] = 10  # stomach
        sem[m551 == 10] = 14  # pancreas

    out_nii = nib.Nifti1Image(sem, ct_nii.affine)
    tmp_path = work / "cads_semantic.nii.gz"
    with gzip.open(tmp_path, "wb", compresslevel=6) as gzf:
        gzf.write(out_nii.to_bytes())
    raw = tmp_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    print(f"[mask] Packed per-organ CADS mask: {len(raw)/1024:.1f} KiB gz ({len(b64)/1024:.1f} KiB b64), uniq={sorted(int(v) for v in np.unique(sem))}")
    return b64

def _to_web_pacs_findings(academic: dict[str, Any], raw_result: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert academic clinical clusters + FORA evidence into Web PACS ClinicalFinding[] schema."""
    ev_by_idx = {int(e["index"]): e for e in raw_result.get("evidence", [])}
    out: list[dict[str, Any]] = []

    for i, cl in enumerate(academic.get("clinical_clusters", [])):
        domain = cl.get("domain", "general")
        if domain == "pulmonary":
            system = "Lungs & Pleura"
            pref_win = "lung"
        elif domain == "cardiovascular":
            system = "Heart & Great Vessels"
            pref_win = "mediastinal"
        elif domain == "spine_bone":
            system = "Spine & Bones"
            pref_win = "bone"
        elif domain == "head_neck":
            system = "Head, Brain & Neck"
            pref_win = "mediastinal"
        elif domain in ("abdomen_liver", "abdomen_renal", "abdomen_pelvis"):
            system = "Abdomen & Pelvis"
            pref_win = "abdomen"
        else:
            system = "General / Other"
            pref_win = "mediastinal"

        status = str(cl.get("status", "Borderline"))
        if status == "Confident":
            severity = "confident"
        elif "Corroborated" in status:
            severity = "corroborated"
        else:
            severity = "borderline"

        ev = ev_by_idx.get(int(cl["representative_index"])) if cl.get("representative_index") is not None else None
        raw_foci = (ev or {}).get("foci") or []
        foci = []
        for idx, foc in enumerate(raw_foci[:8]):
            regs = [str(r.get("name", "")) for r in (foc.get("regions") or []) if r.get("name")]
            foci.append({
                "rank": int(foc.get("rank", idx)),
                "massShare": float(foc.get("mass_share", 1.0)),
                "centroidSra": [float(x) for x in (foc.get("centroid_mm_sra") or [0, 0, 0])],
                "extentSra": [float(x) for x in (foc.get("extent_mm_sra") or [16, 16, 16])],
                "organLabel": regs[0].replace("_", " ").title() if regs else cl.get("system", "Focus"),
            })
        if not foci and cl.get("centroid_mm_sra"):
            foci.append({
                "rank": 0,
                "massShare": 1.0,
                "centroidSra": [float(x) for x in cl["centroid_mm_sra"]],
                "extentSra": [20.0, 20.0, 20.0],
                "organLabel": cl.get("title", "Focus"),
            })

        subs = [
            {
                "name": s["name"],
                "probabilityPct": float(s["probability_pct"]),
                "confident": bool(s["confident"]),
            }
            for s in (cl.get("sub_concepts") or [])
        ]

        raw_cg = cl.get("caliper_geom")
        caliper_geom = None
        if isinstance(raw_cg, dict) and raw_cg.get("center_sra"):
            caliper_geom = {
                "source": str(raw_cg.get("source", "axial2d")),
                "centerSra": [round(float(x), 3) for x in raw_cg["center_sra"]],
                "longAxisSra": [[round(float(x), 3) for x in pt] for pt in (raw_cg.get("long_axis_sra") or [])],
                "shortAxisSra": [[round(float(x), 3) for x in pt] for pt in (raw_cg.get("short_axis_sra") or [])],
                "contourSra": [[round(float(x), 3) for x in pt] for pt in (raw_cg.get("contour_sra") or [])],
                "peakTokenMmSra": [round(float(x), 3) for x in raw_cg["peak_token_mm_sra"]] if raw_cg.get("peak_token_mm_sra") else None,
                "rawLongMm": round(float(raw_cg["raw_long_mm"]), 2) if raw_cg.get("raw_long_mm") is not None else None,
                "rawShortMm": round(float(raw_cg["raw_short_mm"]), 2) if raw_cg.get("raw_short_mm") is not None else None,
                "calibrationMultiplier": round(float(raw_cg.get("calibration_multiplier", 1.0)), 4),
                "pixelMm": round(float(raw_cg["pixel_mm"]), 4) if raw_cg.get("pixel_mm") is not None else None,
                "sliceSMm": round(float(raw_cg["slice_s_mm"]), 3) if raw_cg.get("slice_s_mm") is not None else None,
                "viewIndex": int(raw_cg["view_index"]) if raw_cg.get("view_index") is not None else None,
                "seriesIndex": int(raw_cg["series_index"]) if raw_cg.get("series_index") is not None else None,
                "fovMm": round(float(raw_cg["fov_mm"]), 2) if raw_cg.get("fov_mm") is not None else None,
                "zoom": bool(raw_cg.get("zoom", False)),
                "expand": float(raw_cg.get("expand", 1.0)),
            }

        item_out: dict[str, Any] = {
            "id": int(cl["cluster_id"]),
            "title": str(cl["title"]),
            "simpleSummary": str(cl.get("clinical_explanation") or cl["title"]),
            "system": system,
            "severity": severity,
            "colorHex": FINDING_PALETTE[i % len(FINDING_PALETTE)],
            "probabilityPct": cl.get("representative_prob"),
            "subConcepts": subs,
            "caliperMm": cl.get("caliper_mm"),
            "preferredWindow": pref_win,
            "fovTruncated": bool(cl.get("fov_truncated")),
            "foci": foci,
        }
        if caliper_geom is not None:
            item_out["caliperGeom"] = caliper_geom
        ev_map = (ev or {}).get("evidence_map")
        if isinstance(ev_map, dict) and ev_map.get("cellsB64"):
            item_out["evidenceMap"] = ev_map
        out.append(item_out)

    return out


def handler(job: dict[str, Any]) -> dict[str, Any]:
    weight_init_sec = ensure_weights()
    inp = job.get("input") or {}
    zip_url = inp.get("dicom_zip_url")
    raw_study_id = str(inp.get("study_id") or job.get("id") or "medeep-ct-study")
    study_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_study_id).strip("_.-")[:64] or "medeep-ct-study"
    raw_st = inp.get("study_type")
    study_type = int(raw_st) if raw_st is not None else None
    export_mask = bool(inp.get("export_cads_mask", False))

    if not zip_url:
        return {"error": "Missing input.dicom_zip_url"}

    job_dir = Path(tempfile.mkdtemp(prefix="fora_job_"))
    try:
        zip_path = job_dir / "study.zip"
        req = urllib.request.Request(zip_url, headers={"User-Agent": "FORA-RunPod-Worker/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(zip_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)

        prep_dir = job_dir / "prepared"
        work_dir = job_dir / "work"
        out_json = job_dir / "ct_result.json"
        timings_json = job_dir / "ct_timings.json"

        inspect_and_prepare(zip_path, prep_dir, study_id=study_id, study_type=study_type)

        cmd = [
            sys.executable,
            str(APP_DIR / "run_ct_benchmark.py"),
            "--fora-root", str(FORA_ROOT),
            "--study", str(prep_dir / "study.json"),
            "--output", str(out_json),
            "--timings", str(timings_json),
            "--work", str(work_dir),
            "--weights", str(WEIGHTS_DIR),
            "--cads-command", f"{sys.executable} /app/CADS/cads/scripts/predict_images.py -license research",
            "--measurements", "on",
            "--device", "cuda:0",
        ]
        subprocess.run(cmd, check=True)

        raw_result = json.loads(out_json.read_text(encoding="utf-8"))
        timings = json.loads(timings_json.read_text(encoding="utf-8"))
        series_summary = json.loads((prep_dir / "series_summary.json").read_text(encoding="utf-8"))
        academic = build_academic_report(raw_result, timings=timings, series_summary=series_summary)

        timings["weight_init_seconds"] = weight_init_sec
        response: dict[str, Any] = {
            "study_id": study_id,
            "findings": _to_web_pacs_findings(academic, raw_result),
            "biometry": academic.get("quantitative_cads", {}),
            "narrative": academic.get("narrative", {}),
            "series_summary": series_summary,
            "timings": timings,
        }
        if export_mask:
            t_mask0 = time.time()
            mask_b64 = _build_semantic_cads_nifti_b64(work_dir)
            timings["mask_pack_seconds"] = round(time.time() - t_mask0, 2)
            if mask_b64:
                response["cads_mask_nii_gz_b64"] = mask_b64

        return response
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


if __name__ == "__main__":
    ensure_weights()
    runpod.serverless.start({"handler": handler})
