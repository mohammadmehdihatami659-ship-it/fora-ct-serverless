#!/usr/bin/env python3
"""Prepare a MedalPACS CT DICOM .zip (or folder) for FORA CT inference.

Extracts the archive, inspects all DICOM series, filters out non-volumetric
series (scouts/localizers, dose info, < 16 slices, irregular spacing, or
gantry-tilted series) and optional non-axial MPRs, and writes study.json +
series_summary.json.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom


def inspect_and_prepare(
    input_path: Path,
    out_dir: Path,
    study_id: str = "pacs-ct-001",
    study_type: int = 0,
    include_mpr: bool = False,
) -> dict:
    out_dir = out_dir.resolve()
    dicom_dir = out_dir / "dicoms"
    out_dir.mkdir(parents=True, exist_ok=True)

    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        dicom_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(input_path, "r") as zf:
            zf.extractall(dicom_dir)
        # Also unpack any nested .zip archives (e.g. separate Mediastinal.zip + Lung.zip inside one bundle)
        for inner_zip in sorted(dicom_dir.rglob("*.zip")):
            try:
                sub_dir = inner_zip.with_suffix("")
                sub_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(inner_zip, "r") as izf:
                    izf.extractall(sub_dir)
                inner_zip.unlink(missing_ok=True)
            except Exception:
                pass
    elif input_path.is_dir():
        dicom_dir = input_path.resolve()
    else:
        raise ValueError(f"Unsupported input path: {input_path}")

    by_uid: dict[str, list[tuple[Path, pydicom.Dataset]]] = defaultdict(list)
    skipped_files = 0
    for cand in sorted(p for p in dicom_dir.rglob("*") if p.is_file()):
        try:
            ds = pydicom.dcmread(str(cand), stop_before_pixels=True, force=False)
        except Exception:
            skipped_files += 1
            continue
        if str(getattr(ds, "Modality", "")).upper() != "CT":
            skipped_files += 1
            continue
        uid = str(getattr(ds, "SeriesInstanceUID", "")).strip()
        if not uid:
            skipped_files += 1
            continue
        by_uid[uid].append((cand, ds))

    series_report: list[dict] = []
    selected_series: list[dict] = []

    for uid, items in sorted(by_uid.items(), key=lambda kv: int(getattr(kv[1][0][1], "SeriesNumber", 0) or 0)):
        first = items[0][1]
        ser_num = int(getattr(first, "SeriesNumber", 0) or 0)
        desc = str(getattr(first, "SeriesDescription", "") or "-")
        img_type = "/".join(str(x) for x in getattr(first, "ImageType", [])) or "-"
        rows = int(getattr(first, "Rows", 0) or 0)
        cols = int(getattr(first, "Columns", 0) or 0)
        thickness = getattr(first, "SliceThickness", None)
        wc = getattr(first, "WindowCenter", None)
        ww = getattr(first, "WindowWidth", None)
        n_files = len(items)

        reason = None
        plane = "unknown"
        slice_spacing = None

        if n_files < 16:
            reason = f"too_few_slices ({n_files} < 16)"
        elif any(tag in img_type.upper() for tag in ("LOCALIZER", "SCOUT", "DOSE")):
            reason = f"non_volumetric_image_type ({img_type})"
        elif int(getattr(first, "NumberOfFrames", 1) or 1) > 1:
            reason = "multiframe_dicom_not_supported"
        else:
            geom_ok = True
            positioned = []
            ori = getattr(first, "ImageOrientationPatient", None)
            if ori is None or len(ori) != 6:
                reason = "missing_orientation"
                geom_ok = False
            else:
                ori_arr = np.asarray(ori, dtype=np.float64)
                col_ax, row_ax = ori_arr[:3], ori_arr[3:]
                normal = np.cross(col_ax, row_ax)
                norm = float(np.linalg.norm(normal))
                if not np.isfinite(norm) or norm < 0.9:
                    reason = "invalid_orientation_vectors"
                    geom_ok = False
                else:
                    normal /= norm
                    if abs(normal[2]) >= 0.9:
                        plane = "axial"
                    elif abs(normal[0]) >= 0.85:
                        plane = "sagittal"
                    elif abs(normal[1]) >= 0.85:
                        plane = "coronal"
                    else:
                        plane = "oblique"

                    if plane != "axial" and not include_mpr:
                        reason = f"non_axial_reformat ({plane})"
                        geom_ok = False

            if geom_ok:
                for cand, ds in items:
                    pos = getattr(ds, "ImagePositionPatient", None)
                    cur_ori = getattr(ds, "ImageOrientationPatient", None)
                    if pos is None or cur_ori is None:
                        reason = "missing_slice_position"
                        geom_ok = False
                        break
                    if not np.allclose(np.asarray(cur_ori, dtype=np.float64), ori_arr, atol=1e-4):
                        reason = "varying_gantry_orientation"
                        geom_ok = False
                        break
                    if int(getattr(ds, "Rows", 0) or 0) != rows or int(getattr(ds, "Columns", 0) or 0) != cols:
                        reason = "varying_matrix_size"
                        geom_ok = False
                        break
                    p_vec = np.asarray(pos, dtype=np.float64)
                    positioned.append((float(p_vec @ normal), p_vec))

            if geom_ok:
                positioned.sort(key=lambda x: x[0])
                coords = np.asarray([x[0] for x in positioned])
                gaps = np.diff(coords)
                slice_spacing = float(np.median(gaps))
                if slice_spacing <= 0 or not np.allclose(gaps, slice_spacing, rtol=0.05, atol=0.15):
                    reason = "irregular_or_duplicate_spacing"
                else:
                    delta = np.diff(np.stack([x[1] for x in positioned]), axis=0)
                    if not np.allclose(delta, normal[None] * slice_spacing, rtol=0.05, atol=0.15):
                        reason = "gantry_tilt_sheared"

        included = reason is None
        entry = {
            "series_number": ser_num,
            "series_instance_uid": uid,
            "description": desc,
            "image_type": img_type,
            "slices": n_files,
            "matrix": f"{rows}x{cols}",
            "slice_thickness_mm": float(thickness) if thickness is not None else None,
            "slice_spacing_mm": round(slice_spacing, 3) if slice_spacing is not None else None,
            "plane": plane,
            "window_center": str(wc) if wc is not None else None,
            "window_width": str(ww) if ww is not None else None,
            "included": included,
            "status": "INCLUDED" if included else f"SKIPPED: {reason}",
        }
        series_report.append(entry)
        if included:
            selected_series.append({"path": str(dicom_dir), "series_instance_uid": uid})

    if not selected_series:
        raise RuntimeError("No valid 3D CT series found after filtering!")

    study = {
        "study_id": study_id,
        "study_types": [int(study_type)],
        "series": selected_series,
    }
    study_path = out_dir / "study.json"
    summary_path = out_dir / "series_summary.json"
    study_path.write_text(json.dumps(study, indent=2), encoding="utf-8")
    summary_path.write_text(
        json.dumps({"skipped_non_ct_files": skipped_files, "series": series_report}, indent=2),
        encoding="utf-8",
    )

    print(f"Prepared {len(selected_series)}/{len(series_report)} CT series -> {study_path}")
    for s in series_report:
        print(
            f"  [#{s['series_number']}] {s['description']} | {s['slices']} slices | "
            f"{s['matrix']} | {s['plane']} | {s['status']}"
        )
    return study


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare MedalPACS CT .zip for FORA CT")
    p.add_argument("--input", type=Path, required=True, help="Path to CT .zip or DICOM folder")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for dicoms and study.json")
    p.add_argument("--study-id", default="pacs-ct-001")
    p.add_argument("--study-type", type=int, default=0, help="FORA protocol ID (0 = CT Chest Non-Contrast)")
    p.add_argument("--include-mpr", action="store_true", help="Also include sagittal/coronal MPR series")
    args = p.parse_args()
    inspect_and_prepare(args.input, args.out_dir, args.study_id, args.study_type, args.include_mpr)


if __name__ == "__main__":
    main()
