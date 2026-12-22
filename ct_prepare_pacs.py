#!/usr/bin/env python3
"""Universal, PACS-agnostic CT DICOM preparation for FORA CT inference.

Works across any hospital PACS, scanner vendor, language, or missing/non-standard tags:
1. Unpacks .zip (including nested .zip) or scans directories for grayscale CT volumes.
2. Validates volumetric axial stacks strictly via DICOM physics & 3D geometry
   (SamplesPerPixel == 1, non-RGB, ImageType flags, >= 16 slices, axial orientation,
   regular slice spacing, no gantry tilt, and filtering tiny bolus passes by span/slices).
3. Extracts lightweight 3-slice HU pixel physics (aerated lung fraction, central vascular
   contrast enhancement, and kernel high-frequency sharpness) + DICOM AcquisitionTime/SeriesTime
   so series selection works even if WindowCenter, ConvolutionKernel, ContrastBolusAgent,
   and SeriesDescription are missing or written in unfamiliar hospital formats.
4. Selects up to `max_series` (default 4) maximally representative reconstructions across:
   - Distinct anatomical Z-coverage stacks,
   - Distinct temporal acquisition phases (non-contrast, arterial/portal, delayed),
   - Distinct complementary kernels (soft-tissue/parenchymal + sharp lung/HRCT).
5. Resolves FORA study_types cleanly: infers protocol ID when clear, enables lung-MIP
   whenever aerated lung / native lung window is present, and safely falls back to 29 (unknown).
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom


def _parse_first_float(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple, pydicom.multival.MultiValue)):
        for item in val:
            try:
                return float(item)
            except (TypeError, ValueError):
                continue
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", str(val))
    return float(m.group(0)) if m else None


def _parse_dicom_time_sec(val) -> float | None:
    """Parse DICOM TM ('HHMMSS.frac') into seconds since midnight."""
    if not val:
        return None
    s = str(val).strip()
    m = re.match(r"^(\d{2})(\d{2})(\d{2}(?:\.\d+)?)", s)
    if not m:
        return None
    return int(m.group(1)) * 3600.0 + int(m.group(2)) * 60.0 + float(m.group(3))


def _classify_series_tags(ds: pydicom.Dataset, desc: str) -> tuple[str, bool, bool]:
    """Classify (window_role, tag_has_contrast, is_secondary_phase) from DICOM tags + soft text hints."""
    wc = _parse_first_float(getattr(ds, "WindowCenter", None))
    ww = _parse_first_float(getattr(ds, "WindowWidth", None))
    kernel = str(getattr(ds, "ConvolutionKernel", "") or "").upper()
    contrast_agent = str(getattr(ds, "ContrastBolusAgent", "") or "").strip()
    contrast_vol = getattr(ds, "ContrastBolusVolume", None)
    contrast_time = getattr(ds, "ContrastBolusStartTime", None)
    contrast_route = str(getattr(ds, "ContrastBolusRoute", "") or "").strip()
    upper_desc = desc.upper()

    role = "unknown"
    if wc is not None:
        if wc < -250:
            role = "lung"
        elif wc >= 150 and (ww is None or ww >= 900):
            role = "bone"
        elif -150 <= wc <= 149:
            role = "soft"

    if role == "unknown" and kernel:
        if re.search(r"LUNG|B70|B75|I70|FC5|FC8|BL5|BL6|YC|YA|SHARP|HR", kernel):
            role = "lung"
        elif re.search(r"BONE|B80|FC3|YB|HD_?BONE", kernel):
            role = "bone"
        elif re.search(r"STD|SOFT|MED|B20|B30|B31|B40|B41|FC0|FC1|FC2|UB|UA|SMOOTH", kernel):
            role = "soft"

    if role == "unknown":
        if re.search(r"\b(LUNG|INSPIR|HRCT|PARENCH)\b|LUNG-", upper_desc):
            role = "lung"
        elif re.search(r"\bBONE\b|\bOSTEO\b", upper_desc):
            role = "bone"
        elif re.search(r"\b(MED|SOFT|STD|STANDARD|BRAIN|HEAD|ABDOM|PELV|NECK|SINUS)\b", upper_desc):
            role = "soft"

    has_contrast = bool(
        contrast_agent
        or contrast_route
        or contrast_vol is not None
        or contrast_time is not None
        or re.search(
            r"\+CE|\+CM|\bIV\b|\bCONTRAST\b|\bPORTA?\b|\bARTERIAL\b|\bVENOUS\b|\bCTA\b|THORAX\s*IV",
            upper_desc,
        )
    )
    is_secondary = bool(re.search(r"\b(EX|EXPIR|BONE|DELAY|DLY)\b", upper_desc)) or role == "bone"
    return role, has_contrast, is_secondary


def _analyze_series_pixels(slice_paths: list[Path]) -> dict[str, float | bool]:
    """Sample up to 3 interior axial slices to measure CT physics independent of DICOM tags/names."""
    if not slice_paths:
        return {"lung_frac": 0.0, "vascular_p95": 0.0, "vascular_enh_frac": 0.0, "sharpness": 0.0, "pixel_contrast": False}

    n = len(slice_paths)
    sample_idx = sorted({max(0, min(n - 1, int(n * f))) for f in (0.28, 0.50, 0.72)})

    lung_fracs: list[float] = []
    enh_fracs: list[float] = []
    p95_vals: list[float] = []
    sharp_vals: list[float] = []

    for idx in sample_idx:
        try:
            ds = pydicom.dcmread(str(slice_paths[idx]))
            arr = np.asarray(ds.pixel_array, dtype=np.float32)
            if arr.ndim != 2 or min(arr.shape) < 32:
                continue
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            hu = arr * slope + intercept

            # 1. Aerated lung fraction within body contour (hu > -980)
            body = hu[hu > -980.0]
            if body.size > 500:
                lung_fracs.append(float(np.mean((body >= -950.0) & (body <= -350.0))))

            # 2. Central vascular/parenchymal enhancement (central 50% crop avoids ribs/table)
            h, w = hu.shape
            center = hu[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
            soft_band = center[(center >= 0.0) & (center <= 500.0)]
            if soft_band.size > 300:
                p95_vals.append(float(np.percentile(soft_band, 95)))
                enh_fracs.append(float(np.mean((soft_band >= 130.0) & (soft_band <= 450.0))))

            # 3. High-frequency kernel sharpness (Laplacian residual inside tissue/lung [-950, 150])
            lap = np.abs(
                hu[1:-1, 1:-1]
                - 0.25 * (hu[:-2, 1:-1] + hu[2:, 1:-1] + hu[1:-1, :-2] + hu[1:-1, 2:])
            )
            tissue_mask = (hu[1:-1, 1:-1] >= -950.0) & (hu[1:-1, 1:-1] <= 150.0)
            if np.any(tissue_mask):
                sharp_vals.append(float(np.mean(lap[tissue_mask])))
        except Exception:
            continue

    lung_frac = float(np.mean(lung_fracs)) if lung_fracs else 0.0
    enh_frac = float(np.max(enh_fracs)) if enh_fracs else 0.0
    p95 = float(np.max(p95_vals)) if p95_vals else 0.0
    sharp = float(np.mean(sharp_vals)) if sharp_vals else 0.0
    pixel_contrast = bool(enh_frac >= 0.035 and p95 >= 115.0)
    return {
        "lung_frac": round(lung_frac, 4),
        "vascular_p95": round(p95, 1),
        "vascular_enh_frac": round(enh_frac, 4),
        "sharpness": round(sharp, 2),
        "pixel_contrast": pixel_contrast,
    }


def _z_overlap_ratio(a: tuple[float, float], b: tuple[float, float]) -> float:
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    if hi <= lo:
        return 0.0
    min_span = max(1e-3, min(a[1] - a[0], b[1] - b[0]))
    return (hi - lo) / min_span


def _infer_fora_study_type(
    candidates: list[dict],
    datasets: list[pydicom.Dataset],
) -> int:
    """Infer FORA's 29-class protocol index (0..28, or 29 = unknown) from metadata + pixel physics."""
    study_descs = " ".join(str(getattr(ds, "StudyDescription", "") or "") for ds in datasets)
    body_parts = " ".join(str(getattr(ds, "BodyPartExamined", "") or "") for ds in datasets)
    ser_descs = " ".join(c["description"] for c in candidates if c.get("reason") is None)
    blob = f"{study_descs} {body_parts} {ser_descs}".upper()

    has_iv = any(c.get("has_contrast") or c.get("pixel_contrast") for c in candidates if c.get("reason") is None)
    is_multiphase = bool(re.search(r"\bPORTA?\b", blob) and re.search(r"\bDELAY|\bDLY\b|\bARTERIAL\b", blob))
    is_cta = bool(re.search(r"\bCTA\b|\bANGIO\b|\bPE\b|\bAORT", blob))

    has_lung_win = any(
        c.get("reason") is None and (c.get("role") == "lung" or c.get("lung_frac", 0.0) >= 0.06)
        for c in candidates
    )
    has_chest = bool(re.search(r"\b(CHEST|CHE|THORAX|LUNG|HRCT|INSPIRATION|MED)\b", blob))
    has_abd = bool(re.search(r"\b(ABDOM|ABD|LIVER|RENAL|UROG|PANCREAS|PORTA?)\b", blob))
    has_pelv = bool(re.search(r"\b(PELV|PELVIC)\b", blob))
    has_tap = bool(re.search(r"\bTAP\b", blob)) or (has_chest and (has_abd or has_pelv))
    has_head = bool(re.search(r"\b(HEAD|BRAIN|CRANIAL)\b", blob))
    has_sinus = bool(re.search(r"\b(PNS|SINUS|ORBIT|FACIAL)\b", blob))
    has_temporal = bool(re.search(r"\b(TEMPORAL|IAC|MASTOID)\b", blob))
    has_neck = bool(re.search(r"\b(NECK)\b", blob))
    has_cspine = bool(re.search(r"\b(C-?SPINE|CERVICAL)\b", blob))
    has_tspine = bool(re.search(r"\b(T-?SPINE|THORACIC\s*SPINE)\b", blob))
    has_lspine = bool(re.search(r"\b(L-?SPINE|LUMBAR)\b", blob))
    has_extrem = bool(re.search(r"\b(EXTREM|KNEE|ANKLE|SHOULDER|WRIST|FOOT|HAND|FEMUR|HIP|ELBOW)\b", blob))

    if has_tap:
        if is_multiphase:
            return 23
        return 13 if has_iv else 21
    if has_head and has_neck and is_cta:
        return 18
    if has_head and not has_chest and not has_abd:
        if is_cta:
            return 26
        return 27 if has_iv else 1
    if has_temporal and not has_chest:
        return 15
    if has_sinus and not has_chest:
        return 3
    if has_neck and not has_chest:
        if is_cta:
            return 25
        return 22 if has_iv else 24
    if has_cspine and not has_chest:
        return 16
    if has_tspine and not has_chest:
        return 19
    if has_lspine and not has_abd:
        return 11
    if has_extrem and not has_chest and not has_abd:
        return 20 if is_cta else 9
    if (has_abd or has_pelv) and not has_chest:
        if is_cta:
            return 14
        if re.search(r"\bUROG", blob):
            return 17
        if re.search(r"\bSTONE|\bKUB|\bRENAL\b", blob) and not has_iv:
            return 5
        if is_multiphase:
            return 6
        return 2 if has_iv else 7
    if has_chest or has_lung_win:
        if re.search(r"\bCORONARY|\bCAC\b|\bCALCIUM\s*SCORE", blob):
            return 8
        if is_cta:
            return 10
        return 4 if has_iv else 0
    return 29


def inspect_and_prepare(
    input_path: Path,
    out_dir: Path,
    study_id: str = "pacs-ct-001",
    study_type: int | None = None,
    include_mpr: bool = False,
    max_series: int = 4,
) -> dict:
    out_dir = out_dir.resolve()
    dicom_dir = out_dir / "dicoms"
    out_dir.mkdir(parents=True, exist_ok=True)

    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        dicom_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(input_path, "r") as zf:
            zf.extractall(dicom_dir)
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
        modality = str(getattr(ds, "Modality", "") or "").upper()
        if modality and modality != "CT":
            skipped_files += 1
            continue
        if not modality and (
            not hasattr(ds, "ImagePositionPatient") or not hasattr(ds, "ImageOrientationPatient")
        ):
            skipped_files += 1
            continue
        uid = str(getattr(ds, "SeriesInstanceUID", "")).strip()
        if not uid:
            skipped_files += 1
            continue
        by_uid[uid].append((cand, ds))

    raw_candidates: list[dict] = []
    first_datasets: list[pydicom.Dataset] = []

    for uid, items in sorted(by_uid.items(), key=lambda kv: int(getattr(kv[1][0][1], "SeriesNumber", 0) or 0)):
        first = items[0][1]
        first_datasets.append(first)
        ser_num = int(getattr(first, "SeriesNumber", 0) or 0)
        desc = str(getattr(first, "SeriesDescription", "") or "-")
        img_type = "/".join(str(x) for x in getattr(first, "ImageType", [])) or "-"
        rows = int(getattr(first, "Rows", 0) or 0)
        cols = int(getattr(first, "Columns", 0) or 0)
        samples_per_pixel = int(getattr(first, "SamplesPerPixel", 1) or 1)
        photometric = str(getattr(first, "PhotometricInterpretation", "MONOCHROME2") or "MONOCHROME2").upper()
        thickness = getattr(first, "SliceThickness", None)
        wc = getattr(first, "WindowCenter", None)
        ww = getattr(first, "WindowWidth", None)
        acq_time = _parse_dicom_time_sec(
            getattr(first, "AcquisitionTime", None) or getattr(first, "SeriesTime", None)
        )
        n_files = len(items)

        role, has_contrast, is_secondary = _classify_series_tags(first, desc)

        reason = None
        plane = "unknown"
        slice_spacing = None
        z_range = (0.0, 0.0)
        z_span = 0.0
        sorted_paths: list[Path] = []

        if samples_per_pixel != 1 or photometric in ("RGB", "PALETTE COLOR", "YBR_FULL", "YBR_FULL_422"):
            reason = f"non_grayscale_capture ({photometric}, spp={samples_per_pixel})"
        elif n_files < 16:
            reason = f"too_few_slices ({n_files} < 16)"
        elif any(tag in img_type.upper() for tag in ("LOCALIZER", "SCOUT", "DOSE", "SCREEN SAVE")) or re.search(
            r"\b(SCOUT|TOPOGRAM|SURVIEW|DOSE\s*INFO|SCREEN\s*SAVE)\b",
            desc,
            re.IGNORECASE,
        ):
            reason = f"non_volumetric_image_type ({desc} / {img_type})"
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
                    if abs(normal[2]) >= 0.85:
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
                    positioned.append((float(p_vec @ normal), p_vec, cand))

            if geom_ok:
                positioned.sort(key=lambda x: x[0])
                coords = np.asarray([x[0] for x in positioned])
                z_range = (float(coords[0]), float(coords[-1]))
                z_span = float(coords[-1] - coords[0])
                sorted_paths = [x[2] for x in positioned]
                gaps = np.diff(coords)
                slice_spacing = float(np.median(gaps))
                if slice_spacing <= 0 or not np.allclose(gaps, slice_spacing, rtol=0.15, atol=0.5):
                    reason = "irregular_or_duplicate_spacing"
                else:
                    delta = np.diff(np.stack([x[1] for x in positioned]), axis=0)
                    if not np.allclose(delta, normal[None] * slice_spacing, rtol=0.15, atol=0.5):
                        reason = "gantry_tilt_sheared"

        phys = (
            _analyze_series_pixels(sorted_paths)
            if reason is None
            else {"lung_frac": 0.0, "vascular_p95": 0.0, "vascular_enh_frac": 0.0, "sharpness": 0.0, "pixel_contrast": False}
        )

        raw_candidates.append(
            {
                "series_number": ser_num,
                "series_instance_uid": uid,
                "description": desc,
                "image_type": img_type,
                "slices": n_files,
                "matrix": f"{rows}x{cols}",
                "rows": int(rows),
                "cols": int(cols),
                "slice_thickness_mm": float(thickness) if thickness is not None else None,
                "slice_spacing_mm": round(slice_spacing, 3) if slice_spacing is not None else None,
                "plane": plane,
                "window_center": str(wc) if wc is not None else None,
                "window_width": str(ww) if ww is not None else None,
                "role": role,
                "has_contrast": bool(has_contrast or phys["pixel_contrast"]),
                "pixel_contrast": bool(phys["pixel_contrast"]),
                "lung_frac": float(phys["lung_frac"]),
                "vascular_p95": float(phys["vascular_p95"]),
                "vascular_enh_frac": float(phys["vascular_enh_frac"]),
                "sharpness": float(phys["sharpness"]),
                "acq_time_sec": acq_time,
                "is_secondary": is_secondary,
                "z_range": z_range,
                "z_span_mm": round(z_span, 1),
                "reason": reason,
            }
        )

    # Filter tiny bolus/test passes purely by physics (slice count + mm span)
    has_full_pass = any(
        c["reason"] is None and (c["slices"] >= 48 or c["z_span_mm"] >= 120.0)
        for c in raw_candidates
    )
    for c in raw_candidates:
        if c["reason"] is None and has_full_pass and c["slices"] < 24 and c["z_span_mm"] < 50.0:
            c["reason"] = f"partial_or_bolus_pass ({c['slices']} slices, {c['z_span_mm']} mm)"

    eligible = [c for c in raw_candidates if c["reason"] is None]

    # Infer relative kernel sharpness when DICOM tags lacked lung vs soft labels
    if eligible:
        sharps = [c["sharpness"] for c in eligible if c["sharpness"] > 0]
        med_sharp = float(np.median(sharps)) if sharps else 0.0
        for c in eligible:
            if c["role"] == "unknown" and med_sharp > 0:
                if c["lung_frac"] >= 0.06 and c["sharpness"] >= med_sharp * 1.35:
                    c["role"] = "lung"
                elif c["sharpness"] <= med_sharp * 0.95:
                    c["role"] = "soft"

    # Cluster eligible axial series by 3D Z-axis anatomical coverage
    z_groups: list[dict] = []
    for c in sorted(eligible, key=lambda x: (-x["z_span_mm"], -x["slices"])):
        placed = False
        for grp in z_groups:
            if _z_overlap_ratio(grp["z_range"], c["z_range"]) >= 0.50:
                grp["items"].append(c)
                placed = True
                break
        if not placed:
            z_groups.append({"z_range": c["z_range"], "items": [c]})

    chosen_uids: list[str] = []
    chosen_time_buckets: set[int] = set()
    chosen_z_time_role: set[tuple[int, int | None, str]] = set()
    chosen_z_contrast_buckets: set[tuple[int, int | None]] = set()
    uid_to_zgroup: dict[str, int] = {}
    for gi, grp in enumerate(z_groups):
        for item in grp["items"]:
            uid_to_zgroup[item["series_instance_uid"]] = gi

    def _time_bucket(c: dict) -> int | None:
        t = c.get("acq_time_sec")
        return int(round(t / 8.0)) if t is not None else None

    def _select(c: dict) -> None:
        uid = c["series_instance_uid"]
        if uid not in chosen_uids:
            chosen_uids.append(uid)
            tb = _time_bucket(c)
            if tb is not None:
                chosen_time_buckets.add(tb)
            gi = uid_to_zgroup.get(uid, -1)
            chosen_z_time_role.add((gi, tb, c["role"]))
            if c["has_contrast"] or c["pixel_contrast"]:
                chosen_z_contrast_buckets.add((gi, tb))

    # Pass 1: One primary soft/non-bone baseline reconstruction per distinct anatomical Z-group
    for grp in z_groups:
        if len(chosen_uids) >= max_series:
            break
        items = grp["items"]
        soft_pool = [c for c in items if c["role"] in ("soft", "unknown") and not c["is_secondary"]]
        pick_pool = soft_pool or [c for c in items if not c["is_secondary"]] or items
        # Prefer full Z-span, 512x512 baseline (faster/cleaner CADS), non-contrast first
        best = max(
            pick_pool,
            key=lambda c: (
                round(c["z_span_mm"] / 15.0),
                1 if c["rows"] <= 512 and c["cols"] <= 512 else 0,
                c["slices"],
                0 if c["has_contrast"] else 1,
                -c["series_number"],
            ),
        )
        _select(best)

    # Pass 2: Add one sharp/lung reconstruction per Z-group (either DICOM lung window or sharpest aerated kernel)
    for grp in z_groups:
        if len(chosen_uids) >= max_series:
            break
        lung_pool = [
            c for c in grp["items"]
            if c["role"] == "lung" and not c["is_secondary"] and c["series_instance_uid"] not in chosen_uids
        ]
        if lung_pool:
            best_lung = max(lung_pool, key=lambda c: (c["slices"], c["z_span_mm"], c["sharpness"]))
            _select(best_lung)

    # Pass 3: Add peak IV-contrast / vascular-enhanced series per Z-group ONLY if that (Z-group, time_bucket) isn't already represented as contrast
    for gi, grp in enumerate(z_groups):
        if len(chosen_uids) >= max_series:
            break
        ce_pool = [
            c for c in grp["items"]
            if (c["has_contrast"] or c["pixel_contrast"])
            and not c["is_secondary"]
            and c["series_instance_uid"] not in chosen_uids
            and (gi, _time_bucket(c)) not in chosen_z_contrast_buckets
        ]
        if ce_pool:
            best_ce = max(
                ce_pool,
                key=lambda c: (1 if c["role"] in ("soft", "unknown") else 0, c["vascular_enh_frac"], c["vascular_p95"], c["z_span_mm"], c["slices"]),
            )
            _select(best_ce)

    # Pass 4: Maximize temporal phase diversity (add unseen AcquisitionTime phases like portal/delayed)
    remaining_phases = [
        c for c in eligible
        if c["series_instance_uid"] not in chosen_uids
        and not c["is_secondary"]
        and _time_bucket(c) is not None
        and _time_bucket(c) not in chosen_time_buckets
    ]
    for c in sorted(remaining_phases, key=lambda x: (x["z_span_mm"], x["slices"], x["vascular_enh_frac"]), reverse=True):
        if len(chosen_uids) >= max_series:
            break
        if _time_bucket(c) not in chosen_time_buckets:
            _select(c)

    # Pass 5: Add distinct role diversity (e.g., bone kernel) without adding coarser duplicates of already-selected (z_group, time_bucket, role)
    for c in sorted(eligible, key=lambda x: (0 if x["is_secondary"] else 1, x["slices"], x["z_span_mm"]), reverse=True):
        if len(chosen_uids) >= max_series:
            break
        gi = uid_to_zgroup.get(c["series_instance_uid"], -1)
        if (gi, _time_bucket(c), c["role"]) not in chosen_z_time_role:
            _select(c)

    chosen_set = set(chosen_uids)
    uid_to_candidate = {c["series_instance_uid"]: c for c in raw_candidates}
    selected_cands = [uid_to_candidate[uid] for uid in chosen_uids]

    # Map each selected series (0..N-1) to a canonical CADS index when multiple reconstructions
    # come from the exact same AcquisitionTime and anatomical Z-extent (e.g., MED 512x512 + INSPIRATION 768x768).
    selected_cads_map: list[int] = list(range(len(selected_cands)))
    for j, cj in enumerate(selected_cands):
        best_canon = j
        best_score = (cj["rows"] * cj["cols"], 0 if cj["role"] == "soft" else 1, j)
        for i, ci in enumerate(selected_cands):
            if i == j:
                continue
            if (
                ci["acq_time_sec"] is not None
                and cj["acq_time_sec"] is not None
                and abs(ci["acq_time_sec"] - cj["acq_time_sec"]) <= 3.0
                and _z_overlap_ratio(ci["z_range"], cj["z_range"]) >= 0.85
            ):
                score_i = (ci["rows"] * ci["cols"], 0 if ci["role"] == "soft" else 1, i)
                if score_i < best_score:
                    best_score = score_i
                    best_canon = i
        selected_cads_map[j] = best_canon
    # Ensure canonical roots point to themselves transitively
    for j in range(len(selected_cads_map)):
        root = selected_cads_map[j]
        while selected_cads_map[root] != root:
            root = selected_cads_map[root]
        selected_cads_map[j] = root

    for c in eligible:
        if c["series_instance_uid"] not in chosen_set:
            c["reason"] = "redundant_kernel_or_phase_for_ai (study fully represented by selected reconstructions)"

    has_contrast = any(
        (c["has_contrast"] or c["pixel_contrast"]) for c in raw_candidates if c["plane"] == "axial"
    )
    selected_series: list[dict] = [{"path": str(dicom_dir), "series_instance_uid": uid} for uid in chosen_uids]

    series_report: list[dict] = []
    for c in raw_candidates:
        included = c["reason"] is None
        series_report.append(
            {
                "series_number": c["series_number"],
                "series_instance_uid": c["series_instance_uid"],
                "description": c["description"],
                "image_type": c["image_type"],
                "slices": c["slices"],
                "matrix": c["matrix"],
                "slice_thickness_mm": c["slice_thickness_mm"],
                "slice_spacing_mm": c["slice_spacing_mm"],
                "plane": c["plane"],
                "role": c["role"],
                "has_contrast": c["has_contrast"],
                "pixel_contrast": c["pixel_contrast"],
                "vascular_p95": c["vascular_p95"],
                "sharpness": c["sharpness"],
                "z_span_mm": c["z_span_mm"],
                "window_center": c["window_center"],
                "window_width": c["window_width"],
                "included": included,
                "status": "INCLUDED" if included else f"SKIPPED: {c['reason']}",
            }
        )

    if not selected_series:
        raise RuntimeError("No valid 3D axial CT series found after geometry validation!")

    resolved_study_type = (
        int(study_type)
        if study_type is not None
        else _infer_fora_study_type(raw_candidates, first_datasets)
    )

    safe_study_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(study_id)).strip("_.-")[:64] or "medeep-ct-study"
    study = {
        "study_id": safe_study_id,
        "study_types": [resolved_study_type],
        "series": selected_series,
    }
    study_path = out_dir / "study.json"
    summary_path = out_dir / "series_summary.json"
    study_path.write_text(json.dumps(study, indent=2), encoding="utf-8")
    summary_path.write_text(
        json.dumps(
            {
                "skipped_non_ct_files": skipped_files,
                "contrast_series_present": has_contrast,
                "detected_study_type_id": resolved_study_type,
                "selected_series_count": len(selected_series),
                "selected_cads_map": selected_cads_map,
                "series": series_report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Prepared {len(selected_series)}/{len(series_report)} CT series (study_type={resolved_study_type}) -> {study_path}")
    for s in series_report:
        print(
            f"  [#{s['series_number']}] {s['description']} | {s['slices']} slices | "
            f"{s['matrix']} | {s['plane']} | role={s['role']} | ce={s['has_contrast']} | {s['status']}"
        )
    return study


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare any CT DICOM .zip or folder for FORA CT")
    p.add_argument("--input", type=Path, required=True, help="Path to CT .zip or DICOM folder")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for dicoms and study.json")
    p.add_argument("--study-id", default="pacs-ct-001")
    p.add_argument("--study-type", type=int, default=None, help="FORA protocol ID (0-28, 29=unknown; omit for auto-detect)")
    p.add_argument("--include-mpr", action="store_true", help="Also include sagittal/coronal MPR series")
    args = p.parse_args()
    inspect_and_prepare(args.input, args.out_dir, args.study_id, args.study_type, args.include_mpr)


if __name__ == "__main__":
    main()
