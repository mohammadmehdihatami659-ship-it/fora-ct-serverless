#!/usr/bin/env python3
"""Exact 3D positive evidence heatmap exporter for untouched official FORA CT models.

Hooks `fora.reportgen.evidence.extract.ChunkWriter.add` in memory (restored in `finally`)
during `extract_ct_evidence(..., render=0, ...)` so we capture the exact token-level positive
evidence matrix `E` computed by FORA's frozen block-24 + organ-routed MIL classifier for EVERY
planned finding on ANY CT scan — with zero modification to FORA weights, logits, probabilities,
foci, or DINOv2 calipers, and zero extra GPU inference.

The world-grid aggregation, 4 mm Gaussian smoothing, anatomical family mask restriction,
99.5% quantile normalization scale, HDR50/HDR80 thresholds, and 0.30*scale contour threshold
match `fora/mil/evidence.py` and `fora/mil/render.py` directly.

Sparse payload format (`cellsB64`, ~2–8 KB per finding):
  gzip( uint32_le[n] flat_indices_C_order + uint8[n] quantized_value_1_to_255 )
where `flat_idx = (is * nr + ir) * na + ia` in the tightly cropped world-mm grid defined by
`shape = [ns, nr, na]`, `tokMm = [ts, tr, ta]`, and `originSra = [s0, r0, a0]` (center of
cell (0, 0, 0) in SRA mm).
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np


def encode_sparse_cells(flat_idx: np.ndarray, vals_u8: np.ndarray) -> str:
    """Pack sorted uint32 C-order indices + uint8 values into gzipped base64."""
    idx_arr = np.ascontiguousarray(flat_idx, dtype="<u4")
    val_arr = np.ascontiguousarray(vals_u8, dtype=np.uint8)
    raw = idx_arr.tobytes() + val_arr.tobytes()
    return base64.b64encode(gzip.compress(raw, compresslevel=6)).decode("ascii")


def decode_sparse_cells(b64: str, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of `encode_sparse_cells` (used by `--self-test`)."""
    raw = gzip.decompress(base64.b64decode(b64))
    idx_bytes = count * 4
    if len(raw) != idx_bytes + count:
        raise ValueError(f"Decoded byte length {len(raw)} != expected {idx_bytes + count}")
    idx_arr = np.frombuffer(raw[:idx_bytes], dtype="<u4").copy()
    val_arr = np.frombuffer(raw[idx_bytes:], dtype=np.uint8).copy()
    return idx_arr, val_arr


def _build_class_evidence_map(
    e: np.ndarray,
    W: np.ndarray,
    B: np.ndarray,
    tok: np.ndarray,
    cell: np.ndarray,
    grid_offset: np.ndarray,
    class_name: str,
    region_names: list[str],
    family_of_fn: Callable[[str], tuple[Any, list[str] | None]] | None,
    *,
    min_keep: float = 0.06,
    max_cells: int = 8000,
) -> dict[str, Any] | None:
    """Aggregate one finding's positive token evidence `e` onto the world token-cell grid."""
    from scipy.ndimage import gaussian_filter

    e = np.asarray(e, dtype=np.float64)
    gp = float(e.max()) if e.size else 0.0
    if gp <= 0.0:
        return None

    # Peak raw token position in SRA mm
    peak_sra = [round(float(x), 3) for x in W[int(np.argmax(e))]]

    # Exact world-grid pooling matching fora/mil/evidence.py:217-231
    o_ = np.lexsort((-e, cell[:, 2], cell[:, 1], cell[:, 0]))
    cs = cell[o_]
    starts = np.flatnonzero(np.r_[True, np.any(cs[1:] != cs[:-1], axis=1)])
    rep = o_[starts]
    cbits = np.bitwise_or.reduceat(B[o_], starts)
    uc = cs[starts]
    lo = uc.min(axis=0)
    shp = tuple(int(v) for v in (uc.max(axis=0) - lo + 1))
    I = tuple((uc - lo).T)

    G = np.zeros(shp, dtype=np.float32)
    G[I] = e[rep].astype(np.float32)
    HT = np.zeros(shp, dtype=bool)
    HT[I] = True

    sm = gaussian_filter(G, sigma=4.0 / tok, mode="constant")
    nzv = sm[sm > 0]
    if nzv.size == 0 or float(np.quantile(nzv, 0.995)) <= 0.0:
        return None

    # Anatomical family mask restriction matching fora/mil/evidence.py:236-248
    allow = HT.copy()
    restricted = False
    if family_of_fn is not None:
        fam = family_of_fn(class_name)[1] or None
        if fam:
            fb = np.int64(0)
            for kk in fam:
                if kk in region_names:
                    fb |= np.int64(1) << np.int64(region_names.index(kk))
            if fb != 0:
                CB = np.zeros(shp, dtype=np.int64)
                CB[I] = cbits
                a2 = HT & ((CB & fb) != 0)
                if a2.any() and float(sm[a2].sum()) > 0.0:
                    allow = a2
                    restricted = True

    vals_allow = sm[allow]
    nz_allow = vals_allow[vals_allow > 0]
    if nz_allow.size == 0:
        return None

    scale = float(np.quantile(nz_allow, 0.995))
    if scale <= 0.0:
        return None

    # Exact HDR50 & HDR80 thresholds matching fora/mil/evidence.py:250-255
    o2 = np.argsort(-vals_allow)
    cu = np.cumsum(vals_allow[o2]) / max(float(vals_allow.sum()), 1e-30)
    thr50 = float(vals_allow[o2[min(int(np.searchsorted(cu, 0.5)) + 1, len(o2)) - 1]])
    thr80 = float(vals_allow[o2[min(int(np.searchsorted(cu, 0.8)) + 1, len(o2)) - 1]])
    hdr50_norm = float(min(1.0, max(0.0, thr50 / scale)))
    hdr80_norm = float(min(1.0, max(0.0, thr80 / scale)))

    keep_thresh = min(float(min_keep), max(0.02, 0.5 * hdr80_norm))
    sm_norm = np.where(allow, sm / scale, 0.0)
    nz_coords = np.argwhere(sm_norm >= keep_thresh)
    if nz_coords.shape[0] == 0:
        best_coord = np.argwhere(allow)[int(np.argmax(vals_allow))]
        nz_coords = best_coord[None, :]

    nz_vals = sm_norm[tuple(nz_coords.T)]
    if nz_coords.shape[0] > max_cells:
        top_idx = np.argsort(-nz_vals)[:max_cells]
        nz_coords = nz_coords[top_idx]
        nz_vals = nz_vals[top_idx]

    # Tight bounding-box crop so browser trilinear interpolation is instant
    bmin = nz_coords.min(axis=0)
    bmax = nz_coords.max(axis=0)
    crop_shp = (bmax - bmin + 1).astype(np.int64)
    local = nz_coords - bmin[None, :]
    flat = (local[:, 0] * crop_shp[1] + local[:, 1]) * crop_shp[2] + local[:, 2]

    # Sort by flat index for deterministic order & stronger gzip compression
    srt = np.argsort(flat)
    flat = flat[srt]
    qvals = np.clip(np.rint(nz_vals[srt] * 255.0), 1, 255).astype(np.uint8)

    origin_sra = (lo + bmin + 0.5) * tok + grid_offset

    # Fraction of total smoothed positive mass captured inside the anatomical family mask
    tot_sm = float(sm[HT].sum())
    allow_frac = float(vals_allow.sum() / tot_sm) if tot_sm > 0 else 1.0

    return {
        "tokMm": [round(float(x), 4) for x in tok],
        "originSra": [round(float(x), 3) for x in origin_sra],
        "shape": [int(x) for x in crop_shp],
        "scale": float(scale),
        "contourThresh": 0.30,
        "hdr50Thresh": round(hdr50_norm, 4),
        "hdr80Thresh": round(hdr80_norm, 4),
        "restricted": bool(restricted),
        "peakSra": peak_sra,
        "cellCount": int(flat.size),
        "minKeep": round(float(keep_thresh), 4),
        "familyMassFrac": round(min(1.0, max(0.0, allow_frac)), 4),
        "cellsB64": encode_sparse_cells(flat, qvals),
    }


def extract_evidence_maps_from_res(
    clist: list[int],
    res: dict[str, Any],
    labels: list[str],
    region_names: list[str],
    family_of_fn: Callable[[str], tuple[Any, list[str] | None]] | None,
) -> dict[int, dict[str, Any]]:
    """Build sparse 3D evidence maps for every requested finding in `res`."""
    E = np.asarray(res["E"], dtype=np.float64)
    vinfo = res["vinfo"]
    if E.size == 0 or not vinfo:
        return {}

    W = np.concatenate([np.asarray(v["world"], dtype=np.float64) for v in vinfo])
    B = np.concatenate([np.asarray(v["bits"], dtype=np.int64) for v in vinfo])
    tok = np.asarray(vinfo[0]["tok"], dtype=np.float64)

    cell = np.floor(W / tok[None]).astype(np.int64)
    # Median residual aligns cell centers tightly to actual token centers on single/aligned grids
    grid_offset = np.median(W - (cell + 0.5) * tok[None], axis=0)

    out: dict[int, dict[str, Any]] = {}
    for q, cls_idx in enumerate(clist):
        cname = str(labels[int(cls_idx)]) if 0 <= int(cls_idx) < len(labels) else f"class_{cls_idx}"
        em = _build_class_evidence_map(
            E[:, q], W, B, tok, cell, grid_offset, cname, region_names, family_of_fn
        )
        if em is not None:
            out[int(cls_idx)] = em
    return out


def evidence_with_map(
    work: Path,
    config_path: Path,
    assets: Any,
    targets: list[int],
    labels: list[str],
    uid: str,
    device: Any,
    *,
    with_measurements: bool = False,
    render_jpegs: int = 0,
) -> dict[int, dict[str, Any]]:
    """Run official `extract_ct_evidence` (skipping unused JPEG renders by default) and capture
    exact 3D positive evidence heatmaps for every target finding."""
    from fora.regions import family_of
    from fora.reportgen.evidence import extract as ev_extract
    from fora.reportgen.evidence.finding_store import write_study_loc_dir
    from fora.reportgen.evidence.focus_tokens import build_store

    region_names = json.loads(assets.region_names.read_text())
    (work / "targets.json").write_text(
        json.dumps(dict(targets={uid: targets} if targets else {}, case2rep={uid: uid}))
    )
    (work / "case_ids.txt").write_text(uid + "\n")

    captured: dict[int, dict[str, Any]] = {}
    orig_add = ev_extract.ChunkWriter.add

    def _wrapped_add(self: Any, cid: Any, rep_uid: Any, clist: Any, res: Any, view_min_rel: float = 0.05, images: Any = None) -> Any:
        try:
            maps = extract_evidence_maps_from_res(list(clist), res, labels, region_names, family_of)
            captured.update(maps)
        except Exception as err:
            print(f"[evidence_map_warn] Failed to capture sparse heatmap: {err}", flush=True)
        return orig_add(self, cid, rep_uid, clist, res, view_min_rel, images)

    ev_extract.ChunkWriter.add = _wrapped_add
    try:
        ev_opts = dict(assets.config["evidence"])
        ev_opts["render"] = int(render_jpegs)
        ev_extract.extract_ct_evidence(
            config_path,
            assets.mil,
            work / "targets.json",
            work / "extent",
            cases=work / "case_ids.txt",
            cases_jsonl=str(work / "cases.jsonl"),
            cache_root=work / "cache",
            region_root=work / "regions",
            ct_dir=work,
            device=str(device),
            **ev_opts,
        )
    finally:
        ev_extract.ChunkWriter.add = orig_add

    if with_measurements and targets:
        raise NotImplementedError("Run lesion calipers after evidence_with_map() so GPU memory is clean.")

    loc, ft = work / "loc", work / "ftok"
    if targets:
        build_store(work / "extent", ft, labels, region_names, json.loads((work / "measurement_text.json").read_text()))
    write_study_loc_dir(loc, ft, uid, len(targets), labels, region_names)
    return captured


def _self_test() -> None:
    """Pure NumPy/SciPy verification: sparse roundtrip, family mask, peak & originSra alignment."""
    rng = np.random.default_rng(7)
    tok = np.array([3.0, 8.0, 8.0], dtype=np.float64)
    # Build synthetic 6x5x5 grid with exact sub-voxel world shift [0.7, -1.2, 2.3]
    shift = np.array([0.7, -1.2, 2.3], dtype=np.float64)
    zs, ys, xs = np.meshgrid(np.arange(6), np.arange(5), np.arange(5), indexing="ij")
    W = np.stack([zs.ravel(), ys.ravel(), xs.ravel()], axis=1).astype(np.float64) * tok[None] + 900.0 + shift[None]
    # Region 0 = lung_lll (indices around (2, 2, 2)), Region 1 = liver (far corner (5, 4, 4))
    B = np.zeros(len(W), dtype=np.int64)
    lung_mask = (zs.ravel() <= 3) & (ys.ravel() <= 3) & (xs.ravel() <= 3)
    B[lung_mask] = 1 << 0
    liver_mask = (zs.ravel() == 5) & (ys.ravel() == 4) & (xs.ravel() == 4)
    B[liver_mask] = 1 << 1

    # Put strong peak in lung at (2, 2, 2) and bogus leak in liver at (5, 4, 4)
    e = np.zeros(len(W), dtype=np.float64)
    pk_lung = int(np.ravel_multi_index((2, 2, 2), (6, 5, 5)))
    pk_liver = int(np.ravel_multi_index((5, 4, 4), (6, 5, 5)))
    e[pk_lung] = 10.0
    e[int(np.ravel_multi_index((2, 2, 3), (6, 5, 5)))] = 6.0
    e[pk_liver] = 4.0
    e += rng.uniform(0.0, 0.01, size=len(W))

    res = {"E": e[:, None], "vinfo": [{"world": W, "bits": B, "tok": tok}]}
    out = extract_evidence_maps_from_res(
        [42],
        res,
        labels=["x"] * 42 + ["Pulmonary infection"],
        region_names=["lung_lll", "liver"],
        family_of_fn=lambda _name: ("lung", ["lung_lll"]),
    )
    assert 42 in out, "Missing class 42 evidence map"
    em = out[42]
    assert em["restricted"] is True, "Expected lung family mask restriction"
    assert em["cellCount"] > 0 and em["cellCount"] <= 6 * 5 * 5
    assert 0.0 < em["hdr50Thresh"] <= 1.0 and 0.0 < em["hdr80Thresh"] <= em["hdr50Thresh"]

    idx, vals = decode_sparse_cells(em["cellsB64"], em["cellCount"])
    ns, nr, na = em["shape"]
    assert np.all(idx < ns * nr * na) and np.all(idx[:-1] < idx[1:]), "Indices must be strictly sorted & in-bounds"

    # Verify max reconstructed cell world center matches pk_lung within 0.01 mm and excludes liver!
    best_flat = int(idx[int(np.argmax(vals))])
    bi = best_flat // (nr * na)
    br = (best_flat % (nr * na)) // na
    ba = best_flat % na
    best_sra = np.array(em["originSra"]) + np.array([bi, br, ba]) * np.array(em["tokMm"])
    err_mm = float(np.linalg.norm(best_sra - W[pk_lung]))
    assert err_mm < 0.01, f"Peak alignment error too large: {err_mm:.4f} mm"

    # Confirm liver corner was excluded by family mask
    liver_sra = W[pk_liver]
    for f, v in zip(idx.tolist(), vals.tolist()):
        ii, rr, aa = f // (nr * na), (f % (nr * na)) // na, f % na
        pt = np.array(em["originSra"]) + np.array([ii, rr, aa]) * np.array(em["tokMm"])
        assert float(np.linalg.norm(pt - liver_sra)) > 1.0, "Liver leak should have been masked out"

    print(
        f"[evidence_map_export self-test] OK cells={em['cellCount']} b64_len={len(em['cellsB64'])} "
        f"hdr50={em['hdr50Thresh']} hdr80={em['hdr80Thresh']} err_mm={err_mm:.5f}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        _self_test()
    else:
        print("Use evidence_with_map() from run_ct_benchmark.py or pass --self-test.", file=sys.stderr)
        sys.exit(2)
