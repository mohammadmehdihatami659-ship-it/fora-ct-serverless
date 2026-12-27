#!/usr/bin/env python3
"""Zero-accuracy-loss exact DINOv2 caliper 2D lesion geometry exporter for FORA CT.

Runs the exact upstream `fora.reportgen.measure.caliper` inference code (same weights,
same zoom/expand passes, same random seeds, zero model edits) with a tiny in-memory
hook verified by exact string assertions so we capture the winning mask's:
  - exact 2D lesion centroid (`center_sra`, world RAS [S, R, A] mm)
  - exact long-axis & short-axis caliper endpoints (`long_axis_sra`, `short_axis_sra`)
  - exact sub-pixel 0.5 iso-contour polygon (`contour_sra`, <= 64 vertices)
  - exact source view / series index, pixel size, slice S mm, zoom/expand flags,
    raw mask dimensions, and calibration multiplier.

Also provides `--self-test` run at Docker build time to guarantee 100% patch,
syntax, contour-extraction, and coordinate-transform integrity before deployment.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

CACHE_SP = np.array([1.5, 0.5, 0.5], dtype=np.float64)
PATCH = np.array([2, 16, 16], dtype=np.float64)
IN_D = 32
RG_H = 96
RG_W = 96

# Standard marching-squares edge lookup table:
# corners: 0=(y,x), 1=(y,x+1), 2=(y+1,x+1), 3=(y+1,x)
# edges:   0=top(0-1), 1=right(1-2), 2=bottom(2-3), 3=left(3-0)
_MS_TABLE: dict[int, list[tuple[int, int]]] = {
    0: [],
    1: [(3, 0)],
    2: [(0, 1)],
    3: [(3, 1)],
    4: [(1, 2)],
    5: [(3, 0), (1, 2)],
    6: [(0, 2)],
    7: [(3, 2)],
    8: [(2, 3)],
    9: [(0, 2)],
    10: [(0, 1), (2, 3)],
    11: [(1, 2)],
    12: [(3, 1)],
    13: [(0, 1)],
    14: [(3, 0)],
    15: [],
}


class _PackSlice(io.RawIOBase):
    def __init__(self, path: str, offset: int, size: int) -> None:
        self._f = open(path, "rb", buffering=0)
        self._o = int(offset)
        self._n = int(size)
        self._p = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._p

    def seek(self, pos: int, whence: int = 0) -> int:
        if whence == 0:
            self._p = pos
        elif whence == 1:
            self._p += pos
        else:
            self._p = self._n + pos
        return self._p

    def readinto(self, b: Any) -> int:
        k = max(0, min(len(b), self._n - self._p))
        if k == 0:
            return 0
        self._f.seek(self._o + self._p)
        r = self._f.readinto(memoryview(b)[:k])
        self._p += r
        return r

    def close(self) -> None:
        try:
            self._f.close()
        finally:
            super().close()


def _build_series_geom(prov: dict[str, Any], series_index: int | None = None) -> dict[str, Any]:
    """Exact RAS resampling geometry matching `fora/reportgen/measure/crops.py:Series`."""
    from nibabel.orientations import axcodes2ornt, inv_ornt_aff, io_orientation, ornt_transform

    aff = np.asarray(prov["affine"], dtype=np.float64)
    shp = tuple(int(v) for v in prov["orig_shape"][:3])
    t = ornt_transform(io_orientation(aff), axcodes2ornt(("R", "A", "S")))
    aff_ras = aff @ inv_ornt_aff(t, shp)
    ras_shape = [0, 0, 0]
    for i in range(3):
        ras_shape[int(t[i, 0])] = shp[i]
    sp_ras = [float(s) if s > 0 else 1.0 for s in np.linalg.norm(aff_ras[:3, :3], axis=0)]
    n_in = np.array([ras_shape[2], ras_shape[0], ras_shape[1]], dtype=np.float64)  # (S, R, A)
    cur = np.array([sp_ras[2], sp_ras[0], sp_ras[1]], dtype=np.float64)
    n_out = np.array([max(1, int(n * c / tt)) for n, c, tt in zip(n_in, cur, CACHE_SP)], dtype=np.float64)
    y0, _y1, x0, _x1 = prov["body_crop_yxyx"]
    return {
        "aff_ras": aff_ras,
        "n_in": n_in,
        "n_out": n_out,
        "off": np.array([0.0, float(y0), float(x0)], dtype=np.float64),
        "series_index": int(series_index) if series_index is not None else prov.get("reconstruction_index"),
    }


def _load_view_geoms(cases_jsonl: str) -> list[dict[str, Any]]:
    import h5py

    geoms: list[dict[str, Any]] = []
    with open(cases_jsonl, "r", encoding="utf-8") as f:
        first_line = f.readline()
    if not first_line:
        return geoms
    case = json.loads(first_line)
    cache: dict[str, dict[str, Any]] = {}
    for vw in case.get("views", []):
        rel = str(vw.get("relative_file", ""))
        if rel not in cache:
            with h5py.File(_PackSlice(vw["file"], vw.get("offset", 0), vw["file_size"]), "r") as hf:
                pv = json.loads(hf.attrs["provenance_json"])
            cache[rel] = _build_series_geom(pv, vw.get("series"))
        geoms.append(cache[rel])
    return geoms


def cache_vox_to_sra(cache_vox: np.ndarray | list[float], geom: dict[str, Any]) -> list[float]:
    """Convert body-cropped cache-frame voxel [vz, vy, vx] (S, R, A) to world RAS [S, R, A] mm."""
    o = np.asarray(cache_vox, dtype=np.float64) + geom["off"]
    src = (o + 0.5) * geom["n_in"] / geom["n_out"] - 0.5  # (S, R, A)
    ras_idx = np.array([src[1], src[2], src[0]], dtype=np.float64)  # (R, A, S)
    aff_ras = geom["aff_ras"]
    ras_mm = aff_ras[:3, :3] @ ras_idx + aff_ras[:3, 3]
    return [float(ras_mm[2]), float(ras_mm[0]), float(ras_mm[1])]


def _view_pix_to_cache_vox(
    ry: float,
    rx: float,
    z_idx: int,
    tok: float,
    th: float,
    sh: np.ndarray,
    cvox: np.ndarray,
) -> np.ndarray:
    """Exact inverse matching `fora/reportgen/measure/caliper_model.py:view_coords`."""
    dz = (float(z_idx) - (IN_D - 1) / 2.0) * (tok / 2.0)
    dy = (float(ry) - (RG_H - 1) / 2.0) * (tok / 4.0)
    dx = (float(rx) - (RG_W - 1) / 2.0) * (tok / 4.0)
    c, s = math.cos(th), math.sin(th)
    p1 = c * dy - s * dx
    p2 = s * dy + c * dx
    mm = np.array([dz + float(sh[0]), p1 + float(sh[1]), p2 + float(sh[2])], dtype=np.float64)
    return np.asarray(cvox, dtype=np.float64) + mm / CACHE_SP


def _edge_key_and_pt(edge: int, y: int, x: int, g: np.ndarray, iso: float) -> tuple[tuple[str, int, int], tuple[float, float]]:
    if edge == 0:
        va, vb = float(g[y, x]), float(g[y, x + 1])
        t = 0.5 if abs(vb - va) < 1e-12 else max(0.0, min(1.0, (iso - va) / (vb - va)))
        return ("H", y, x), (float(y), float(x) + t)
    if edge == 1:
        va, vb = float(g[y, x + 1]), float(g[y + 1, x + 1])
        t = 0.5 if abs(vb - va) < 1e-12 else max(0.0, min(1.0, (iso - va) / (vb - va)))
        return ("V", y, x + 1), (float(y) + t, float(x + 1))
    if edge == 2:
        va, vb = float(g[y + 1, x + 1]), float(g[y + 1, x])
        t = 0.5 if abs(vb - va) < 1e-12 else max(0.0, min(1.0, (iso - va) / (vb - va)))
        return ("H", y + 1, x), (float(y + 1), float(x) + 1.0 - t)
    va, vb = float(g[y + 1, x]), float(g[y, x])
    t = 0.5 if abs(vb - va) < 1e-12 else max(0.0, min(1.0, (iso - va) / (vb - va)))
    return ("V", y, x), (float(y) + 1.0 - t, float(x))


def _rdp_open(pts: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    if len(pts) <= 2:
        return pts
    ax, ay = pts[0]
    bx, by = pts[-1]
    dx, dy = bx - ax, by - ay
    denom = math.hypot(dx, dy)
    max_d = -1.0
    max_i = 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i]
        if denom < 1e-12:
            d = math.hypot(px - ax, py - ay)
        else:
            d = abs(dy * px - dx * py + bx * ay - by * ax) / denom
        if d > max_d:
            max_d = d
            max_i = i
    if max_d > eps:
        left = _rdp_open(pts[: max_i + 1], eps)
        right = _rdp_open(pts[max_i:], eps)
        return left[:-1] + right
    return [pts[0], pts[-1]]


def _simplify_closed(loop: list[tuple[float, float]], max_pts: int = 64) -> list[tuple[float, float]]:
    if len(loop) <= 6:
        return loop
    # Split at the two farthest vertices so closed RDP preserves overall shape cleanly
    arr = np.asarray(loop, dtype=np.float64)
    d2 = ((arr[:, None, :] - arr[None, :, :]) ** 2).sum(-1)
    i0, i1 = np.unravel_index(int(np.argmax(d2)), d2.shape)
    if i0 > i1:
        i0, i1 = i1, i0
    if i0 == i1:
        return loop[:max_pts]
    arc1 = loop[i0 : i1 + 1]
    arc2 = loop[i1:] + loop[: i0 + 1]

    for eps in (0.18, 0.30, 0.45, 0.70, 1.00):
        s1 = _rdp_open(arc1, eps)
        s2 = _rdp_open(arc2, eps)
        merged = s1[:-1] + s2[:-1]
        if len(merged) <= max_pts:
            return merged if len(merged) >= 4 else loop[:: max(1, len(loop) // max_pts)][:max_pts]
    step = max(1, math.ceil(len(loop) / max_pts))
    return loop[::step][:max_pts]


def extract_contour_2d(prob: np.ndarray, comp: np.ndarray, iso: float = 0.5, max_pts: int = 64) -> list[tuple[float, float]]:
    """Extract the sub-pixel 0.5 iso-contour (ry, rx) of the single selected component `comp`."""
    masked = np.where(ndi.binary_dilation(comp, iterations=1), np.asarray(prob, dtype=np.float32), 0.0)
    g = np.pad(masked, 1, mode="constant", constant_values=0.0)
    H, W = g.shape
    coords: dict[tuple[str, int, int], tuple[float, float]] = {}
    adj: dict[tuple[str, int, int], list[tuple[str, int, int]]] = {}

    for y in range(H - 1):
        for x in range(W - 1):
            v0, v1, v2, v3 = g[y, x], g[y, x + 1], g[y + 1, x + 1], g[y + 1, x]
            idx = (
                (1 if v0 >= iso else 0)
                | (2 if v1 >= iso else 0)
                | (4 if v2 >= iso else 0)
                | (8 if v3 >= iso else 0)
            )
            if idx == 0 or idx == 15:
                continue
            segs = _MS_TABLE[idx]
            if idx == 5 and 0.25 * (v0 + v1 + v2 + v3) >= iso:
                segs = [(3, 2), (0, 1)]
            elif idx == 10 and 0.25 * (v0 + v1 + v2 + v3) >= iso:
                segs = [(0, 3), (1, 2)]
            for e_a, e_b in segs:
                ka, pa = _edge_key_and_pt(e_a, y, x, g, iso)
                kb, pb = _edge_key_and_pt(e_b, y, x, g, iso)
                coords[ka] = pa
                coords[kb] = pb
                adj.setdefault(ka, []).append(kb)
                adj.setdefault(kb, []).append(ka)

    if not adj:
        return []

    visited: set[tuple[str, int, int]] = set()
    best_loop: list[tuple[float, float]] = []
    for start in adj:
        if start in visited:
            continue
        cur = start
        prev: tuple[str, int, int] | None = None
        loop: list[tuple[float, float]] = []
        while True:
            visited.add(cur)
            py, px = coords[cur]
            loop.append((py - 1.0, px - 1.0))  # undo 1-px pad
            nxt = None
            for nb in adj.get(cur, ()):
                if nb != prev and nb not in visited:
                    nxt = nb
                    break
            if nxt is None:
                break
            prev = cur
            cur = nxt
        if len(loop) > len(best_loop):
            best_loop = loop

    if len(best_loop) < 3:
        return []
    return _simplify_closed(best_loop, max_pts=max_pts)


def build_axial2d_geom(
    prob: np.ndarray,
    px: float,
    m2: dict[str, Any] | None,
    z_idx: int,
    tok: float,
    th: float,
    sh: np.ndarray | list[float],
    cvox: np.ndarray | list[float],
    view_index: int,
    peak_tok: np.ndarray | list[int],
    view_geom: dict[str, Any],
    zoom_flag: bool,
    expand_val: float,
) -> dict[str, Any] | None:
    if m2 is None:
        return None
    comp = m2["comp"]
    pts = np.argwhere(comp).astype(np.float64)
    if len(pts) < 2:
        return None

    sh_arr = np.asarray(sh, dtype=np.float64)
    cvox_arr = np.asarray(cvox, dtype=np.float64)

    def to_sra(ry: float, rx: float) -> list[float]:
        cv = _view_pix_to_cache_vox(ry, rx, z_idx, tok, float(th), sh_arr, cvox_arr)
        return cache_vox_to_sra(cv, view_geom)

    # Exact outer-edge long-axis endpoints matching `L = ||hp[j]-hp[i]||*px + px`
    end0 = np.asarray(m2["ends"][0], dtype=np.float64)
    end1 = np.asarray(m2["ends"][1], dtype=np.float64)
    u = np.asarray(m2["u"], dtype=np.float64)
    n = np.asarray(m2["n"], dtype=np.float64)
    p_long0 = end0 - 0.5 * u
    p_long1 = end1 + 0.5 * u

    # Exact orthogonal short-axis segment matching `S = (pr.max()-pr.min())*px + px`
    pr = pts @ n
    u_mid = 0.5 * float((end0 + end1) @ u)
    p_short0 = u_mid * u + (float(pr.min()) - 0.5) * n
    p_short1 = u_mid * u + (float(pr.max()) + 0.5) * n

    cy, cx = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    center_sra = to_sra(cy, cx)
    contour_2d = extract_contour_2d(prob, comp, iso=0.5, max_pts=64)
    contour_sra = [to_sra(ry, rx) for ry, rx in contour_2d]

    peak_cvox = (np.asarray(peak_tok, dtype=np.float64) + 0.5) * PATCH - 0.5
    peak_mm_sra = cache_vox_to_sra(peak_cvox, view_geom)

    return {
        "source": "axial2d",
        "center_sra": center_sra,
        "long_axis_sra": [to_sra(float(p_long0[0]), float(p_long0[1])), to_sra(float(p_long1[0]), float(p_long1[1]))],
        "short_axis_sra": [to_sra(float(p_short0[0]), float(p_short0[1])), to_sra(float(p_short1[0]), float(p_short1[1]))],
        "contour_sra": contour_sra,
        "peak_token_mm_sra": peak_mm_sra,
        "raw_long_mm": float(m2["long"]),
        "raw_short_mm": float(m2["short"]),
        "pixel_mm": float(px),
        "slice_z_idx": int(z_idx),
        "slice_s_mm": float(center_sra[0]),
        "view_index": int(view_index),
        "series_index": view_geom.get("series_index"),
        "fov_mm": float(tok * 24.0),
        "zoom": bool(zoom_flag),
        "expand": float(expand_val),
    }


def build_3d_fallback_geom(
    mc: dict[str, Any] | None,
    view_index: int,
    peak_tok: np.ndarray | list[int],
    view_geom: dict[str, Any],
    tok: float,
    zoom_flag: bool,
    expand_val: float,
) -> dict[str, Any] | None:
    if mc is None or "centroid_cache_vox" not in mc:
        return None
    center_sra = cache_vox_to_sra(mc["centroid_cache_vox"], view_geom)
    long_pts = [cache_vox_to_sra(p, view_geom) for p in mc.get("long_cache_vox", [])]
    short_pts = [cache_vox_to_sra(p, view_geom) for p in mc.get("short_cache_vox", [])]
    peak_cvox = (np.asarray(peak_tok, dtype=np.float64) + 0.5) * PATCH - 0.5
    peak_mm_sra = cache_vox_to_sra(peak_cvox, view_geom)
    return {
        "source": "3d",
        "center_sra": center_sra,
        "long_axis_sra": long_pts,
        "short_axis_sra": short_pts,
        "contour_sra": [],
        "peak_token_mm_sra": peak_mm_sra,
        "raw_long_mm": float(mc["long_mm"]) if mc.get("long_mm") is not None else None,
        "raw_short_mm": float(mc["short_mm"]) if mc.get("short_mm") is not None else None,
        "pixel_mm": float(tok / 4.0),
        "slice_z_idx": None,
        "slice_s_mm": float(center_sra[0]),
        "view_index": int(view_index),
        "series_index": view_geom.get("series_index"),
        "fov_mm": float(tok * 24.0),
        "zoom": bool(zoom_flag),
        "expand": float(expand_val),
    }


def _patch_caliper_source(src: str) -> str:
    """Apply exact, asserted in-memory hooks to FORA `caliper.py` inference loop."""
    replacements = [
        (
            "                        res[j]['m2'] = CM.measure2d(torch.sigmoid(b['ax']['l2'][j]).cpu().numpy(), float(b['tok'][j]) / 4)",
            "                        _p1 = torch.sigmoid(b['ax']['l2'][j]).cpu().numpy(); _px1 = float(b['tok'][j]) / 4; _m21 = CM.measure2d(_p1, _px1)\n"
            "                        res[j]['m2'] = _m21\n"
            "                        res[j]['g2'] = _CALIPER_GEOM_HOOK(_p1, _px1, _m21, int(b['ax']['z'][j]), float(b['tok'][j]), float(b['th'][j]), b['sh'][j], b['cvox'][j], it, False, 1.0)",
        ),
        (
            "                            m2z = CM.measure2d(torch.sigmoid(b2['ax']['l2'][q]).cpu().numpy(), float(b2['tok'][q]) / 4)\n"
            "                            if m2z is not None: res[j]['m2'] = m2z",
            "                            _pz = torch.sigmoid(b2['ax']['l2'][q]).cpu().numpy(); _pxz = float(b2['tok'][q]) / 4; m2z = CM.measure2d(_pz, _pxz)\n"
            "                            if m2z is not None:\n"
            "                                res[j]['m2'] = m2z\n"
            "                                res[j]['g2'] = _CALIPER_GEOM_HOOK(_pz, _pxz, m2z, int(b2['ax']['z'][q]), float(b2['tok'][q]), float(b2['th'][q]), b2['sh'][q], b2['cvox'][q], it, True, 1.0)",
        ),
        (
            "                            m2x = CM.measure2d(torch.sigmoid(bx['ax']['l2'][0]).cpu().numpy(), float(bx['tok'][0]) / 4)\n"
            "                            if m2x is not None: R['m2'] = m2x",
            "                            _pxm = torch.sigmoid(bx['ax']['l2'][0]).cpu().numpy(); _pxv = float(bx['tok'][0]) / 4; m2x = CM.measure2d(_pxm, _pxv)\n"
            "                            if m2x is not None:\n"
            "                                R['m2'] = m2x\n"
            "                                R['g2'] = _CALIPER_GEOM_HOOK(_pxm, _pxv, m2x, int(bx['ax']['z'][0]), float(bx['tok'][0]), float(bx['th'][0]), bx['sh'][0], bx['cvox'][0], it, bool(R['zoom']), float(sc_))",
        ),
        (
            "                        rows.append(r); ndone += 1",
            "                        _CALIPER_SAVE_GEOM(it, R, mc)\n"
            "                        rows.append(r); ndone += 1",
        ),
    ]
    out = src
    for idx, (target, replacement) in enumerate(replacements, start=1):
        count = out.count(target)
        if count != 1:
            raise RuntimeError(f"caliper.py patch anchor #{idx} matched {count} times (expected 1)")
        out = out.replace(target, replacement, 1)
    return out


def _run_caliper_worker(geom_out: Path, caliper_args: list[str]) -> None:
    """Subprocess entry: runs patched upstream `fora.reportgen.measure.caliper` with geometry capture."""
    import fora.reportgen.measure.caliper as cal_mod

    geom_out.mkdir(parents=True, exist_ok=True)
    # Parse --cand and --cases from caliper_args without interfering with caliper.py
    cand_path = ""
    cases_path = ""
    for i, tok in enumerate(caliper_args):
        if tok == "--cand" and i + 1 < len(caliper_args):
            cand_path = caliper_args[i + 1]
        elif tok == "--cases" and i + 1 < len(caliper_args):
            cases_path = caliper_args[i + 1]

    cand_np = np.load(cand_path, allow_pickle=True)
    cand_views = {int(r): int(v) for r, v in zip(cand_np["row"], cand_np["view"])}
    view_geoms = _load_view_geoms(cases_path)

    def _geom_hook(
        prob: np.ndarray,
        px: float,
        m2: dict[str, Any] | None,
        z_idx: int,
        tok: float,
        th: float,
        sh: Any,
        cvox: Any,
        it: dict[str, Any],
        zoom_flag: bool,
        expand_val: float,
    ) -> dict[str, Any] | None:
        try:
            vi = cand_views.get(int(it["row"]), -1)
            if vi < 0 or vi >= len(view_geoms):
                return None
            return build_axial2d_geom(
                prob, px, m2, z_idx, tok, th, sh, cvox, vi, it["peak"], view_geoms[vi], zoom_flag, expand_val
            )
        except Exception as err:
            print(f"[caliper_geom_warn] hook t={it.get('t')}: {err}", flush=True)
            return None

    def _save_geom(it: dict[str, Any], R: dict[str, Any], mc: dict[str, Any] | None) -> None:
        try:
            g = R.get("g2")
            if g is None and mc is not None:
                vi = cand_views.get(int(it["row"]), -1)
                if 0 <= vi < len(view_geoms):
                    g = build_3d_fallback_geom(
                        mc, vi, it["peak"], view_geoms[vi], float(R["tok"]), bool(R["zoom"]), float(R["expand"])
                    )
            if g is not None:
                target_id = int(it["t"])
                tmp = geom_out / f".geom_{target_id}.tmp.json"
                tmp.write_text(json.dumps(g, allow_nan=False), encoding="utf-8")
                os.replace(tmp, geom_out / f"geom_{target_id}.json")
        except Exception as err:
            print(f"[caliper_geom_warn] save t={it.get('t')}: {err}", flush=True)

    cal_path = Path(cal_mod.__file__)
    patched_src = _patch_caliper_source(cal_path.read_text(encoding="utf-8"))
    compiled = compile(patched_src, str(cal_path), "exec")

    sys.argv = [str(cal_path), *caliper_args]
    ns: dict[str, Any] = {
        "__name__": "__main__",
        "__file__": str(cal_path),
        "__package__": "fora.reportgen.measure",
        "_CALIPER_GEOM_HOOK": _geom_hook,
        "_CALIPER_SAVE_GEOM": _save_geom,
    }
    exec(compiled, ns)


def run_calipers_with_geom(
    extent_dir: Path | str,
    out: Path | str,
    *,
    schema: dict[str, Any],
    groups: dict[str, Any],
    heads: dict[str, Path],
    scales: dict[str, dict[str, Any]],
    common_args: list[Any],
    workers: int = 2,
) -> dict[str, str]:
    """Drop-in replacement for `fora.reportgen.measure.lesion_measure.run` exporting `geom`."""
    from fora.reportgen.evidence.describe import measurement_phrase
    from fora.reportgen.measure.tables import tables_from_extent

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    T, C = tables_from_extent(sorted(Path(extent_dir).glob("extent_*.npz")), schema, out / "context.npz")
    if T is None:
        (out / "measurements.json").write_text("[]\n", encoding="utf-8")
        return {}
    np.savez(out / "cand.npz", **C)
    np.savez(out / "targets.npz", **T)

    fora_root = str(Path(__file__).resolve().parent / "FORA")
    if not Path(fora_root).exists():
        import fora  # type: ignore

        fora_root = str(Path(fora.__file__).resolve().parents[1])

    script_path = str(Path(__file__).resolve())
    for group, spec in groups.items():
        if not any([int(c), int(mt)] in spec["pairs"] for c, mt in zip(T["cls"], T["mt"])):
            continue
        group_out = out / group
        cmd = [
            sys.executable,
            script_path,
            "--caliper-worker",
            "--geom-out",
            str(group_out),
            "--",
            "infer",
            "--out",
            str(group_out),
            "--ckpt",
            str(heads[group]),
            "--cand",
            str(out / "cand.npz"),
            "--targets",
            str(out / "targets.npz"),
            "--exclude",
            spec["exclude"],
            "--split",
            "all",
            "--k",
            "1",
            "--workers",
            str(workers),
            *map(str, common_args),
        ]
        with open(out / f"{group}.log", "w", encoding="utf-8") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=fora_root)

    res: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    finite = lambda x: float(x) if np.isfinite(x) else None

    for group in groups:
        cal = scales[group]
        group_out = out / group
        for f in sorted(group_out.glob("cal_r*.npz")):
            with np.load(f) as z:
                for t, long_v, short_v, ins_v, empty in zip(z["t"], z["long"], z["short"], z["ins"], z["empty"]):
                    t = int(t)
                    c = int(T["cls"][t])
                    mt = int(T["mt"][t])
                    factor = float(np.exp(cal.get(f"{c}_{mt}", cal.get(f"t{mt}", 0.0))))
                    rec: dict[str, Any] = {
                        "index": c,
                        "group": group,
                        "source": "caliper",
                        "empty": bool(empty),
                        "long_mm": finite(long_v * factor) if not empty else None,
                        "short_mm": finite(short_v * factor) if not empty else None,
                        "inscribed_diameter_mm": finite(ins_v * factor) if not empty else None,
                        "calibration_multiplier": factor,
                        "view_index": int(C["view"][t]),
                        "peak_token_sra": C["peak"][t].tolist(),
                        "candidate_rank": 0,
                    }
                    geom_file = group_out / f"geom_{t}.json"
                    if not empty and geom_file.exists():
                        g = json.loads(geom_file.read_text(encoding="utf-8"))
                        g["calibration_multiplier"] = factor
                        rec["geom"] = g
                    records.append(rec)
                    if empty:
                        continue
                    text = measurement_phrase(mt, int(T["ycmp"][t]), bool(T["is_node"][t]), float(long_v) * factor, float(short_v) * factor, float(ins_v) * factor)
                    if text:
                        res[f"{T['case'][t]}|{c}"] = text

    (out / "measurements.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return res


def _self_test() -> None:
    """Verify upstream patch anchors, compilation, contour extractor, and RAS coordinate transform."""
    import fora.reportgen.measure.caliper as cal_mod
    import fora.reportgen.measure.caliper_model as cm

    cal_path = Path(cal_mod.__file__)
    patched = _patch_caliper_source(cal_path.read_text(encoding="utf-8"))
    compile(patched, str(cal_path), "exec")

    # Synthetic 6mm-ish disk at pixel center (47.5, 47.5) with px=0.25mm (tok=1.0)
    yy, xx = np.mgrid[:96, :96]
    dist = np.hypot(yy - 47.5, xx - 47.5)
    prob = np.clip(1.0 - (dist - 11.5) / 1.5, 0.0, 1.0).astype(np.float32)
    m2 = cm.measure2d(prob, 0.25)
    assert m2 is not None, "measure2d failed on synthetic disk"

    # Synthetic LPS-to-RAS identity affine with origin LPS=(-178, -5, 767.5) -> RAS=(178, 5, 767.5)
    aff_ras = np.array(
        [
            [0.5, 0.0, 0.0, 178.0],
            [0.0, 0.5, 0.0, 5.0],
            [0.0, 0.0, 1.5, 767.5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    geom = {
        "aff_ras": aff_ras,
        "n_in": np.array([189.0, 512.0, 512.0]),
        "n_out": np.array([189.0, 512.0, 512.0]),
        "off": np.array([0.0, 0.0, 0.0]),
        "series_index": 0,
    }
    g = build_axial2d_geom(
        prob, 0.25, m2, 16, 1.0, 0.0, np.zeros(3), np.array([100.0, 200.0, 250.0]), 0, [50, 12, 15], geom, True, 1.0
    )
    assert g is not None and len(g["contour_sra"]) >= 12, f"unexpected contour len: {g}"
    assert len(g["long_axis_sra"]) == 2 and len(g["short_axis_sra"]) == 2
    assert abs(g["center_sra"][0] - (767.5 + 100.0 * 1.5 + 0.25)) < 0.05, g["center_sra"]
    assert abs(g["center_sra"][1] - (178.0 + 200.0 * 0.5)) < 0.25, g["center_sra"]
    assert abs(g["center_sra"][2] - (5.0 + 250.0 * 0.5)) < 0.25, g["center_sra"]
    # Long-axis length in world mm matches raw_long_mm closely
    lp0, lp1 = np.array(g["long_axis_sra"][0]), np.array(g["long_axis_sra"][1])
    d_long = float(np.linalg.norm(lp1 - lp0))
    assert abs(d_long - g["raw_long_mm"]) < 0.05, (d_long, g["raw_long_mm"])
    print(f"[self-test OK] patch=4/4 contour={len(g['contour_sra'])}pts long={d_long:.2f}mm (expected {g['raw_long_mm']:.2f}mm)")


def main() -> None:
    if "--self-test" in sys.argv:
        _self_test()
        return
    if "--caliper-worker" in sys.argv:
        sep = sys.argv.index("--")
        head_argv = sys.argv[1:sep]
        caliper_args = sys.argv[sep + 1 :]
        ap = argparse.ArgumentParser()
        ap.add_argument("--caliper-worker", action="store_true")
        ap.add_argument("--geom-out", type=Path, required=True)
        ns = ap.parse_args(head_argv)
        _run_caliper_worker(ns.geom_out, caliper_args)
        return
    raise SystemExit("Usage: caliper_geom_export.py --self-test | --caliper-worker --geom-out DIR -- <caliper args>")


if __name__ == "__main__":
    main()
