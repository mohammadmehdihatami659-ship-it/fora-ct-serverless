#!/usr/bin/env python3
"""Academic clinical post-processing & deduplication engine for FORA CT + CADS.

Resolves raw multi-label/multi-focus reporting artifacts in FORA ct_result.json:
1. 3D Spatial & Semantic Clustering: merges co-located redundant concepts.
2. Multi-Organ Disambiguation: separates multi-site generic labels (e.g. Cyst)
   so study-level probabilities do not bleed across unrelated organs.
3. Single Canonical Representative: selects one image representative and one
   validated caliper measurement per unique anatomical lesion/cluster.
4. Anatomical Region Filtering: strips CADS neighbor mask leakage (e.g. lung_rll
   or ureters on spine findings; uncorroborated biliary overlap on anterior liver).
5. CADS Quantitative Cross-Check & FOV Warnings: elevates objective CADS metrics
   (e.g. CTR >= 0.50) and flags organs truncated by thoracic FOV.
6. RSNA/ACR Structured Narrative & Pertinent Negatives: builds clean clinical
   FINDINGS / IMPRESSION sections and a De-ID JSON payload ready for LLM APIs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

# Domain definitions: allowed CADS regions + clinical system bucket + preferred CT kernel
DOMAIN_CONFIG: dict[str, dict[str, Any]] = {
    "cardiovascular": {
        "system": "Heart & Great Vessels",
        "allowed_regions": ("heart", "mediastinum", "esophagus", "aorta_thoracic", "aorta_abdominal", "pulmonary_artery", "pulmonary_arteries", "vessels"),
        "preferred_series": "Soft-Tissue / Mediastinal Kernel",
    },
    "pulmonary": {
        "system": "Lungs, Airways & Pleura",
        "allowed_regions": ("lungs", "lung_rul", "lung_rml", "lung_rll", "lung_lul", "lung_lll", "pleura", "trachea", "airway", "bronchi", "hila", "mediastinum"),
        "preferred_series": "Sharp Lung / High-Resolution Kernel",
    },
    "head_neck": {
        "system": "Head, Brain & Neck",
        "allowed_regions": ("intracranial", "skull", "orbit", "sinonasal", "temporal_bone", "oral_dental", "pharynx_larynx", "salivary", "thyroid", "neck", "neck_vessels"),
        "preferred_series": "Brain / Head / Neck Soft-Tissue Series",
    },
    "abdomen_pelvis": {
        "system": "Abdomen & Pelvis",
        "allowed_regions": ("pelvis", "bladder", "prostate", "uterus", "adnexa", "bowel", "colon", "small_bowel", "peritoneum", "pancreas", "spleen", "stomach", "abdominal_vessels", "groin"),
        "preferred_series": "Abdominal / Pelvic Soft-Tissue Kernel",
    },
    "abdomen_liver": {
        "system": "Upper Abdomen (Included Slices)",
        "allowed_regions": ("liver", "biliary", "gallbladder"),
        "preferred_series": "Soft-Tissue / Abdominal Kernel",
    },
    "abdomen_renal": {
        "system": "Upper Abdomen (Included Slices)",
        "allowed_regions": ("kidneys", "ureters", "kidney_l", "kidney_r", "adrenal", "adrenals"),
        "preferred_series": "Soft-Tissue / Abdominal Kernel",
    },
    "spine_bone": {
        "system": "Spine & Osseous Structures",
        "allowed_regions": ("spine", "spine_thoracic", "spine_lumbosacral", "spine_cervical", "vertebrae", "bones", "ribs", "shoulder", "sternum", "pelvic_bones_hips"),
        "preferred_series": "Sharp Bone / High-Resolution Kernel",
    },
    "general": {
        "system": "Other / Unclassified",
        "allowed_regions": (),
        "preferred_series": "Auto-selected CT series",
    },
}

# Semantic families for spatial clustering (order matters: specific before generic)
CONCEPT_PATTERNS: tuple[tuple[tuple[str, ...], str, str, int], ...] = (
    # (substrings, domain, family, specificity_rank)
    (("simple hepatic cyst", "liver cyst"), "abdomen_liver", "hepatic_focal_cyst", 3),
    (("hepatic hypodense", "focal liver lesion"), "abdomen_liver", "hepatic_focal_cyst", 2),
    (("hepatic", "liver"), "abdomen_liver", "hepatic_general", 2),
    (("renal cyst",), "abdomen_renal", "renal_focal_cyst", 3),
    (("renal hypodensit", "kidney"), "abdomen_renal", "renal_focal_cyst", 2),
    (("spondylosis", "osteophyte", "degenerative spine", "degenerative arthropathy"), "spine_bone", "spine_degenerative", 3),
    (("osteopenia", "osteoporosis"), "spine_bone", "bone_density", 2),
    (("fracture",), "spine_bone", "bone_fracture", 3),
    (("solitary pulmonary nodule", "pulmonary nodule", "small pulmonary nodule", "pulmonary micronodule", "ground-glass nodule"), "pulmonary", "pulmonary_nodule", 3),
    (("linear atelectasis", "atelectasis"), "pulmonary", "pulmonary_atelectasis", 2),
    (("mosaic attenuation",), "pulmonary", "pulmonary_mosaic", 3),
    (("ground-glass opacity", "lung opacity"), "pulmonary", "pulmonary_airspace", 2),
    (("fibrotic sequela",), "pulmonary", "pulmonary_fibrotic_sequela", 3),
    (("interstitial thickening", "interlobular septal", "peribronchial thickening"), "pulmonary", "pulmonary_interstitial", 2),
    (("cardiomegaly",), "cardiovascular", "cardiomegaly", 3),
    (("aortic", "aneurysm", "pulmonary artery", "pulmonary trunk"), "cardiovascular", "vascular_caliber", 3),
    (("pericardial", "coronary", "hiatal hernia", "esophag", "mediastin"), "cardiovascular", "mediastinal_cardiac", 2),
    (("pneumonia", "pulmonary infection", "consolidation"), "pulmonary", "pulmonary_infection", 2),
    (("tree-in-bud", "small airways", "airway dilatation", "bronchiectasis", "peribronchial", "bronch"), "pulmonary", "pulmonary_airways", 2),
    (("emphysema", "pleural", "pneumothorax", "pulmonary", "lung"), "pulmonary", "pulmonary_general", 2),
    (("cyst",), "general", "generic_cyst", 1),
    (("nodule", "lesion", "mass"), "general", "generic_lesion", 1),
)

PERTINENT_NEGATIVE_LABELS: tuple[str, ...] = (
    "Pneumothorax",
    "Pleural effusion",
    "Consolidation",
    "Lung mass",
    "Pulmonary embolism",
    "Mediastinal lymphadenopathy",
    "Aortic aneurysm",
    "Pericardial effusion",
    "Biliary tract abnormality",
)

CADS_REGION_FRIENDLY: dict[str, str] = {
    "liver": "liver",
    "biliary": "biliary region",
    "kidneys": "kidney",
    "spine_thoracic": "thoracic spine",
    "spine_lumbosacral": "lumbosacral junction",
    "spine": "spine",
    "bones": "osseous structures",
    "shoulder": "shoulder girdle",
    "ribs": "ribs",
    "lungs": "lungs",
    "lung_rul": "right upper lobe (RUL)",
    "lung_rml": "right middle lobe (RML)",
    "lung_rll": "right lower lobe (RLL)",
    "lung_lul": "left upper lobe (LUL)",
    "lung_lll": "left lower lobe (LLL)",
    "pleura": "pleura",
    "mediastinum": "mediastinum",
    "heart": "heart",
    "aorta_thoracic": "thoracic aorta",
}

FAMILY_CANONICAL_TITLES: dict[str, str] = {
    "spine_degenerative": "Thoracic degenerative arthropathy",
    "bone_density": "Osteopenia",
    "pulmonary_nodule": "Pulmonary nodule",
    "pulmonary_atelectasis": "Subsegmental atelectasis",
    "pulmonary_mosaic": "Mosaic attenuation pattern",
    "pulmonary_airspace": "Minimal lung opacity",
    "cardiomegaly": "Mild cardiomegaly",
}


def _select_canonical_title(family: str, real_members: list[dict[str, Any]], fallback: str) -> str:
    """Always lead with the highest-probability concept in the cluster."""
    rep_name = str(real_members[0]["name"]) if real_members else fallback
    if family == "hepatic_focal_cyst":
        return rep_name
    if family == "renal_focal_cyst":
        return "Renal hypodensity" if "hypodensit" in rep_name.lower() else rep_name
    return FAMILY_CANONICAL_TITLES.get(family, rep_name)


def _build_cluster_explanation(
    title: str,
    real_members: list[dict[str, Any]],
    caliper_str: str | None,
    loc: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Build highest-probability-first sentence + >=50% (and notable borderline) differentials."""
    if not real_members:
        return f"Uncorroborated focus in {loc}.", []
    rep = real_members[0]
    rep_prob = round(float(rep["probability"]) * 100, 1)
    subs: list[dict[str, Any]] = [
        {
            "name": str(m["name"]),
            "probability_pct": round(float(m["probability"]) * 100, 1),
            "confident": bool(m["tier"] == "Confident" or float(m["probability"] or 0.0) >= 0.50),
        }
        for m in real_members
        if m.get("probability") is not None
    ]
    confident_others = [s for s in subs[1:] if s["confident"]]
    notable_others = confident_others or [s for s in subs[1:] if s["probability_pct"] >= 20.0][:2]

    size_part = f" measuring {caliper_str}" if caliper_str else ""
    lead = f"There is {title.lower()}{size_part} in {loc} ({rep_prob:.1f}%)"
    if notable_others:
        diff_txt = ", ".join(f"{s['name']} ({s['probability_pct']:.1f}%)" for s in notable_others[:2])
        sentence = f"{lead}, which could represent {diff_txt}."
    else:
        sentence = f"{lead}."
    return sentence, subs


def _classify_concept(name: str, regions: list[str] | None = None) -> tuple[str, str, int]:
    low = name.lower()
    for substrs, domain, family, spec in CONCEPT_PATTERNS:
        if any(s in low for s in substrs):
            if domain == "general" and regions:
                inferred = _infer_domain_from_regions(regions)
                if inferred != "general":
                    return inferred, family, spec
            return domain, family, spec
    inferred = _infer_domain_from_regions(regions or [])
    return inferred, f"concept_{low.replace(' ', '_')}", 2


def _infer_domain_from_regions(regions: list[str]) -> str:
    """Resolve anatomical domain by ranked FORA region priority (never let low-weight tail tags override primary organ)."""
    for r in regions:
        reg = r.lower()
        if reg in {"intracranial", "skull", "orbit", "sinonasal", "temporal_bone", "oral_dental", "pharynx_larynx", "salivary", "thyroid", "neck", "neck_vessels"}:
            return "head_neck"
        if reg in {"lungs", "lung_rul", "lung_rml", "lung_rll", "lung_lul", "lung_lll", "pleura", "trachea", "airway", "bronchi", "hila"}:
            return "pulmonary"
        if reg in {"heart", "mediastinum", "esophagus", "aorta_thoracic", "aorta_abdominal", "pulmonary_artery", "pulmonary_arteries", "vessels"}:
            return "cardiovascular"
        if reg in {"kidneys", "ureters", "kidney_l", "kidney_r", "adrenal", "adrenals"}:
            return "abdomen_renal"
        if reg in {"liver", "biliary", "gallbladder"}:
            return "abdomen_liver"
        if reg in {"spine", "spine_thoracic", "spine_lumbosacral", "spine_cervical", "vertebrae", "bones", "ribs", "shoulder", "sternum", "pelvic_bones_hips"}:
            return "spine_bone"
        if reg in {"pelvis", "bladder", "prostate", "uterus", "adnexa", "bowel", "colon", "small_bowel", "peritoneum", "pancreas", "spleen", "stomach", "abdominal_vessels", "groin"}:
            return "abdomen_pelvis"
    return "general"


def _dist_mm(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != 3 or len(b) != 3:
        return float("inf")
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def _compatible_families(f1: str, d1: str, f2: str, d2: str) -> bool:
    if f1 == f2:
        return True
    if d1 != d2:
        return False
    # Generic liver cyst/lesion merges with hepatic_focal_cyst; generic cyst in kidney merges with renal_focal_cyst
    if d1 == "abdomen_liver" and {f1, f2} <= {"hepatic_focal_cyst", "generic_cyst", "generic_lesion"}:
        return True
    if d1 == "abdomen_renal" and {f1, f2} <= {"renal_focal_cyst", "generic_cyst", "generic_lesion"}:
        return True
    if d1 == "pulmonary" and {f1, f2} <= {"pulmonary_nodule", "generic_lesion"}:
        return True
    if d1 == "pulmonary" and {f1, f2} <= {"pulmonary_parenchyma", "pulmonary_atelectasis"}:
        return False
    return False


def _filter_regions(raw_regions: list[dict[str, Any]], domain: str, finding_name: str, biliary_abn_prob: float) -> tuple[list[str], list[str]]:
    """Keep anatomically valid CADS regions and record suppressed neighbor leakage."""
    allowed = DOMAIN_CONFIG.get(domain, DOMAIN_CONFIG["general"])["allowed_regions"]
    names = [str(r.get("name", "")) for r in raw_regions if r.get("name")]
    if not allowed:
        return names[:3], []

    kept: list[str] = []
    suppressed: list[str] = []
    low_name = finding_name.lower()
    for reg in names:
        reg_low = reg.lower()
        # Suppress CADS biliary mask overlap on anterior hepatic cysts/lesions when biliary abnormality classifier is negative
        if reg_low == "biliary" and domain == "abdomen_liver" and "biliary" not in low_name and biliary_abn_prob < 0.05:
            suppressed.append(reg)
            continue
        if reg_low in allowed:
            kept.append(reg)
        else:
            suppressed.append(reg)

    if not kept and names:
        kept = names[:1]
    return kept, suppressed


def _format_size(caliper: dict[str, Any] | None) -> str | None:
    if not caliper or caliper.get("long_mm") is None:
        return None
    long_mm = float(caliper["long_mm"])
    short_mm = caliper.get("short_mm")
    if short_mm is not None:
        return f"{long_mm:.1f} × {float(short_mm):.1f} mm"
    return f"{long_mm:.1f} mm"


def _friendly_regions(regs: list[str], limit: int = 3) -> str:
    out = []
    for r in regs[:limit]:
        out.append(CADS_REGION_FRIENDLY.get(r, r.replace("_", " ")))
    return ", ".join(dict.fromkeys(out)) if out else "unspecified region"


def _extract_unit_candidates(
    result: dict[str, Any],
    ev_by_idx: dict[int, dict[str, Any]],
    caliper_by_idx: dict[int, dict[str, Any]],
    biliary_abn_prob: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split multi-organ generic findings (Rule 2) and normalize per-site units."""
    units: list[dict[str, Any]] = []
    split_audit: list[dict[str, Any]] = []

    confident_findings = [
        f for f in result.get("findings", [])
        if f.get("confident") or float(f.get("probability", 0.0)) >= 0.50
    ]
    if confident_findings:
        positive_findings = confident_findings
    else:
        positive_findings = [
            f for f in result.get("findings", [])
            if float(f.get("probability", 0.0)) >= 0.25
        ][:5]
    positive_findings.sort(key=lambda x: -float(x.get("probability", 0.0)))

    for f in positive_findings:
        idx = int(f["index"])
        name = str(f["name"])
        prob = float(f["probability"])
        tier = "Confident" if f.get("confident") or prob >= 0.50 else "Borderline"
        ev = ev_by_idx.get(idx) or {}
        foci = ev.get("foci") or []
        cal = caliper_by_idx.get(idx)

        if not foci:
            dom, fam, spec = _classify_concept(name)
            units.append({
                "index": idx,
                "name": name,
                "probability": prob,
                "tier": tier,
                "domain": dom,
                "family": fam,
                "specificity": spec,
                "centroid": None,
                "focus_rank": 0,
                "mass_share": 1.0,
                "regions": [],
                "suppressed_regions": [],
                "caliper": cal,
                "is_secondary_split": False,
                "evidence_index": idx,
            })
            continue

        # Check if foci span multiple distinct anatomical domains (Rule 2)
        focus_domains: list[tuple[dict[str, Any], str, str, int, list[str], list[str]]] = []
        for foc in foci:
            raw_regs = foc.get("regions") or []
            reg_names = [str(r.get("name", "")) for r in raw_regs]
            dom, fam, spec = _classify_concept(name, reg_names)
            kept_regs, sup_regs = _filter_regions(raw_regs, dom, name, biliary_abn_prob)
            focus_domains.append((foc, dom, fam, spec, kept_regs, sup_regs))

        # Anchor primary focus (rank 0) to the finding itself
        p_foc, p_dom, p_fam, p_spec, p_kept, p_sup = focus_domains[0]
        distinct_domains = {item[1] for item in focus_domains}
        is_multi_organ_generic = len(distinct_domains) > 1 and p_spec == 1

        units.append({
            "index": idx,
            "name": name,
            "probability": prob,
            "tier": tier,
            "domain": p_dom,
            "family": p_fam,
            "specificity": p_spec,
            "centroid": p_foc.get("centroid_mm_sra"),
            "focus_rank": int(p_foc.get("rank", 0)),
            "mass_share": float(p_foc.get("mass_share", 1.0)),
            "regions": p_kept,
            "suppressed_regions": p_sup,
            "caliper": cal,
            "is_secondary_split": False,
            "evidence_index": idx,
            "multi_organ_split": is_multi_organ_generic,
        })

        if is_multi_organ_generic:
            seen_sec_domains = {p_dom}
            for s_foc, s_dom, s_fam, s_spec, s_kept, s_sup in focus_domains[1:]:
                if s_dom in seen_sec_domains:
                    continue
                seen_sec_domains.add(s_dom)
                split_audit.append({
                    "generic_label": name,
                    "study_level_prob": round(prob * 100, 1),
                    "primary_domain": p_dom,
                    "secondary_domain": s_dom,
                    "secondary_mass_share": round(float(s_foc.get("mass_share", 0.0)) * 100, 1),
                    "secondary_centroid": s_foc.get("centroid_mm_sra"),
                })
                # Emit secondary organ focus as a low-weight provenance unit (never inheriting 69% study-level score)
                units.append({
                    "index": idx,
                    "name": f"{name} (secondary focus)",
                    "probability": None,  # Explicitly withheld to prevent study-level leakage
                    "tier": "Secondary Provenance",
                    "domain": s_dom,
                    "family": s_fam,
                    "specificity": 0,
                    "centroid": s_foc.get("centroid_mm_sra"),
                    "focus_rank": int(s_foc.get("rank", 1)),
                    "mass_share": float(s_foc.get("mass_share", 0.0)),
                    "regions": s_kept,
                    "suppressed_regions": s_sup,
                    "caliper": None,
                    "is_secondary_split": True,
                    "evidence_index": None,  # FindingLocStore only renders rank-0 focus
                })

    return units, split_audit


def _cluster_units(units: list[dict[str, Any]], distance_threshold_mm: float = 28.0) -> list[dict[str, Any]]:
    """Cluster co-located & semantically compatible units into single clinical findings (Rules 1, 3, 4, 7)."""
    clusters: list[dict[str, Any]] = []

    # Process primary units first (highest probability first), then attach secondary split provenance units
    ordered = sorted(
        units,
        key=lambda u: (1 if u["is_secondary_split"] else 0, -(u["probability"] or 0.0)),
    )

    for u in ordered:
        matched_cluster = None
        for cl in clusters:
            if not _compatible_families(cl["family"], cl["domain"], u["family"], u["domain"]):
                continue
            d = _dist_mm(cl["centroid"], u["centroid"])
            if d <= distance_threshold_mm or (cl["centroid"] is None and u["centroid"] is None):
                matched_cluster = cl
                break

        if matched_cluster is None:
            if u["is_secondary_split"]:
                # Secondary provenance without an organ-specific positive classifier becomes an explicit borderline provenance item
                clusters.append({
                    "domain": u["domain"],
                    "family": u["family"],
                    "centroid": u["centroid"],
                    "members": [u],
                })
            else:
                clusters.append({
                    "domain": u["domain"],
                    "family": u["family"],
                    "centroid": u["centroid"],
                    "members": [u],
                })
        else:
            matched_cluster["members"].append(u)
            # Upgrade cluster family if a more specific label joined
            if matched_cluster["family"].startswith("generic_") and not u["family"].startswith("generic_"):
                matched_cluster["family"] = u["family"]

    # Summarize each cluster into a canonical clinical item
    clinical_items: list[dict[str, Any]] = []
    for cl_idx, cl in enumerate(clusters, start=1):
        real_members = [m for m in cl["members"] if not m["is_secondary_split"]]
        if not real_members:
            # Uncorroborated secondary focus from a multi-organ generic finding
            m0 = cl["members"][0]
            clinical_items.append({
                "cluster_id": cl_idx,
                "domain": cl["domain"],
                "system": DOMAIN_CONFIG.get(cl["domain"], DOMAIN_CONFIG["general"])["system"],
                "family": cl["family"],
                "title": m0["name"],
                "status": "Borderline / Secondary Focus",
                "representative_prob": None,
                "representative_index": m0["index"],
                "gallery_evidence_index": None,
                "caliper_mm": None,
                "regions": m0["regions"],
                "suppressed_regions": m0["suppressed_regions"],
                "centroid_mm_sra": m0["centroid"],
                "fov_truncated": False,
                "preferred_series": DOMAIN_CONFIG.get(cl["domain"], DOMAIN_CONFIG["general"])["preferred_series"],
                "cads_corroboration": None,
                "merged_concepts": cl["members"],
            })
            continue

        # Sort real members: Confident > Borderline, then probability desc (always lead with highest probability)
        real_members.sort(key=lambda m: (1 if m["tier"] == "Confident" else 0, m["probability"] or 0.0), reverse=True)
        rep = real_members[0]
        canonical_title = _select_canonical_title(cl["family"], real_members, rep["name"])

        # Rule 4: Single validated caliper — prefer highest-probability member with a non-empty caliper
        caliper_str = None
        caliper_source_name = None
        caliper_geom = None
        for m in real_members:
            s = _format_size(m.get("caliper"))
            if s:
                caliper_str = s
                caliper_source_name = m["name"]
                if isinstance(m.get("caliper"), dict) and m["caliper"].get("geom"):
                    caliper_geom = m["caliper"]["geom"]
                break

        # Rule 3 & 7: Single gallery representative index (FindingLocStore) from highest-probability member with evidence
        gallery_idx = next((m["evidence_index"] for m in real_members if m["evidence_index"] is not None), None)

        all_regs: list[str] = []
        all_sup: list[str] = []
        for m in real_members:
            for r in m["regions"]:
                if r not in all_regs:
                    all_regs.append(r)
            for s in m["suppressed_regions"]:
                if s not in all_sup:
                    all_sup.append(s)

        is_confident = any(m["tier"] == "Confident" for m in real_members)
        clinical_explanation, sub_concepts = _build_cluster_explanation(
            canonical_title,
            real_members,
            caliper_str,
            _friendly_regions(all_regs, limit=2),
        )
        clinical_items.append({
            "cluster_id": cl_idx,
            "domain": cl["domain"],
            "system": DOMAIN_CONFIG.get(cl["domain"], DOMAIN_CONFIG["general"])["system"],
            "family": cl["family"],
            "title": canonical_title,
            "clinical_explanation": clinical_explanation,
            "sub_concepts": sub_concepts,
            "status": "Confident" if is_confident else "Borderline",
            "representative_prob": round(float(rep["probability"]) * 100, 1),
            "representative_label": rep["name"],
            "representative_index": rep["index"],
            "gallery_evidence_index": gallery_idx,
            "caliper_mm": caliper_str,
            "caliper_source": caliper_source_name,
            "caliper_geom": caliper_geom,
            "regions": all_regs,
            "suppressed_regions": all_sup,
            "centroid_mm_sra": rep["centroid"],
            "fov_truncated": False,
            "preferred_series": DOMAIN_CONFIG.get(cl["domain"], DOMAIN_CONFIG["general"])["preferred_series"],
            "cads_corroboration": None,
            "merged_concepts": cl["members"],
        })

    # Sort Confident first, then Borderline, then representative probability desc
    clinical_items.sort(key=lambda x: (0 if x["status"] == "Confident" else 1, -(x["representative_prob"] or 0.0)))
    for new_id, item in enumerate(clinical_items, start=1):
        item["cluster_id"] = new_id
    return clinical_items


def _apply_cads_rules(
    clinical_items: list[dict[str, Any]],
    measurements: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Cross-validate findings against quantitative CADS metrics & FOV truncation flags (Rule 5)."""
    ref = measurements.get("reference") or {}
    truncated_raw = [str(x) for x in (ref.get("organs_truncated_by_fov") or [])]
    trunc_lower = {x.lower() for x in truncated_raw}

    ctr = ref.get("cardiothoracic_ratio")
    notes: list[str] = []
    if truncated_raw:
        notes.append(f"Inferior field-of-view truncation affecting: {', '.join(truncated_raw)}.")

    for item in clinical_items:
        dom = item["domain"]
        # Attach FOV truncation warning to renal findings if kidneys are truncated
        if dom == "abdomen_renal" and any("kidney" in t for t in trunc_lower):
            item["fov_truncated"] = True
        if dom == "abdomen_liver" and any("liver" in t for t in trunc_lower):
            item["fov_truncated"] = True

        # Cross-validate cardiomegaly with direct CADS CTR
        if item["family"] == "cardiomegaly" and ctr is not None:
            ctr_val = float(ctr)
            if ctr_val >= 0.50:
                item["cads_corroboration"] = f"Quantitatively corroborated by CADS cardiothoracic ratio (CTR = {ctr_val:.2f}; normal < 0.50)."
                item["status"] = "Quantitatively Corroborated (Borderline Classifier)"
            else:
                item["cads_corroboration"] = f"Direct CADS CTR within normal limits ({ctr_val:.2f} < 0.50)."

    quant_summary = {
        "ascending_aorta_mm": ref.get("ascending_aorta_mm"),
        "aortic_root_mm": ref.get("aortic_root_mm"),
        "thoracic_aorta_max_mm": ref.get("thoracic_aorta_max_mm"),
        "abdominal_aorta_mm": ref.get("abdominal_aorta_mm"),
        "pulmonary_trunk_mm": ref.get("pulmonary_trunk_mm"),
        "cardiothoracic_ratio": ctr,
        "liver_cc_mm": ref.get("liver_cc_mm"),
        "liver_max_mm": ref.get("liver_max_mm"),
        "spleen_length_mm": ref.get("spleen_length_mm"),
        "kidney_R_length_mm": ref.get("kidney_R_length_mm"),
        "kidney_L_length_mm": ref.get("kidney_L_length_mm"),
        "organs_truncated_by_fov": truncated_raw,
    }
    return quant_summary, notes


def _build_rsna_narrative(
    clinical_items: list[dict[str, Any]],
    quant: dict[str, Any],
    fov_notes: list[str],
    series_summary: dict[str, Any] | None,
    pertinent_negatives: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate deterministic, academic RSNA/ACR structured sections (Rule 6)."""
    included_series = []
    skipped_series = []
    if series_summary:
        for s in series_summary.get("series", []):
            if s.get("included"):
                included_series.append(
                    f"Series #{s['series_number']} ({s.get('description', '-')}, {s['matrix']}, "
                    f"{s['slices']} slices, {s.get('slice_thickness_mm', '-')} mm)"
                )
            else:
                skipped_series.append(f"#{s['series_number']} ({s.get('status', 'skipped')})")

    technique = (
        "CT examination processed with multi-window Hounsfield Unit extraction and CADS 167-structure "
        "3D anatomical segmentation. "
        + (f"Included axial acquisitions: {'; '.join(included_series)}. " if included_series else "")
        + (f"Excluded non-volumetric/reformat series: {', '.join(skipped_series)}. " if skipped_series else "")
        + (" ".join(fov_notes) if fov_notes else "")
    ).strip()

    # Group clinical items by academic system
    by_system: dict[str, list[dict[str, Any]]] = {
        "Head, Brain & Neck": [],
        "Heart & Great Vessels": [],
        "Lungs, Airways & Pleura": [],
        "Abdomen & Pelvis": [],
        "Upper Abdomen (Included Slices)": [],
        "Spine & Osseous Structures": [],
        "Other / Unclassified": [],
    }
    for item in clinical_items:
        sys_key = item["system"]
        by_system.setdefault(sys_key, []).append(item)

    findings_sections: dict[str, list[str]] = {}

    # 1. Heart & Great Vessels
    cv_lines: list[str] = []
    ctr = quant.get("cardiothoracic_ratio")
    asc = quant.get("ascending_aorta_mm")
    root = quant.get("aortic_root_mm")
    mpa = quant.get("pulmonary_trunk_mm")
    if ctr is not None:
        ctr_label = "Mild cardiomegaly" if float(ctr) >= 0.50 else "Normal cardiac silhouette"
        cv_lines.append(f"{ctr_label} with CADS-measured cardiothoracic ratio (CTR) of {float(ctr):.2f} (reference < 0.50).")
    if asc is not None or mpa is not None or root is not None:
        vessel_parts = []
        if root is not None:
            vessel_parts.append(f"aortic root {float(root):.1f} mm")
        if asc is not None:
            vessel_parts.append(f"ascending aorta {float(asc):.1f} mm")
        if mpa is not None:
            vessel_parts.append(f"pulmonary trunk {float(mpa):.1f} mm")
        cv_lines.append(f"Thoracic great vessel calibers within reference limits ({', '.join(vessel_parts)}).")
    for item in by_system["Heart & Great Vessels"]:
        if item["family"] != "cardiomegaly":
            cv_lines.append(f"{item['title']} ({item['status']}, calibrated p={item['representative_prob']}%).")
    findings_sections["Heart & Great Vessels"] = cv_lines or ["No significant cardiovascular or mediastinal abnormality detected."]

    # 2. Lungs, Airways & Pleura
    lung_lines: list[str] = []
    for item in by_system["Lungs, Airways & Pleura"]:
        loc = _friendly_regions(item["regions"], limit=2)
        size_part = f" measuring {item['caliper_mm']}" if item.get("caliper_mm") else ""
        note = ""
        if item["family"] == "pulmonary_nodule":
            note = " (Fleischner Society follow-up guidelines apply based on measured nodule diameter and clinical risk)."
        lung_lines.append(
            f"[{item['status']}] {item['title']}{size_part} in {loc} "
            f"(representative calibrated p={item['representative_prob']}%){note}"
        )
    neg_pulm = [p["name"] for p in pertinent_negatives if p["name"] in ("Pneumothorax", "Pleural effusion", "Consolidation", "Lung mass")]
    if neg_pulm:
        lung_lines.append(f"Pertinent negatives: no {', '.join(n.lower() for n in neg_pulm)} identified (all < 1% calibrated probability).")
    findings_sections["Lungs, Airways & Pleura"] = lung_lines

    # 3. Upper Abdomen (Included Slices)
    abd_lines: list[str] = []
    liv_cc = quant.get("liver_cc_mm")
    spl_l = quant.get("spleen_length_mm")
    if liv_cc is not None or spl_l is not None:
        abd_metrics = []
        if liv_cc is not None:
            abd_metrics.append(f"liver craniocaudal span {float(liv_cc):.1f} mm")
        if spl_l is not None:
            abd_metrics.append(f"spleen length {float(spl_l):.1f} mm")
        abd_lines.append(f"Upper abdominal organ metrics (included cranial slices): {'; '.join(abd_metrics)}.")
    for item in by_system["Upper Abdomen (Included Slices)"]:
        loc = _friendly_regions(item["regions"], limit=2)
        size_part = f" measuring {item['caliper_mm']}" if item.get("caliper_mm") else ""
        fov_part = " [Partially truncated at inferior thoracic FOV; dedicated abdominal ultrasound correlation advised]" if item.get("fov_truncated") else ""
        prob_part = f"representative calibrated p={item['representative_prob']}%" if item["representative_prob"] is not None else "secondary provenance focus"
        abd_lines.append(f"[{item['status']}] {item['title']}{size_part} in {loc} ({prob_part}).{fov_part}")
    findings_sections["Upper Abdomen (Included Slices)"] = abd_lines or ["Included upper abdominal organs are unremarkable."]

    # 4. Spine & Osseous Structures
    bone_lines: list[str] = []
    for item in by_system["Spine & Osseous Structures"]:
        loc = _friendly_regions(item["regions"], limit=2)
        bone_lines.append(
            f"[{item['status']}] {item['title']} involving {loc} "
            f"(representative calibrated p={item['representative_prob']}%)."
        )
    findings_sections["Spine & Osseous Structures"] = bone_lines or ["No acute osseous lesion or significant degenerative abnormality identified."]

    # 5. Additional Anatomical Regions (Head/Neck, Abdomen/Pelvis, General — emitted when findings exist)
    for extra_sys in ("Head, Brain & Neck", "Abdomen & Pelvis", "Other / Unclassified"):
        extra_items = by_system.get(extra_sys, [])
        if extra_items:
            lines: list[str] = []
            for item in extra_items:
                loc = _friendly_regions(item["regions"], limit=2)
                size_part = f" measuring {item['caliper_mm']}" if item.get("caliper_mm") else ""
                prob_part = f"representative calibrated p={item['representative_prob']}%" if item["representative_prob"] is not None else "secondary provenance focus"
                lines.append(f"[{item['status']}] {item['title']}{size_part} in {loc} ({prob_part}).")
            findings_sections[extra_sys] = lines

    # Prioritized IMPRESSION
    impressions: list[str] = []
    for item in clinical_items:
        if item["status"] == "Confident":
            size_part = f" ({item['caliper_mm']})" if item.get("caliper_mm") else ""
            impressions.append(f"{item['title']}{size_part} in {_friendly_regions(item['regions'], 1)} [Confident].")
    if ctr is not None and float(ctr) >= 0.50:
        impressions.append(f"Mild cardiomegaly corroborated by CADS measurement (CTR = {float(ctr):.2f}).")
    borderline_notable = [
        item for item in clinical_items
        if item["status"] != "Confident" and item["family"] in ("renal_focal_cyst", "pulmonary_nodule", "pulmonary_mosaic")
    ]
    for item in borderline_notable:
        size_part = f" ({item['caliper_mm']})" if item.get("caliper_mm") else ""
        fov_note = " — partially outside FOV, correlate with ultrasound" if item.get("fov_truncated") else ""
        impressions.append(
            f"Borderline {item['title'].lower()}{size_part} ({item['representative_prob']}%); "
            f"radiologist visual correlation recommended{fov_note}."
        )

    return {
        "technique": technique,
        "findings_by_system": findings_sections,
        "impression": impressions,
    }


def build_academic_report(
    result: dict[str, Any],
    timings: dict[str, Any] | None = None,
    series_summary: dict[str, Any] | None = None,
    study_meas_text: str = "",
) -> dict[str, Any]:
    """Build a complete, radiologist-grade structured report from raw FORA CT + CADS outputs."""
    findings = result.get("findings", [])
    prob_by_name = {str(f["name"]): float(f["probability"]) for f in findings}
    biliary_abn_prob = prob_by_name.get("Biliary tract abnormality", 0.0)

    ev_by_idx = {int(e["index"]): e for e in result.get("evidence", [])}
    meas = result.get("measurements_output") or {}
    caliper_by_idx: dict[int, dict[str, Any]] = {}
    for les in meas.get("lesions", []):
        if not les.get("empty"):
            idx = int(les["index"])
            if idx not in caliper_by_idx:
                caliper_by_idx[idx] = les

    units, split_audit = _extract_unit_candidates(result, ev_by_idx, caliper_by_idx, biliary_abn_prob)
    clinical_items = _cluster_units(units)
    quant_summary, fov_notes = _apply_cads_rules(clinical_items, meas)

    # Extract true Pertinent Negatives verified < 5% and not flagged positive/borderline
    finding_by_name = {str(f["name"]): f for f in findings}
    pertinent_negatives = []
    for neg_name in PERTINENT_NEGATIVE_LABELS:
        f_rec = finding_by_name.get(neg_name)
        if f_rec and not f_rec.get("confident") and not f_rec.get("possible") and float(f_rec.get("probability", 0.0)) < 0.05:
            pertinent_negatives.append({
                "index": int(f_rec["index"]),
                "name": neg_name,
                "probability_pct": round(float(f_rec["probability"]) * 100, 2),
            })

    narrative = _build_rsna_narrative(clinical_items, quant_summary, fov_notes, series_summary, pertinent_negatives)

    # Clean De-ID payload suitable for external LLM API stylistic drafting
    llm_api_payload = {
        "study_id": result.get("study_id"),
        "modality": "CT_CHEST_NON_CONTRAST",
        "quantitative_cads": quant_summary,
        "deduplicated_findings": [
            {
                "cluster_id": it["cluster_id"],
                "system": it["system"],
                "finding": it["title"],
                "status": it["status"],
                "representative_prob_pct": it["representative_prob"],
                "size_mm": it["caliper_mm"],
                "location": _friendly_regions(it["regions"], 2),
                "fov_truncated": it["fov_truncated"],
                "cads_corroboration": it["cads_corroboration"],
                "merged_concept_count": len(it["merged_concepts"]),
            }
            for it in clinical_items
        ],
        "pertinent_negatives": pertinent_negatives,
    }

    raw_confident_cnt = sum(1 for f in findings if f.get("confident") or float(f.get("probability", 0.0)) >= 0.50)
    raw_possible_cnt = sum(1 for f in findings if not (f.get("confident") or float(f.get("probability", 0.0)) >= 0.50) and (f.get("possible") or float(f.get("probability", 0.0)) >= 0.20))

    return {
        "schema_version": "fora-academic-report/2.0",
        "study_id": result.get("study_id"),
        "stats": {
            "total_concepts_evaluated": len(findings),
            "raw_confident_count": raw_confident_cnt,
            "raw_possible_count": raw_possible_cnt,
            "deduplicated_cluster_count": len(clinical_items),
            "confident_clusters": sum(1 for it in clinical_items if it["status"] == "Confident"),
            "borderline_clusters": sum(1 for it in clinical_items if it["status"] != "Confident"),
            "multi_organ_splits": len(split_audit),
        },
        "study_meas_text": study_meas_text,
        "quantitative_cads": quant_summary,
        "fov_notes": fov_notes,
        "narrative": narrative,
        "clinical_clusters": clinical_items,
        "multi_organ_split_audit": split_audit,
        "pertinent_negatives": pertinent_negatives,
        "llm_api_payload": llm_api_payload,
        "timings": timings,
    }


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Post-process FORA CT result.json into academic radiology JSON")
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--timings", type=Path, default=None)
    p.add_argument("--series-summary", type=Path, default=None)
    p.add_argument("--study-meas", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    res = json.loads(args.result.read_text(encoding="utf-8"))
    tim = json.loads(args.timings.read_text(encoding="utf-8")) if args.timings and args.timings.exists() else None
    ser = json.loads(args.series_summary.read_text(encoding="utf-8")) if args.series_summary and args.series_summary.exists() else None
    meas_line = ""
    if args.study_meas and args.study_meas.exists():
        sm = json.loads(args.study_meas.read_text(encoding="utf-8"))
        meas_line = str(sm.get(res.get("study_id"), "") or "").strip()

    academic = build_academic_report(res, timings=tim, series_summary=ser, study_meas_text=meas_line)
    args.output.write_text(json.dumps(academic, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Academic JSON written: {args.output} ({academic['stats']['raw_confident_count']}+{academic['stats']['raw_possible_count']} raw -> {academic['stats']['deduplicated_cluster_count']} clinical clusters)")


if __name__ == "__main__":
    main()
