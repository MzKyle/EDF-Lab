"""Paired, source-anchored gates for selecting an RC research candidate."""
from __future__ import annotations

from collections import defaultdict
from statistics import median

import numpy as np


def describe(pairs: list[tuple[str, str, float]], *, tolerance=0.001) -> dict:
    """Summarize effects by conservative scan-area group and retain the raw worst ROI."""
    if not pairs:
        return {"n": 0, "groups": 0, "median": None, "p10": None, "p90": None}
    grouped = defaultdict(list)
    for _, group, value in pairs:
        grouped[group].append(value)
    values = np.asarray([median(deltas) for deltas in grouped.values()])
    worst = min(pairs, key=lambda row: row[2])
    return {"n": len(pairs), "groups": len(values), "median": float(np.median(values)),
            "p10": float(np.percentile(values, 10)), "p90": float(np.percentile(values, 90)),
            "improved_ratio": float(np.mean(values > tolerance)), "tied_ratio": float(np.mean(np.abs(values) <= tolerance)),
            "degraded_ratio": float(np.mean(values < -tolerance)), "worst": {"roi": worst[0], "delta": worst[2]},
            "positive": int(np.count_nonzero(values > tolerance))}


def case_pairs(runs: dict, key: str, ref: str):
    for view, (_, record) in runs.items():
        for name, item in record["cases"].items():
            left = item["methods"].get(key, {}).get("metrics", {})
            right = item["methods"].get(ref, {}).get("metrics", {})
            if left and right:
                yield f"{view}/{name}", record["xy_group"], item, left, right


def paired(runs: dict, name: str, ref: str, gate: dict) -> dict:
    rows = defaultdict(list)
    severe, new_edges = [], []
    measures = {"high_error": -1, "mid_error": -1, "high_corr": 1, "mid_corr": 1, "high_aligned_corr": 1,
                "mid_aligned_corr": 1}
    for identifier, group, item, left, right in case_pairs(runs, name, ref):
        kind = item["region"]
        area = f"{group}/{kind}"
        for metric, sign in (("quiet_rms", -1), ("near_white", -1), ("source_excursion_p95", -1),
                             ("local_dark_threshold_iou", 1)):
            a, b = left.get(metric), right.get(metric)
            if a is None or b is None or (metric == "quiet_rms" and kind != "quiet"):
                continue
            difference = sign * (a - b)
            rows[metric].append((identifier, area, difference))
            if metric == "local_dark_threshold_iou" and kind != "quiet" and difference < -gate["severe_shape_iou_loss"]:
                severe.append({"roi": identifier, "metric": metric, "delta": difference})
        if name != ref and item.get("tags") and "double_contour" in item["tags"]:
            lval = left.get("rim", {}).get("distinct_valleys", [])
            rval = right.get("rim", {}).get("distinct_valleys", [])
            if len(lval) > max(1, len(rval)):
                new_edges.append(identifier)
        if kind == "quiet":
            continue
        for probe in item["probes"]:
            label = probe["id"]
            a = left.get("features", {}).get(label, {})
            b = right.get("features", {}).get(label, {})
            if not a or not b:
                continue
            row = f"{identifier}/{label}"
            if item.get("tags") and "contrast_reversal" in item["tags"] and probe["target"]:
                reference = a["source_mean_luma"]
                gain = abs(b["mean_luma"] - reference) - abs(a["mean_luma"] - reference)
                rows["reversal_luma_error"].append((row, group, gain))
                continue
            for metric, sign in measures.items():
                if metric not in a or metric not in b:
                    continue
                delta = sign * (a[metric] - b[metric])
                rows[f"{kind}_{metric}"].append((row, area, delta))
                if metric.endswith("_corr") and delta < -gate["severe_correlation_loss"]:
                    severe.append({"roi": row, "metric": metric, "delta": delta})
                if metric.endswith("_error") and delta < -gate["severe_amplitude_loss"]:
                    severe.append({"roi": row, "metric": metric, "delta": delta})
                if metric == "high_corr" and "contrast_reversal" in item["tags"]:
                    rows["reversal_surround_corr"].append((row, area, delta))
    metrics = {key: describe(values) for key, values in rows.items()}
    return {"reference": ref, "metrics": metrics, "severe": severe,
            "severe_roi_count": len({row["roi"] for row in severe}), "new_double_edges": new_edges}


def metric(record: dict, key: str, statistic="median", default=None):
    value = record["metrics"].get(key, {}).get(statistic)
    return default if value is None else value


def violations(record: dict, gate: dict) -> list[str]:
    failures = []
    for condition, label in (
        (record["severe_roi_count"] > 0, "severe ROI degradation"),
        (bool(record["new_double_edges"]), "new double contour"),
        (metric(record, "quiet_rms", default=0) < -gate["background_rms_increase"], "background residual"),
        (metric(record, "near_white", default=0) < -gate["near_white_increase"], "near-white excursion"),
    ):
        if condition:
            failures.append(label)
    return failures


def development(runs: dict, names: list[str], gate: dict) -> dict:
    reports = {}
    for candidate in names:
        parent = paired(runs, candidate, "RC00", gate)
        d05 = paired(runs, candidate, "B06", gate)
        margins = violations(parent, gate) + violations(d05, gate)
        gain = metric(d05, "small_high_error", default=-1)
        n = metric(d05, "small_high_error", "groups", 0)
        if gain < gate["minimum_d05_gain"]:
            margins.append("small-particle high-band gain over D05")
        if n < gate["minimum_small_pairs"]:
            margins.append("insufficient small-particle comparison groups")
        improved = (metric(parent, "small_high_error", default=-1) >= gate["minimum_parent_gain"]
                    and not violations(parent, gate))
        reports[candidate] = {"vs_rc00": parent, "vs_d05": d05, "passes": not margins,
                              "improves_base": bool(improved), "reason": sorted(set(margins))}

    def rank(candidate):
        row = reports[candidate]
        supported_gain = metric(row["vs_d05"], "small_high_error", default=-1) >= gate["minimum_d05_gain"]
        return (row["passes"], supported_gain, row["improves_base"], -row["vs_rc00"]["severe_roi_count"],
                -row["vs_d05"]["severe_roi_count"], metric(row["vs_d05"], "small_high_error", "p10", -1),
                metric(row["vs_d05"], "small_high_error", default=-1), candidate == "RC01")

    best = max(reports, key=rank)
    simple = reports.get("RC01")
    if simple and simple["passes"] == reports[best]["passes"] and simple["improves_base"] == reports[best]["improves_base"]:
        a, b = simple["vs_d05"], reports[best]["vs_d05"]
        if (a["severe_roi_count"] <= b["severe_roi_count"]
                and abs(metric(a, "small_high_error", default=-1) - metric(b, "small_high_error", default=-1)) <= gate["tie"]
                and metric(a, "small_high_error", "p10", -1) >= metric(b, "small_high_error", "p10", -1) - gate["tie"]):
            best = "RC01"
    commercial = paired(runs, "B01", "B00", gate)
    radius = 5 if metric(commercial, "small_high_error", default=0) > gate["tie"] and not violations(commercial, gate) else 8
    best_base = (best if reports[best]["improves_base"] or reports[best]["passes"]
                 or metric(reports[best]["vs_d05"], "small_high_error", default=-1) >= gate["minimum_d05_gain"]
                 else "RC00")
    return {"best_detail": best, "parent_for_reversal": best_base, "variants": reports, "helicon_radius": radius,
            "r5_vs_r8": commercial}


def postprocess(runs: dict, parent: str, gate: dict, variants: dict | None = None) -> dict:
    variants = variants or {"RC05-HM": "RC06-HM", "RC05": "RC06"}
    reversal = {}
    for name in variants:
        evidence = paired(runs, name, parent, gate)
        audits = [part["methods"][name]["optical_audit"] for _, result in runs.values()
                  for part in result["cases"].values() if name in part["methods"] and "optical_audit" in part["methods"][name]]
        zeros = sum(row["changed_outside"] for row in audits)
        failures = violations(evidence, gate)
        if zeros or not audits:
            failures.append("correction support audit")
        if metric(evidence, "reversal_luma_error", default=-1) < gate["reversal_min_gain_luma"]:
            failures.append("reversal source-luma improvement")
        if metric(evidence, "reversal_surround_corr", "p10", -1) < -gate["severe_correlation_loss"]:
            failures.append("protected surrounding structure")
        reversal[name] = {"evidence": evidence, "outside_changes": zeros, "audited_windows": len(audits),
                          "passes": not failures, "reasons": failures}
    passed = [name for name, row in reversal.items() if row["passes"]]
    corrected = max(passed, key=lambda key: metric(reversal[key]["evidence"], "reversal_luma_error", default=-1)) if passed else parent
    trial = {parent: "RC06-base", **variants}[corrected]
    restoration = paired(runs, trial, corrected, gate)
    why = violations(restoration, gate)
    if metric(restoration, "small_high_error", default=-1) < gate["minimum_parent_gain"]:
        why.append("insufficient paired small-particle detail gain")
    if metric(restoration, "source_excursion_p95", "p10", 0) < -gate["wiener_excursion_increase"]:
        why.append("source envelope excursion")
    return {"reversal": reversal, "corrected": corrected, "wiener_candidate": trial,
            "wiener": restoration, "wiener_reasons": why, "quality_recipe": trial if not why else corrected}
