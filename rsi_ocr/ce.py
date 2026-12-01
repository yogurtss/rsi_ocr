"""Agreement-based mining and evidence-backed OCR reference labels."""

import json
from itertools import combinations
from math import isfinite
import re
from statistics import mean

from .formats import markdown_label, normalize, similarity, table_cells, table_metrics
from .store import read_rows, write_rows
from .table_images import rendered_table


CE_DEFAULTS = {
    "text_target": 0.02, "table_target": 0.03,
    "text_consensus": 0.02, "table_consensus": 0.05,
    "judge_min": 0.90, "judge_margin": 0.05, "target_low_judge": 0.45,
}
CE_VERSION = 1
OPERATIONAL = {"service_error", "incomplete"}
MALFORMED = {"empty", "format_invalid"}
CRITICAL = re.compile(
    r"(?:[$¥￥€£]\s*)?[+＋\-−－]?(?:\d+(?:[.,:/-]\d+)*|[.,]\d+)(?:[eE][+\-−]?\d+)?"
    r"(?:\s*(?:毫升|毫克|公斤|千克|毫米|厘米|千米|[%％‰°℃℉元万亿升米克吨]|"
    r"(?:km|cm|mm|kg|mg|μg|mL|ml|kWh|kW|W|g|m|L|s|h|USD|CNY|EUR)\b))?"
)


def filter_mode(policy):
    mode = policy.get("filter_mode", "legacy")
    if mode not in {"legacy", "ce"}:
        raise ValueError("mining.filter_mode must be legacy or ce")
    return mode


def ce_settings(policy):
    values = {**CE_DEFAULTS, **policy.get("ce", {})}
    if values.keys() != CE_DEFAULTS.keys() or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not isfinite(value) or not 0 <= value <= 1 for value in values.values()
    ):
        raise ValueError("mining.ce expects known thresholds between 0 and 1")
    return values


def critical_fields(text):
    return tuple(re.sub(r"\s+", "", match.group()).translate(str.maketrans("−－＋￥％", "--+¥%"))
                 for match in CRITICAL.finditer(text))


def pair_distance(task, left, right):
    if left == right:
        return {"distance": 0.0, "content": 0.0, "critical_conflict": False, "structure_conflict": False}
    if task == "text":
        distance = 1 - similarity(left, right)
        return {"distance": distance, "content": distance,
                "critical_conflict": critical_fields(left) != critical_fields(right), "structure_conflict": False}
    structure, content, numbers = table_metrics(left, right)
    left_fields = {cell.position: fields for cell in left if (fields := critical_fields(cell.text))}
    right_fields = {cell.position: fields for cell in right if (fields := critical_fields(cell.text))}
    return {"distance": 1 - (structure + content) / 2, "content": 1 - content,
            "critical_conflict": numbers < 1 or left_fields != right_fields, "structure_conflict": structure < 1}


def judge_score(model):
    judge = model.get("judge", {})
    value = judge.get("prob_yes")
    if judge.get("status") == "scored" and isinstance(value, (int, float)) and 0 <= value <= 1:
        return value


def measure_ce(row, policy):
    target = row["target_alias"]
    first = tuple(dict.fromkeys([target, *policy["teachers"]]))
    aliases = tuple(dict.fromkeys([*first, *row["models"]]))
    candidates = {}
    for alias in aliases:
        model = row["models"].get(alias, {})
        if model.get("status") == "ok" and model.get("label"):
            try:
                value = normalize(model["label"]) if row["task"] == "text" else table_cells(model["label"])
            except ValueError:
                # Older evidence can contain a table the current parser cannot compare.
                continue
            if value:
                candidates[alias] = value
    pairs = {(left, right): pair_distance(row["task"], candidates[left], candidates[right])
             for left, right in combinations(candidates, 2)}
    model_ce = {}
    for alias in candidates:
        distances = [pair["distance"] for key, pair in pairs.items() if alias in key]
        model_ce[alias] = mean(distances) if distances else None
    target_pairs = [pair for (left, right), pair in pairs.items() if left == target and right in first]
    return {"pairs": pairs, "model_ce": model_ce,
            "target_ce": mean(pair["distance"] for pair in target_pairs) if target_pairs else None}


def assess_ce(row, policy, settings=None, measured=None):
    settings = settings if settings is not None else ce_settings(policy)
    measured = measured if measured is not None else measure_ce(row, policy)
    task, target, models = row["task"], row["target_alias"], row["models"]
    target_model = models[target]
    target_score = judge_score(target_model)
    operational = target_model["status"] in OPERATIONAL
    malformed = target_model["status"] in MALFORMED
    threshold = settings[f"{task}_target"]
    tolerance = settings[f"{task}_consensus"]
    pairs = measured["pairs"]
    target_ce = measured["target_ce"]
    direct = {right: pair for (left, right), pair in pairs.items() if left == target}
    external = {key: pair for key, pair in pairs.items() if target not in key}
    teachers = [alias for alias in measured["model_ce"] if alias != target]
    scores = {alias: judge_score(models[alias]) for alias in teachers}
    best_score = max((score for score in scores.values() if score is not None), default=None)
    margin = settings["judge_margin"]

    def close(pair):
        return (not pair["critical_conflict"] and not pair["structure_conflict"]
                and pair["content"] <= tolerance + 1e-12)

    def material(pair):
        return (pair["critical_conflict"] or pair["structure_conflict"]
                or pair["distance"] > 0 and pair["distance"] >= threshold)

    reasons = []
    if malformed:
        reasons.append(target_model["status"])
    if target_model.get("image_token_errors"):
        reasons.append("table_image_incomplete")
    if target_ce and target_ce >= threshold:
        reasons.append("ce_target_outlier")
    if any(pair["critical_conflict"] for pair in direct.values()):
        reasons.append("ce_target_critical")
    if any(pair["structure_conflict"] for pair in direct.values()):
        reasons.append("ce_target_structure")
    if target_score is not None and target_score <= settings["target_low_judge"]:
        reasons.append("low_target_judge")
    if target_model.get("judge", {}).get("status") == "precheck_reject":
        reasons.append("judge_precheck_reject")
    gain = max(0.0, best_score - target_score) if best_score is not None and target_score is not None else 0.0
    if gain > 0 and gain + 1e-12 >= margin and any(material(pair) for pair in direct.values()):
        reasons.append("ce_judge_gain")
    hard_case = bool(reasons) and not operational
    critical = any(pair["critical_conflict"] or pair["structure_conflict"] for pair in direct.values())
    risk = 1 - target_score if target_score is not None else 0.0
    priority = (1.0 if malformed else
                0.45 * (target_ce or 0.0) + 0.25 * critical + 0.20 * risk + 0.10 * gain)

    def usable(alias):
        return (bool(models[alias].get("family"))
                and not models[alias].get("image_token_errors")
                and models[alias].get("judge", {}).get("status") != "precheck_reject"
                and (scores[alias] is None or scores[alias] > settings["target_low_judge"]))

    supporting = {alias: [] for alias in teachers}
    for (left, right), pair in external.items():
        if (close(pair) and usable(left) and usable(right)
                and models[left]["family"] != models[right]["family"]):
            supporting[left].append(right)
            supporting[right].append(left)

    chosen = None
    blocked = set()
    if hard_case:
        def teacher_rank(alias):
            distance = mean(pair["distance"] for key, pair in external.items() if alias in key)
            return -scores[alias], distance, alias

        ranked = sorted((alias for alias in teachers if supporting[alias] and scores[alias] is not None),
                        key=teacher_rank)
        for alias in ranked:
            score = scores[alias]
            if score < settings["judge_min"]:
                blocked.add("candidate_low_jev")
                break
            # Every distinct, plausible competitor must have a verdict before it can lose.
            competitors = [other for key, pair in external.items() if alias in key and not close(pair)
                           for other in key if other != alias
                           and models[other].get("judge", {}).get("status") != "precheck_reject"]
            if any(scores[other] is None for other in competitors):
                blocked.add("judge_unavailable")
                continue
            if any(score <= scores[other] or score - scores[other] + 1e-12 < margin for other in competitors):
                blocked.add("competing_candidate")
                continue
            if not malformed and not (alias in direct and material(direct[alias])):
                blocked.add("insufficient_target_difference")
                continue
            if not malformed and target_score is None:
                blocked.add("judge_unavailable")
                continue
            if not malformed and (score <= target_score or score - target_score + 1e-12 < margin):
                blocked.add("insufficient_jev_gain")
                continue
            chosen = alias
            break
        if not ranked:
            blocked.add("judge_unavailable" if any(supporting.values()) else "teacher_consensus_missing")

    status = ("accepted" if chosen else "operational_error" if operational else
              "needs_review" if hard_case else "no_gap")
    return {
        "hard_case": hard_case, "priority": priority, "reasons": reasons,
        "target_operational_error": operational,
        "ce": {
            "status": status, "target_ce": target_ce, "model_ce": measured["model_ce"],
            "pairs": [{"left": left, "right": right, **pair} for (left, right), pair in pairs.items()],
            "model_alias": chosen, "supporting_aliases": [chosen, *supporting[chosen]] if chosen else [],
            "supporting_families": sorted({models[alias]["family"] for alias in [chosen, *supporting[chosen]]}) if chosen else [],
            "prob_yes": scores[chosen] if chosen else None, "target_prob_yes": target_score,
            "blocked": sorted(blocked) if not chosen else [],
        },
    }


def hard_gt_record(row, result, settings):
    ce = result["ce"]
    alias = ce["model_alias"]
    if ce["status"] != "accepted":
        return None
    target = row["models"][row["target_alias"]]
    return {
        **{key: row[key] for key in ("case_id", "doc_id", "page_id", "region_id", "task", "image", "image_sha256")},
        "split": row.get("split", "mine"), "source": "ce_jev", "rule_version": CE_VERSION,
        "target_alias": row["target_alias"], "target_status": target["status"],
        "target_label": markdown_label(row["task"], target["label"]) if "label" in target else target.get("raw"),
        "target_revision": target.get("revision"),
        "model_alias": alias, "label": markdown_label(row["task"], row["models"][alias]["label"]),
        "support": [{key: row["models"][name].get(key) for key in ("family", "model", "revision", "judge")} | {"alias": name}
                    for name in ce["supporting_aliases"]],
        "reasons": result["reasons"], "ce": ce, "thresholds": settings,
        **rendered_table(row, row["models"][alias]["label"]),
    }


def evidence_policy(evidence_path, configured):
    summary = evidence_path.with_name("summary.json")
    saved = json.loads(summary.read_bytes()).get("mining", {}) if summary.is_file() else {}
    return {**configured, **saved, "ce": {**saved.get("ce", {}), **configured.get("ce", {})}}


def replay_ce(evidence_path, output, policy):
    policy = evidence_policy(evidence_path, policy)
    settings = ce_settings(policy)
    labels, review = [], []
    scanned = 0
    for row in read_rows(evidence_path):
        scanned += 1
        result = assess_ce(row, policy, settings)
        if result["hard_case"]:
            review.append({"case_id": row["case_id"], "task": row["task"], **result})
        if record := hard_gt_record(row, result, settings):
            labels.append(record)
    review.sort(key=lambda row: (-row["priority"], row["case_id"]))
    write_rows(output / "hard_gt.jsonl", labels)
    write_rows(output / "ce_review.jsonl", review)
    return {"scanned": scanned, "hard_cases": len(review), "hard_gt": len(labels), "ce": settings}
