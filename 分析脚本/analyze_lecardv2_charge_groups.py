"""Audit original case metadata and describe fixed predictions by query charge count."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import statistics

import analyze_lecardv2_rrf as rrf


audit, calibration, summary = rrf.audit, rrf.calibration, rrf.summary
SEEDS = summary.SEEDS
METRICS = audit.METRICS
PIPELINE = summary.PIPELINE
GROUPS = ("none", "one", "multiple")
METHODS = (*summary.METHODS, PIPELINE,
           *(f"equal_{name}" for name in rrf.FAMILIES),
           "rrf_fixed60_pipeline", "rrf_calibrated_k_pipeline")
COMPARISONS = {
    "selected_minus_bm25": (PIPELINE, "bm25"),
    "charge_pair_minus_bm25": ("fusion_bm25_charge_jaccard", "bm25"),
    "lse_pair_minus_bm25": ("fusion_bm25_model", "bm25"),
    "threeway_minus_charge_pair": (
        "fusion_bm25_charge_jaccard_model", "fusion_bm25_charge_jaccard"),
    "lse_minus_bm25": ("model", "bm25"),
    "selected_minus_equal_charge_pair": (PIPELINE, "equal_fusion_bm25_charge_jaccard"),
    "selected_minus_rrf_calibrated": (PIPELINE, "rrf_calibrated_k_pipeline"),
}
FEATURES = (
    "candidate_charge_coverage", "positive_charge_coverage", "positive_overlap_rate",
    "negative_overlap_rate", "grade3_overlap_rate", "positive_minus_negative_overlap",
    "charge_tied_candidate_fraction", "query_text_chars",
)
TOL = 1e-12
DEFAULT_CASES = audit.RESULTS / "lecardv2_rank_splits_metadata_20261118" / "cases.jsonl"
DEFAULT_OUTPUT = audit.RESULTS / "lecardv2_charge_groups_20261118"


def mean(values):
    return statistics.mean(values) if values else None


def charge_group(count):
    audit.require(type(count) is int and count >= 0, "Invalid query charge count")
    return "none" if count == 0 else "one" if count == 1 else "multiple"


def load_metadata(path, required):
    """Stream the large JSONL; retain only short metadata, not case text."""
    seen, metadata = set(), {}
    sources, fields = Counter(), Counter()
    for row in audit.cv.case_rows(path):
        audit.require(isinstance(row, dict), "Case row is not an object")
        cid = row.get("case_id")
        audit.require(isinstance(cid, str) and cid and cid not in seen,
                      f"Invalid or duplicate case ID: {cid!r}")
        seen.add(cid)
        if cid not in required:
            continue
        text, raw_charges = row.get("raw_text"), row.get("charges")
        audit.require(isinstance(text, str) and text.strip(), f"Invalid raw_text: {cid}")
        audit.require(isinstance(raw_charges, list)
                      and all(isinstance(value, str) for value in raw_charges),
                      f"Invalid charges list: {cid}")
        charges = sorted(audit.runner.evaluation.extract_charge_set(row))
        metadata[cid] = {"charges": charges, "charge_count": len(charges),
                         "raw_charge_list_length": len(raw_charges),
                         "query_text_chars": len(text), "source": row.get("source")}
        sources[str(row.get("source"))] += 1
        fields.update(row.keys())
    audit.require(not required - set(metadata),
                  f"Missing referenced cases: {sorted(required - set(metadata))[:10]}")
    return metadata, {
        "total_case_records": len(seen), "required_case_records": len(required),
        "unreferenced_case_records": len(seen - required),
        "duplicate_case_ids": 0, "missing_referenced_case_ids": 0,
        "required_cases_without_charges": sum(not row["charges"] for row in metadata.values()),
        "source_counts_required_cases": dict(sources), "field_presence_required_cases": dict(fields),
        "charge_count_definition": "Distinct normalized labels from original evaluation extractor",
        "raw_text_saved_in_outputs": False,
    }


def verify_charge_scores(score_maps, groups, metadata):
    audit.cv.validate_scores({"charge": score_maps}, groups, ("charge",))
    maximum_error, checked = 0., 0
    for q, items in groups.items():
        qcharges = set(metadata[q]["charges"])
        for cid, _, _ in items:
            ccharges = set(metadata[cid]["charges"])
            union = qcharges | ccharges
            expected = len(qcharges & ccharges) / len(union) if union else 0.
            error = abs(score_maps[q][cid] - expected)
            maximum_error = max(maximum_error, error)
            audit.require(error <= TOL, f"Charge cache differs from metadata: {q}/{cid}")
            checked += 1
    return {"pairs_checked": checked, "maximum_absolute_error": maximum_error}


def query_features(q, items, metadata, charge_scores):
    ids = [cid for cid, _, _ in items]
    positives = [cid for cid, _, rel in items if rel > 0]
    negatives = [cid for cid, _, rel in items if rel == 0]
    grade3 = [cid for cid, _, rel in items if rel == 3]
    charges = set(metadata[q]["charges"])
    overlap = {cid: bool(charges & set(metadata[cid]["charges"])) for cid in ids}
    pos_rate, neg_rate = mean([overlap[cid] for cid in positives]), mean([
        overlap[cid] for cid in negatives])
    counts = Counter(charge_scores[q].values())
    return {
        "query_id": q, **metadata[q], "group": charge_group(len(charges)),
        "candidate_count": len(ids), "positive_count": len(positives),
        "negative_count": len(negatives), "grade3_count": len(grade3),
        "candidate_charge_coverage": mean([bool(metadata[cid]["charges"]) for cid in ids]),
        "positive_charge_coverage": mean([bool(metadata[cid]["charges"]) for cid in positives]),
        "positive_overlap_rate": pos_rate, "negative_overlap_rate": neg_rate,
        "grade3_overlap_rate": mean([overlap[cid] for cid in grade3]),
        "positive_minus_negative_overlap": pos_rate - neg_rate if neg_rate is not None else None,
        "charge_tied_candidate_fraction": sum(n for n in counts.values() if n > 1) / len(ids),
        "charge_constant": len(counts) == 1, "charge_distinct_score_count": len(counts),
    }


def verify_rrf_report():
    output = rrf.DEFAULT_OUTPUT
    report, marker = (audit.read(output / name) for name in ("analysis.json", "complete.json"))
    audit.require(report["complete"] is True and marker["complete"] is True, "RRF is incomplete")
    for name, digest in marker["artifact_sha256"].items():
        audit.require(calibration.sha256(output / name) == digest, f"RRF artifact changed: {name}")
    for name, digest in report["input_sha256"].items():
        audit.require(calibration.sha256(Path(report["input_paths"][name])) == digest,
                      f"RRF input/code changed: {name}")
    rrf.verify_barrier(output, report["barrier_sha256"])
    return report


def frozen_metrics(seed, role, cache, groups, original, original_cal, rrf_report):
    rrf.check_score_identity(seed, cache, original)
    calibration.validate_scores(cache["scores"], groups)
    evaluated, equal = audit.runner.evaluate_methods(original_cal["methods"], cache["scores"], groups)
    expected = original_cal["methods"] if role == "calibration" else original[seed]["methods"]
    prefix = "val" if role == "calibration" else "test"
    metrics = {}
    for name, row in evaluated.items():
        for suffix in ("metrics", "per_query_metrics"):
            audit.compare_tree(row[f"test_{suffix}"], expected[name][f"{prefix}_{suffix}"],
                               f"Seed {seed}/{role}/{name}/{suffix}")
        metrics[name] = row["test_per_query_metrics"]
    metrics[PIPELINE] = metrics[original_cal["selection"]["method"]]
    for name, row in equal.items():
        metrics[f"equal_{name}"] = row["test_per_query_metrics"]
        if role == "test":
            audit.compare_tree(row, original[seed]["equal_weight_families"][name],
                               f"Seed {seed} equal score/{name}")
    for arm in rrf.ARMS[2:]:
        arm_record = rrf_report["per_seed"][str(seed)][arm]
        selected = arm_record["selection"]["method"]
        row = arm_record["methods"][selected]
        metrics[f"{arm}_pipeline"] = row[f"{prefix}_per_query_metrics"]
    audit.require(set(metrics) == set(METHODS), "Method coverage differs")
    for name, table in metrics.items():
        audit.require(set(table) == set(groups), f"Query coverage differs: {seed}/{role}/{name}")
        for q, items in groups.items():
            audit.require(table[q]["candidate_count"] == len(items), "Candidate count differs")
            audit.require(all(type(table[q][m]) in (int, float) and math.isfinite(table[q][m])
                              and 0 <= table[q][m] <= 1 for m in METRICS), "Invalid query metric")
    return metrics


def win_tie_loss(values):
    return {"wins": sum(v > TOL for v in values), "ties": sum(abs(v) <= TOL for v in values),
            "losses": sum(v < -TOL for v in values)}


def describe_groups(per_seed, features, queries):
    audit.require(set(per_seed) == {str(seed) for seed in SEEDS}, "Expected all three seeds")
    audit.require(len(queries) == len(set(queries)) and set(features) == set(queries),
                  "Invalid feature/query coverage")
    for seed in SEEDS:
        audit.require(set(per_seed[str(seed)]) == set(METHODS), "Missing method")
        for table in per_seed[str(seed)].values():
            audit.require(set(table) == set(queries), "Metric/query coverage differs")
    members = {"overall": list(queries), **{
        group: [q for q in queries if features[q]["group"] == group] for group in GROUPS}}
    audit.require(sum(len(members[g]) for g in GROUPS) == len(queries)
                  and set.union(*(set(members[g]) for g in GROUPS)) == set(queries),
                  "Groups are not an exhaustive disjoint partition")
    result = {}
    for group, ids in members.items():
        methods, gains = {}, {}
        for name in METHODS:
            methods[name] = {
                metric: summary.summarize_values([
                    mean([per_seed[str(seed)][name][q][metric] for q in ids]) for seed in SEEDS])
                if ids else None
                for metric in METRICS
            }
        for name, (left, right) in COMPARISONS.items():
            gains[name] = {}
            for metric in METRICS:
                deltas = {
                    str(seed): [per_seed[str(seed)][left][q][metric]
                                - per_seed[str(seed)][right][q][metric] for q in ids]
                    for seed in SEEDS
                }
                query_mean_deltas = [mean([deltas[str(seed)][i] for seed in SEEDS])
                                     for i in range(len(ids))]
                gains[name][metric] = {
                    "seed_mean_delta": summary.summarize_values([
                        mean(deltas[str(seed)]) for seed in SEEDS]) if ids else None,
                    "query_mean_delta_win_tie_loss": win_tie_loss(query_mean_deltas),
                    "per_seed_win_tie_loss": {seed: win_tie_loss(values)
                                             for seed, values in deltas.items()},
                }
        result[group] = {
            "query_count": len(ids), "query_ids": ids, "methods": methods, "gains": gains,
            "features": {
                name: {"query_mean": mean([features[q][name] for q in ids
                                          if features[q][name] is not None]),
                       "valid_query_count": sum(features[q][name] is not None for q in ids)}
                for name in FEATURES},
            "constant_charge_query_count": sum(features[q]["charge_constant"] for q in ids),
        }
    # Each seed's weighted subgroup means must reconstruct its original overall mean.
    for name in METHODS:
        for metric in METRICS:
            for seed in SEEDS:
                reconstructed = math.fsum(
                    result[g]["query_count"] * result[g]["methods"][name][metric]["seed_values"][str(seed)]
                    for g in GROUPS if result[g]["query_count"]) / len(queries)
                audit.close(reconstructed,
                            result["overall"]["methods"][name][metric]["seed_values"][str(seed)],
                            f"Subgroup reconstruction/{seed}/{name}/{metric}")
    return result


def shortlist(per_seed, features, queries):
    result = {}
    for metric in ("map", "ndcg@10"):
        deltas = {q: mean([per_seed[str(seed)][PIPELINE][q][metric]
                          - per_seed[str(seed)]["bm25"][q][metric] for seed in SEEDS])
                  for q in queries}
        for direction in ("losses", "gains"):
            ids = [q for q in queries if deltas[q] < -TOL] if direction == "losses" else [
                q for q in queries if deltas[q] > TOL]
            ids.sort(key=lambda q: (deltas[q] if direction == "losses" else -deltas[q],
                                    audit.runner.evaluation.candidate_id_sort_key(q)))
            result[f"{metric}_{direction}"] = [
                {"query_id": q, "mean_delta": deltas[q], "features": features[q],
                 "per_seed_metrics": {
                     str(seed): {name: {m: per_seed[str(seed)][name][q][m] for m in METRICS}
                                 for name in ("bm25", "model", PIPELINE)}
                     for seed in SEEDS}}
                for q in ids[:5]
            ]
    return result


def add_top10(examples, groups, cache, original_cal, metadata):
    norms = calibration.normalized_scores(cache["scores"], groups)
    selected = original_cal["selection"]["method"]
    final = (cache["scores"][audit.runner.SINGLES[selected]] if selected in audit.runner.SINGLES
             else calibration.fuse(norms, groups, original_cal["methods"][selected]["cache_weights"]))
    for rows in examples.values():
        for row in rows:
            q, items = row["query_id"], groups[row["query_id"]]
            rankings = {
                name: audit.independent_rank(scores[q], items)[:10]
                for name, scores in (("bm25", cache["scores"]["bm25"]), ("selected", final))}
            row["top10_reference_seed"] = 42
            row["top10_selected_method"] = selected
            row["top10"] = {
                name: [{"candidate_id": cid, "relevance": rel, "charges": metadata[cid]["charges"],
                        "bm25_score": cache["scores"]["bm25"][q][cid],
                        "charge_score": cache["scores"]["charge"][q][cid]}
                       for cid, _, rel in items]
                for name, items in rankings.items()
            }
            before, after = ({cid for cid, _, _ in rankings[name]} for name in ("bm25", "selected"))
            row["entering_top10"] = [cid for cid, _, _ in rankings["selected"] if cid not in before]
            row["leaving_top10"] = [cid for cid, _, _ in rankings["bm25"] if cid not in after]


def write_tables(output, report):
    with (output / "group_summary.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("role", "group", "query_count", "method", "metric", "mean", "sample_sd"))
        for role, groups in report["role_groups"].items():
            for group, row in groups.items():
                for name, metrics in row["methods"].items():
                    for metric, value in metrics.items():
                        writer.writerow((role, group, row["query_count"], name, metric,
                                         value["mean"] if value else "", value["sample_sd"] if value else ""))
    with (output / "gain_summary.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("role", "group", "query_count", "comparison", "metric", "mean_delta",
                         "sample_sd", "wins", "ties", "losses"))
        for role, groups in report["role_groups"].items():
            for group, row in groups.items():
                for name, metrics in row["gains"].items():
                    for metric, value in metrics.items():
                        delta = value["seed_mean_delta"]
                        counts = value["query_mean_delta_win_tie_loss"]
                        writer.writerow((role, group, row["query_count"], name, metric,
                                         delta["mean"] if delta else "", delta["sample_sd"] if delta else "",
                                         counts["wins"], counts["ties"], counts["losses"]))
    with (output / "figure3_query_source.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("query_id", "charge_count", "group", "metric", *FEATURES, *METHODS,
                         *COMPARISONS))
        role = "test"
        for q in report["role_query_ids"][role]:
            features = report["query_features"][role][q]
            for metric in METRICS:
                values = {name: mean([report["per_seed_metrics"][str(seed)][role][name][q][metric]
                                     for seed in SEEDS]) for name in METHODS}
                writer.writerow((q, features["charge_count"], features["group"], metric,
                                 *(features[k] for k in FEATURES), *(values[name] for name in METHODS),
                                 *(values[left] - values[right] for left, right in COMPARISONS.values())))


def run_analysis(cases, output):
    cases, output = Path(cases).resolve(), Path(output).resolve()
    audit.require(not output.exists(), "Refusing to overwrite an existing subgroup analysis")
    protected = (audit.RELEASE, *summary.SOURCES.values(), cases.parent, rrf.DEFAULT_OUTPUT)
    audit.require(all(p.resolve() not in output.parents for p in protected), "Protected output location")
    paths = rrf.input_paths()
    paths["new/cases.jsonl"] = cases
    paths["new/analyze_lecardv2_charge_groups.py"] = Path(__file__)
    for name in ("analysis.json", "complete.json", "analysis_plan.json",
                 "frozen_choices.json", "selection_complete.json"):
        paths[f"rrf/{name}"] = rrf.DEFAULT_OUTPUT / name
    hashes = rrf.fingerprint(paths)
    reference, original = rrf.prepare_inputs(paths, hashes)
    for seed in SEEDS:
        manifest = audit.read(summary.SOURCES[seed] / "manifest.json")
        audit.require(manifest["sources"]["cases.jsonl"]["sha256"] == hashes["new/cases.jsonl"],
                      f"Cases hash differs from original seed {seed} manifest")
    rrf_report = verify_rrf_report()
    output.mkdir(parents=True, exist_ok=False)
    plan = {
        "experiment": "posthoc_query_charge_count_diagnostic_v1", "protocol": audit.runner.PROTOCOL,
        "group_boundaries": {"none": "0 distinct labels", "one": "1", "multiple": ">=2"},
        "training_seeds": list(SEEDS), "methods": list(METHODS),
        "comparisons": {name: list(pair) for name, pair in COMPARISONS.items()},
        "role_query_ids": reference["fold"]["roles"], "zero_size_groups_retained": True,
        "example_rule": "First 5 negative and 5 positive selected-minus-BM25 deltas per MAP/N10; "
                        "mean across all seeds; fixed seed42 for candidate illustrations",
        "input_sha256": hashes, "input_paths": {name: str(p.resolve()) for name, p in paths.items()},
        "old_test_results_already_known": True, "new_selection_or_training": False,
        "statistical_tests_planned": False, "query_delta_tolerance": TOL,
        "limitations": [
            "Post-hoc descriptive grouping, not causal identification or a deployment policy.",
            "Charge availability/overlap/count is not annotation correctness.",
            "Same 160 test queries across three seeds, not 480 independent queries.",
            "Empty groups and small groups are reported, not silently dropped or pooled.",
            "Only one fixed split and candidate-pool ranking; no cross-split inference.",
            "No source-document or label-extraction rerun; checkpoint and encoder bytes not local.",
            "Sample SD is across three fixed group means, not a query CI or group significance test.",
        ],
    }
    audit.cv.save_json(output / "analysis_plan.json", plan)
    plan_hash = calibration.sha256(output / "analysis_plan.json")
    all_groups = {}
    for split in ("train", "val", "test"):
        subset = calibration.load_pairs(paths[f"original/{split}_pairs.jsonl"])
        audit.require(not set(subset) & set(all_groups), "Original query splits overlap")
        all_groups.update(subset)
    required = set(all_groups) | {cid for items in all_groups.values() for cid, _, _ in items}
    print("Reading original cases as a stream; no text or model inference will be saved.", flush=True)
    metadata, metadata_audit = load_metadata(cases, required)
    roles = reference["fold"]["roles"]
    audit.require(set(all_groups) == set.union(*(set(ids) for ids in roles.values())),
                  "Pair files differ from fixed role coverage")
    old_cache = audit.read(paths["original/score_cache"])
    charge_checks = {
        split: verify_charge_scores(
            old_cache["splits"][split]["charge"],
            {q: all_groups[q] for q in old_cache["splits"][split]["charge"]}, metadata)
        for split in ("train", "val", "test")
    }
    audit.require(sum(c["pairs_checked"] for c in charge_checks.values()) == 79840,
                  "Original Charge pair coverage is incomplete")
    metadata_audit["query_charge_count_by_role"] = {
        role: dict(Counter(metadata[q]["charge_count"] for q in ids)) for role, ids in roles.items()}
    metadata_audit["case_hash_matches_all_three_original_manifests"] = True
    print(f"Metadata checked: {metadata_audit['total_case_records']} records; "
          "all 79840 original Charge scores reproduced.", flush=True)
    features, per_seed, role_groups = {}, {str(seed): {} for seed in SEEDS}, {}
    anchor_cache, anchor_cal = None, None
    for role in ("calibration", "test"):
        groups = {q: all_groups[q] for q in roles[role]}
        anchor = audit.read(paths[f"seed42/fold_1/{role}_scores.json"])
        features[role] = {q: query_features(q, items, metadata, anchor["scores"]["charge"])
                          for q, items in groups.items()}
        for seed in SEEDS:
            cache = audit.read(paths[f"seed{seed}/fold_1/{role}_scores.json"])
            original_cal = audit.read(paths[f"seed{seed}/fold_1/calibration.json"])
            verify_charge_scores(cache["scores"]["charge"], groups, metadata)
            per_seed[str(seed)][role] = frozen_metrics(
                seed, role, cache, groups, original, original_cal, rrf_report)
            if seed == 42 and role == "test":
                anchor_cache, anchor_cal = cache, original_cal
        role_groups[role] = describe_groups(
            {str(seed): per_seed[str(seed)][role] for seed in SEEDS}, features[role], roles[role])
    examples = shortlist({str(seed): per_seed[str(seed)]["test"] for seed in SEEDS},
                         features["test"], roles["test"])
    add_top10(examples, {q: all_groups[q] for q in roles["test"]}, anchor_cache, anchor_cal, metadata)
    audit.require(plan_hash == calibration.sha256(output / "analysis_plan.json"), "Analysis plan changed")
    audit.require(rrf.fingerprint(paths) == hashes, "Inputs or code changed during subgroup analysis")
    report = {
        "complete": True, "training_seeds": list(SEEDS), "batch_size": 96,
        "role_query_ids": {role: roles[role] for role in ("calibration", "test")},
        "metadata_audit": metadata_audit, "original_charge_cache_checks": charge_checks,
        "query_features": features, "per_seed_metrics": per_seed, "role_groups": role_groups,
        "failure_and_gain_examples": examples, "input_sha256": hashes,
        "input_paths": plan["input_paths"], "analysis_plan_sha256": plan_hash,
        "subgroup_weighted_means_reconstruct_overall": True,
        "frozen_calibration_and_test_metrics_reproduced": True,
        "posthoc_descriptive": True, "statistical_tests_performed": False,
        "training_performed": False, "test_selection_performed": False,
        "server_access_performed": False, "unique_test_query_count": len(roles["test"]),
        "limitations": plan["limitations"],
    }
    audit.cv.save_json(output / "analysis.json", report)
    audit.cv.save_json(output / "failure_cases.json", examples)
    write_tables(output, report)
    audit.cv.save_json(output / "complete.json", {
        "complete": True, "sources_unchanged": True,
        "artifact_sha256": {name: calibration.sha256(output / name) for name in (
            "analysis_plan.json", "analysis.json", "failure_cases.json", "group_summary.csv",
            "gain_summary.csv", "figure3_query_source.csv")},
    })
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT,
                        help="New output directory only; no resume/overwrite")
    args = parser.parse_args(argv)
    report = run_analysis(args.cases, args.output_dir)
    for role, groups in report["role_groups"].items():
        print(role)
        for group, row in groups.items():
            metrics = row["methods"][PIPELINE]
            gains = row["gains"]["selected_minus_bm25"]["ndcg@10"]
            print(f"  {group}: n={row['query_count']}; selected N10="
                  f"{metrics['ndcg@10']['mean'] if metrics['ndcg@10'] else None}; "
                  f"gain={gains['seed_mean_delta']}; W/T/L={gains['query_mean_delta_win_tie_loss']}")
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()
