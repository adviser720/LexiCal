"""Isolate weight calibration in three fixed original LexiCal expert families."""

from __future__ import annotations

import argparse
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import eval_sailer_evidence_fusion as evidence


sources, audit, cv = evidence.sources, evidence.audit, evidence.cv
read, require, shared = evidence.read, evidence.require, sources.shared
METRICS, REPETITIONS, SEED = evidence.METRICS, 20000, 42
FAMILIES = {
    "lexical_charge": ("charge_jaccard", ("charge",), "selected_lexical_plus_charge"),
    "lexical_lse": ("model", ("lse",), "selected_lexical_plus_lse"),
    "lexical_charge_lse": ("charge_jaccard_model", ("charge", "lse"), "selected_lexical_three_way"),
}
LABELS = {
    "lexical_charge": "Lexical + Charge",
    "lexical_lse": "Lexical + LSE",
    "lexical_charge_lse": "Lexical + Charge + LSE",
}
ARMS = ("equal_weight", "calibrated")
DEFAULT_OUTPUT = evidence.RESULTS / "lecard_lexical_equal_weight_20261115"


def analysis_plan():
    return {
        "experiment": "Original LexiCal fixed-expert weight calibration comparison",
        "families": {name: {"suffix": suffix, "additional_experts": list(experts), "source_alias": alias}
                     for name, (suffix, experts, alias) in FAMILIES.items()},
        "arms": list(ARMS), "metrics": list(METRICS), "test_count": 12,
        "selection": "All three fixed families and four metrics are recorded before "
                     "computing new equal-weight results. Follow-up motivated by prior "
                     "SAILER comparisons; exploratory, not preregistered or independent.",
        "lexical_policy": "Reuse each fold's original validation-selected lexical backbone "
                          "in both arms; never choose a backbone or family on test results.",
        "calibration_policy": "Reuse the original frozen 0.05-grid weights in each family, "
                              "chosen on 10 calibration queries per fold by NDCG@10.",
        "equal_policy": "Unweighted arithmetic mean of per-query minmax-normalized scores: "
                        "1/2 each for two experts, 1/3 each for three. No grid rounding "
                        "to 0.30/0.35/0.35 and no validation selection.",
        "equal_arithmetic": "math.fsum(normalized expert scores) / number of experts",
        "calibrated_arithmetic": "Unchanged original two/three-expert fusion helper.",
        "normalization": "Identical per-query minmax; range <=1e-12 becomes zero.",
        "zero_weights": "Original calibrated weights may be zero. Both arms are offered "
                        "the same expert set, with no separate evidence-family reselection.",
        "ranking_ties": cv.evaluation.SCORE_TIE_POLICY,
        "metric_protocol": {"map": "relevance > 0", "ndcg_gain": "2**relevance - 1"},
        "test": "Two-sided paired query sign-flip randomization",
        "statistic": "Calibrated minus equal weight, query weight 1/(5 * test fold size)",
        "query_count": 107, "fold_sizes": [22, 22, 21, 21, 21],
        "permutations": REPETITIONS, "bootstrap_repetitions": REPETITIONS,
        "resampling_seed": SEED, "monte_carlo_correction": "(extreme+1)/(permutations+1)",
        "multiplicity": "Holm across all 12 new comparisons together, not across prior "
                        "analyses or adaptive study decisions.",
        "alpha": 0.05,
        "bootstrap": "Paired query resampling within each fixed test fold; unadjusted "
                     "linear-interpolated 2.5/97.5 percentile intervals.",
        "descriptive_uncertainty": "Mean and sample SD of five fold means, not seed SD.",
        "training_performed": False, "recalibration_performed": False,
        "limitations": [
            "This tests weight calibration within fixed expert families, not the "
            "independent contribution of lexical-backbone or evidence-subset selection.",
            "It does not establish superiority over other tuned interpolation or "
            "learning-to-rank baselines, nor algorithmic novelty.",
            "Conditional query-level tests assume exchangeability for fixed predictions "
            "and weights; overlapping training/calibration folds induce fitting dependence "
            "not captured by these tests or intervals.",
            "No retraining, training-seed or recalibration uncertainty is estimated.",
            "Exploratory sequential follow-up; these Holm-adjusted p-values do not "
            "correct all prior or adaptive decisions in the paper.",
            "Failure to reject is not equivalence. No separate interaction test between "
            "lexical and SAILER backbones is performed.",
            "Current audited 107-query LeCaRD candidate-pool ranking only; not LeCaRDv2 "
            "or full-corpus retrieval.",
            "The shared SAILER audit supplies verified query roles/qrels and source "
            "fingerprints only. No SAILER scores enter either comparison arm.",
        ],
    }


def verify_choice(selection, lexical, method, experts):
    require(selection["metric"] == "ndcg@10" and selection["uses_test_results"] is False,
            "Changed original calibration policy")
    chosen_backbone = max(("bm25", "tfidf"),
                          key=lambda name: selection["methods"][name]["val_metrics"]["ndcg@10"])
    require(chosen_backbone == selection["lexical_backbone"] == lexical,
            "Original lexical choice differs")
    record = selection["methods"][method]
    grid = list(cv.calibration.weight_grid(experts, 0.05))
    require([row["weights"] for row in record["validation_grid"]] == grid,
            "Changed original weight grid")
    best = max(record["validation_grid"], key=lambda row: row["val_metrics"]["ndcg@10"])
    require(list(record["weights"]) == list(experts) and record["weights"] == best["weights"],
            "Weights are not the first original validation maximum")
    audit.compare_tree(record["val_metrics"], best["val_metrics"], "original maximum")
    return record["weights"]


def read_inputs(root):
    target, _, queries, fold_ids, hashes, proof = sources.read_inputs(
        root / "summary.json", root / "lecard_sailer_20261114_r2",
        root / "lecard_sailer_audit_20261115/audit.json")
    manifest = read(root / "lecard_sailer_20261114_r2/manifest.json")
    cache = read(root / "lecard_sailer_20261114_r2/score_cache.json")
    bundles = evidence.read_evidence(target, manifest, cache, root / "lecard_cv_calibration", hashes)
    original = {f["provenance"]["fold_index"]: f for f in target["folds"]}
    folds = []
    for bundle in bundles:
        index = bundle["fold_index"]
        result, documents = original[index], {}
        for name in ("calibration.json", "test_scores.json"):
            path = root / f"lecard_cv_calibration/fold_{index}" / name
            require(cv.calibration.sha256(path) == hashes[f"evidence/fold_{index}/{name}"],
                    "Original cache changed after audit")
            documents[name] = read(path)
        selection = documents["calibration.json"]["selection"]
        lexical = result["lexical_backbone"]
        require(lexical in ("bm25", "tfidf"), "Unexpected original lexical backbone")
        choices = {}
        for family, (suffix, extras, alias) in FAMILIES.items():
            experts = (lexical, *extras)
            method = f"fusion_{lexical}_{suffix}"
            require(result["methods"][alias]["selected_method"] == method, "Original method alias differs")
            choices[family] = {"experts": experts, "source_method": method, "source_alias": alias,
                               "weights": verify_choice(selection, lexical, method, experts)}
        scores, groups = documents["test_scores.json"]["scores"], bundle["test"]["groups"]
        evidence.validate_old_cache(documents["test_scores.json"], result, groups)
        folds.append({
            "fold_index": index, "roles": bundle["roles"], "lexical_backbone": lexical,
            "lse_checkpoint_sha256": bundle["lse_checkpoint_sha256"], "groups": groups,
            "scores": scores, "choices": choices,
        })
    return target, queries, fold_ids, hashes, proof, folds


def equal_fuse(norms, groups, experts):
    return {q: {cid: math.fsum(norms[e][q][cid] for e in experts) / len(experts)
                for cid, _, _ in items} for q, items in groups.items()}


def evaluate_family(scores, groups, experts, weights):
    require(tuple(experts) in ((lex, *extras) for lex in ("bm25", "tfidf")
                              for _, extras, _ in FAMILIES.values()),
            "Unexpected original expert family")
    require(list(weights) == list(experts)
            and weights in list(cv.calibration.weight_grid(experts, 0.05)),
            "Invalid frozen original weights")
    cv.validate_scores(scores, groups, experts)
    norms = {e: cv.evaluation.minmax_normalize_scores(scores[e], groups) for e in experts}
    values = {"equal_weight": equal_fuse(norms, groups, experts),
              "calibrated": cv.calibration.fuse(norms, groups, weights)}
    results = {}
    for arm, score_map in values.items():
        metrics, rows = cv.calibration.measure(score_map, groups)
        for q, items in groups.items():
            for metric, value in audit.independent_metrics(score_map[q], items).items():
                audit.close(rows[q][metric], value, f"independent/{arm}/{q}/{metric}")
        results[arm] = {
            "weights": dict(weights) if arm == "calibrated" else {e: 1 / len(experts) for e in experts},
            "test_scores": score_map, "test_metrics": metrics, "test_per_query_metrics": rows,
        }
    return results


def compute_report(target, queries, fold_ids, folds, plan):
    require(plan == analysis_plan(), "Changed fixed 12-comparison plan")
    require(len(queries) == len(set(queries)) == 107 and len(fold_ids) == 107
            and [fold_ids.count(i) for i in range(1, 6)] == plan["fold_sizes"],
            "Incomplete paired query coverage")
    require([f["fold_index"] for f in folds] == list(range(1, 6))
            and [q for f in folds for q in f["groups"]] == queries
            and [f["fold_index"] for f in folds for _ in f["groups"]] == fold_ids,
            "Changed fold pairing")
    pooled = {family: {arm: {} for arm in ARMS} for family in FAMILIES}
    fold_results = []
    for fold in folds:
        roles = fold["roles"]
        require(list(fold["groups"]) == roles["test"]
                and not set(roles["test"]) & set(roles["calibration"] + roles["train"] + roles["early_stop"]),
                "Test queries overlap fitting roles")
        require(list(fold["choices"]) == list(FAMILIES), "Missing expert family")
        methods = {}
        for family, (_, extras, alias) in FAMILIES.items():
            choice = fold["choices"][family]
            require(choice["experts"] == (fold["lexical_backbone"], *extras),
                    "Backbone or family changed between comparison arms")
            evaluated = evaluate_family(fold["scores"], fold["groups"], choice["experts"], choice["weights"])
            for q, row in evaluated["calibrated"]["test_per_query_metrics"].items():
                audit.compare_tree(row, target["out_of_fold_per_query_metrics"][alias][q],
                                   f"unchanged original/{family}/{q}")
            for arm in ARMS:
                require(not set(pooled[family][arm]) & set(fold["groups"]), "Repeated test query")
                pooled[family][arm].update(evaluated[arm]["test_per_query_metrics"])
            methods[family] = {"experts": list(choice["experts"]), "source_method": choice["source_method"],
                               "source_alias": alias, "arms": evaluated}
        fold_results.append({
            "fold_index": fold["fold_index"], "test_query_ids": list(fold["groups"]),
            "calibration_query_ids": roles["calibration"],
            "lexical_backbone": fold["lexical_backbone"],
            "lse_checkpoint_sha256": fold["lse_checkpoint_sha256"], "methods": methods,
        })
    require(all(set(rows) == set(queries) for arms in pooled.values() for rows in arms.values()),
            "Incomplete family/arm coverage")
    summary = {
        family: {arm: {m: {
            "fold_mean": statistics.mean(statistics.mean(rows[q][m] for q in f["groups"]) for f in folds),
            "fold_std": statistics.stdev(statistics.mean(rows[q][m] for q in f["groups"]) for f in folds),
            "pooled_query_mean": statistics.mean(rows[q][m] for q in queries),
        } for m in METRICS} for arm, rows in arms.items()}
        for family, arms in pooled.items()
    }
    tests = []
    for family, (_, _, alias) in FAMILIES.items():
        audit.compare_tree(summary[family]["calibrated"], target["summary"][alias],
                           f"unchanged original summary/{family}")
        for metric in METRICS:
            row = shared.paired_analysis(
                [pooled[family]["equal_weight"][q][metric] for q in queries],
                [pooled[family]["calibrated"][q][metric] for q in queries],
                fold_ids, REPETITIONS, REPETITIONS, SEED)
            audit.close(row["baseline_fold_mean"], summary[family]["equal_weight"][metric]["fold_mean"], metric)
            audit.close(row["target_fold_mean"], summary[family]["calibrated"][metric]["fold_mean"], metric)
            row.update(family=family, metric=metric, baseline="equal_weight", target="calibrated",
                       relative_change_percent=100 * row["delta_fold_mean"] / row["baseline_fold_mean"])
            tests.append(row)
    require(len(tests) == plan["test_count"], "Incorrect multiplicity family")
    for row, adjusted in zip(tests, shared.holm_adjust([r["p_raw"] for r in tests])):
        row.update(p_holm=adjusted, reject_after_holm=adjusted < plan["alpha"])
        row["decision"] = (
            "calibrated_higher" if row["reject_after_holm"] and row["delta_fold_mean"] > 0
            else "calibrated_lower" if row["reject_after_holm"] else "not_rejected")
    return {
        "analysis_plan": plan, "query_ids": queries, "query_fold_ids": fold_ids,
        "summary": summary, "out_of_fold_per_query_metrics": pooled, "folds": fold_results, "tests": tests,
        "reference_only": {
            "selected_lexical": target["summary"]["selected_lexical"],
            "original_lexical_calibrated": target["summary"]["lexical_calibrated"],
            "scope": "Original references, not new arm selections or additional hypothesis tests.",
        },
    }


def write_tables(output, report):
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Weight calibration with fixed lexical evidence.}",
        r"\label{tab:lexical_equal_weight}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r"Weights & MAP & N@10 & N@20 & N@30 \\",
    ]
    for family in FAMILIES:
        lines += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{{LABELS[family]}}} \\"]
        for arm, label in (("equal_weight", "Equal"), ("calibrated", "Calibrated")):
            values = report["summary"][family][arm]
            lines.append(label + " & " + " & ".join(
                f"${values[m]['fold_mean']:.4f}\\pm{values[m]['fold_std']:.4f}$" for m in METRICS) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\columnwidth}\scriptsize",
        r"LeCaRD five-fold mean $\pm$ sample SD. N@k: NDCG@k. Both arms retain each "
        r"fold's originally selected lexical backbone and the indicated expert set. "
        r"Equal weights are $1/2$ or $1/3$ per expert; calibrated weights are frozen "
        r"from the original validation procedure. Score normalization is identical.",
        r"\end{minipage}",
        r"\Description{All three original lexical evidence families are compared, "
        r"isolating weight calibration without new backbone or evidence-family selection.}",
        r"\end{table}",
    ]
    (output / "comparison_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Paired tests of lexical weight calibration.}",
        r"\label{tab:lexical_equal_weight_tests}", r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
        r"Metric & $\Delta$ & 95\% CI & $p_{\mathrm{Holm}}$ \\",
    ]
    for family in FAMILIES:
        lines += [r"\midrule", rf"\multicolumn{{4}}{{@{{}}l}}{{{LABELS[family]}}} \\"]
        for row in report["tests"]:
            if row["family"] != family:
                continue
            lo, hi = row["conditional_ci95"]
            lines.append(
                f"{row['metric'].upper()} & ${row['delta_fold_mean']:+.4f}$ & "
                f"$[{lo:+.4f},{hi:+.4f}]$ & ${row['p_holm']:.4f}$" + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\columnwidth}\scriptsize",
        r"$\Delta$: calibrated minus equal-weight fusion (equal-fold mean). "
        r"Two-sided paired query randomization uses 20,000 permutations; Holm "
        r"correction covers all 12 comparisons. CIs are unadjusted within-fold "
        r"paired bootstrap intervals (20,000 resamples), conditional on fixed "
        r"models and weights.",
        r"\end{minipage}",
        r"\Description{An exploratory matched comparison on 107 queries. "
        r"Intervals exclude refitting, recalibration and overlapping-fold fitting dependence.}",
        r"\end{table}",
    ]
    (output / "paired_tests.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_root", type=Path, default=evidence.RESULTS)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing analysis")
    start = time.perf_counter()
    target, queries, fold_ids, hashes, proof, folds = read_inputs(args.source_root)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    path = args.output_dir / "analysis_plan.json"
    cv.save_json(path, analysis_plan())
    plan_hash = cv.calibration.sha256(path)
    report = compute_report(target, queries, fold_ids, folds, read(path))
    require(cv.calibration.sha256(path) == plan_hash, "Analysis plan changed during computation")
    report.update(
        complete=True, audit_passed=True, source_run_id=target["run_id"],
        input_sha256=hashes, source_root=str(args.source_root.resolve()), analysis_plan_sha256=plan_hash,
        all_source_files_byte_verified=proof["all_source_files_byte_verified"],
        code_sha256={str(Path(m.__file__).resolve()): cv.calibration.sha256(Path(m.__file__))
                     for m in (sys.modules[__name__], evidence, sources, audit, shared,
                               cv, cv.calibration, cv.evaluation, sources.randomization)},
        software={"python": platform.python_version(), "numpy": np.__version__},
        elapsed_seconds=time.perf_counter() - start,
    )
    cv.save_json(args.output_dir / "analysis.json", report)
    write_tables(args.output_dir, report)
    cv.save_json(args.output_dir / "complete.json", {
        name: cv.calibration.sha256(args.output_dir / name)
        for name in ("analysis_plan.json", "analysis.json", "comparison_table.tex", "paired_tests.tex")
    })
    for family in FAMILIES:
        for arm in ARMS:
            print(f"{family}/{arm}: " + "; ".join(
                f"{m}={report['summary'][family][arm][m]['fold_mean']:.9f} +/- "
                f"{report['summary'][family][arm][m]['fold_std']:.9f}" for m in METRICS), flush=True)
    for row in report["tests"]:
        print(f"{row['family']}/{row['metric']}: delta={row['delta_fold_mean']:+.9f}; "
              f"CI={row['conditional_ci95']}; p_raw={row['p_raw']:.9f}; "
              f"p_Holm={row['p_holm']:.9f}; {row['decision']}", flush=True)
    print(f"Elapsed: {report['elapsed_seconds']:.1f}s. Outputs: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
