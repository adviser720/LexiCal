"""Freeze calibration-only SAILER fusion choices for all three audited v2 seeds."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import platform
import statistics

import numpy as np

import analyze_lecardv2_sailer_statistics as sources


audit, cv = sources.audit, sources.audit.cv
read, sha, require, save = audit.read, audit.sha, audit.require, audit.cv.save_json
calibration, evaluation = audit.runner.calibration, audit.runner.evaluation
SEEDS = (42, 43, 44)
EXPERTS = ("sailer", "bm25", "charge", "lse")
FAMILIES = {
    "sailer_bm25": ("sailer", "bm25"),
    "sailer_charge": ("sailer", "charge"),
    "sailer_lse": ("sailer", "lse"),
}
METHODS = (*EXPERTS, *FAMILIES, "original_selected_pipeline")
METRICS = audit.METRICS
STEP, OBJECTIVE = .05, "ndcg@10"
REPETITIONS, RESAMPLING_SEED = 20000, 42
COMPARATORS = ("sailer", "second_expert", "original_selected_pipeline")
DEFAULT_OUTPUT = audit.RESULTS / "lecardv2_sailer_fusion_20261118"
AUDIT_SHA = "ebe3f83c97668dd81b2109495fa4fba8718934f36817f844afecf800b4672943"
LABELS = {
    "sailer": "SAILER", "bm25": "BM25", "charge": "Charge", "lse": "LSE",
    "sailer_bm25": "SAILER＋BM25", "sailer_charge": "SAILER＋Charge",
    "sailer_lse": "SAILER＋LSE", "original_selected_pipeline": "原所选BM25＋Charge",
}


def experiment_plan():
    return {
        "protocol": "lecardv2_sailer_cached_pair_fusion_v1",
        "families": {name: list(experts) for name, experts in FAMILIES.items()},
        "training_seeds": list(SEEDS), "batch_size_of_existing_lse_training": 96,
        "fixed_role_counts": {"train": 576, "early_stop": 32, "calibration": 32, "test": 160},
        "scope": "Only the three listed pairs; all families and seeds reported. No new overall "
                 "winner, three-way fusion, backbone choice or original-method replacement.",
        "calibration_metric": OBJECTIVE, "weight_step": STEP,
        "grid_count_per_pair_per_seed": 21,
        "grid_rule": "SAILER first, its weight ascending 0..1; nonnegative simplex with endpoints",
        "grid_ties": "First exact maximum, no rounding before selection",
        "normalization": "Per query and expert minmax within the role's candidate pool; "
                         "range <=1e-12 becomes zero, inherited score arithmetic",
        "equal_reference": "Exact 0.5/0.5 weights, descriptive, no calibration or test selection",
        "ranking_ties": evaluation.SCORE_TIE_POLICY,
        "metrics": list(METRICS),
        "barrier": "All three seed calibration files and plan saved and hashed before any "
                   "new fusion test evaluation",
        "statistical_plan": {
            "targets": list(FAMILIES), "comparators": list(COMPARATORS),
            "metric_count": 4, "test_count": 36,
            "aggregation": "First average each query's metric across all three fixed seeds; "
                           "then average the same 160 queries, not 480 independent rows. "
                           "This is metric averaging, not score/ranking ensembling.",
            "second_experts": {name: experts[1] for name, experts in FAMILIES.items()},
            "test": "Two-sided paired query sign-flip randomization of mean metric differences",
            "permutations": REPETITIONS, "bootstrap_repetitions": REPETITIONS,
            "resampling_seed": RESAMPLING_SEED,
            "monte_carlo_correction": "(extreme+1)/(permutations+1)",
            "bootstrap": "Paired 160-query resampling, linear 2.5/97.5 percentile intervals",
            "multiplicity": "Holm across all 36 planned rows, including identical contrasts; "
                            "duplicates flagged, not independent evidence; not whole-paper control",
            "alpha": .05, "equal_weight_tests": False,
        },
        "dispersion": "Mean and sample SD ddof=1 of three seed-specific query means, descriptive; "
                      "deterministic branches repeated for alignment, not three new trainings",
        "timing": "Plan saved before new fusion test evaluation and p-values, after historical "
                  "baseline/test results were known; exploratory, not preregistered or confirmation",
        "training_performed": False, "model_inference_performed": False,
        "limitations": [
            "One fixed split; no uncertainty for retraining, epoch selection or calibration.",
            "Only three existing seeds; identical untrained branches do not establish LSE stability.",
            "Seed-averaged query effects need not hold for every seed or query.",
            "Shared candidates/related queries may violate query exchangeability.",
            "Different input/pretraining from LSE; not a same-information architecture ablation.",
            "SAILER pretraining overlap cannot independently be excluded.",
            "No rejection does not establish equivalence, noninferiority or no effect.",
            "Candidate-pool ranking, not whole-corpus retrieval.",
            "Adding trained LSE or metadata makes the fusion distinct from pure zero-shot SAILER.",
            "Record consistency cannot rule out all unrecorded test use or verify server weights directly.",
        ],
    }


def measured(values, groups, independent=False):
    metrics, rows = calibration.measure(values, groups)
    if independent:
        expected = audit.independent_rows(values, groups)
        for q in groups:
            require(rows[q]["candidate_count"] == len(groups[q]), "Candidate count differs")
            for m in METRICS:
                audit.metric_audit.close(rows[q][m], expected[q][m], f"independent/{q}/{m}")
    return {"metrics": metrics, "per_query_metrics": rows}


def normalized(scores, groups):
    require(set(scores) == set(EXPERTS), "Unexpected expert set")
    cv.validate_scores(scores, groups, EXPERTS)
    return {name: evaluation.minmax_normalize_scores(scores[name], groups) for name in EXPERTS}


def calibrate(scores, groups):
    """Selection receives calibration scores and qrels only, never test records."""
    norms = normalized(scores, groups)
    methods = {}
    for name, experts in FAMILIES.items():
        grid = []
        for weights in calibration.weight_grid(experts, STEP):
            values = calibration.fuse(norms, groups, weights)
            metrics = evaluation.evaluate_score_maps(values, groups, list(groups))
            grid.append({"weights": weights, "val_metrics": metrics})
        require(len(grid) == 21, "Unexpected fixed grid")
        best = max(grid, key=lambda r: r["val_metrics"][OBJECTIVE])
        chosen = measured(calibration.fuse(norms, groups, best["weights"]), groups, True)
        audit.compare(chosen["metrics"], best["val_metrics"], "Chosen calibration metrics")
        methods[name] = {
            "weights": best["weights"], "val_metrics": chosen["metrics"],
            "val_per_query_metrics": chosen["per_query_metrics"], "validation_grid": grid,
            "exact_best_grid_tie_count": sum(
                r["val_metrics"][OBJECTIVE] == best["val_metrics"][OBJECTIVE] for r in grid),
            "zero_weight_experts": [e for e, w in best["weights"].items() if w == 0],
        }
    return {"calibration_query_ids": list(groups), "metric": OBJECTIVE,
            "uses_test_results": False, "methods": methods}


def verify_selection(selection):
    require(set(selection) == {"calibration_query_ids", "metric", "uses_test_results", "methods"},
            "Unexpected selection record keys")
    require(selection["uses_test_results"] is False and selection["metric"] == OBJECTIVE
            and list(selection["methods"]) == list(FAMILIES), "Selection policy changed")
    ids = selection["calibration_query_ids"]
    require(len(ids) == len(set(ids)) and ids, "Invalid calibration query identities")
    for name, experts in FAMILIES.items():
        record = selection["methods"][name]
        require(set(record) == {"weights", "val_metrics", "val_per_query_metrics", "validation_grid",
                               "exact_best_grid_tie_count", "zero_weight_experts"},
                "Unexpected family selection keys")
        grid = record["validation_grid"]
        require(len(grid) == 21 and [r["weights"] for r in grid]
                == list(calibration.weight_grid(experts, STEP)), "Weight grid changed")
        for r in grid:
            require(set(r) == {"weights", "val_metrics"} and all(
                type(r["val_metrics"][m]) in (int, float)
                and np.isfinite(r["val_metrics"][m]) and 0 <= r["val_metrics"][m] <= 1
                for m in METRICS), "Invalid grid metric")
        best = max(grid, key=lambda r: r["val_metrics"][OBJECTIVE])
        require(record["weights"] == best["weights"], "Not first calibration maximum")
        audit.compare(record["val_metrics"], best["val_metrics"], "Frozen calibration metrics")
        require(record["exact_best_grid_tie_count"] == sum(
            r["val_metrics"][OBJECTIVE] == best["val_metrics"][OBJECTIVE] for r in grid),
            "Incorrect best-grid tie count")
        require(record["zero_weight_experts"] == [e for e, w in best["weights"].items() if w == 0],
                "Incorrect zero-weight record")
        require(set(record["val_per_query_metrics"]) == set(ids), "Calibration row coverage differs")
        for m in METRICS:
            audit.metric_audit.close(statistics.mean(
                record["val_per_query_metrics"][q][m] for q in ids), record["val_metrics"][m],
                f"Calibration row mean/{name}/{m}")


def evaluate_frozen(selection, scores, groups):
    verify_selection(selection)
    require(not set(selection["calibration_query_ids"]) & set(groups),
            "Calibration and test queries overlap")
    norms = normalized(scores, groups)
    methods = {name: {**measured(scores[name], groups, True), "scores": scores[name],
                      "weights": None, "zero_weight_experts": []} for name in EXPERTS}
    equal = {}
    for name, experts in FAMILIES.items():
        choice = selection["methods"][name]
        values = calibration.fuse(norms, groups, choice["weights"])
        methods[name] = {
            **measured(values, groups, True), "scores": values, "weights": choice["weights"],
            "zero_weight_experts": choice["zero_weight_experts"],
        }
        weights = {e: .5 for e in experts}
        values = calibration.fuse(norms, groups, weights)
        equal[name] = {**measured(values, groups, True), "scores": values, "weights": weights}
    return {"test_query_ids": list(groups), "methods": methods, "equal_weight_families": equal}


def source_inputs(prior_audit):
    require(sha(prior_audit) == AUDIT_SHA, "Pinned prior SAILER audit changed")
    proof = sources.verify_audit(prior_audit)
    seed_proof = read(audit.SEED_PROOF)
    require(seed_proof["training_seeds"] == list(SEEDS) and seed_proof["complete"]
            and seed_proof["batch_size"] == 96, "Incomplete or incompatible seed summary")
    audit.verify_hashes({p: Path(p) for p in seed_proof["code_sha256"]}, seed_proof["code_sha256"])
    require(sha(audit.ROOT / "分析脚本" / "summarize_lecardv2_seed_repeats.py")
            == seed_proof["summary_code_sha256"], "Seed summary code changed")
    paths = {"prior_audit": prior_audit, "prior_audit_complete": prior_audit.parent / "complete.json",
             "seed_summary": audit.SEED_PROOF}
    for prefix, source_paths in (
            ("sailer", proof["input_paths"]), ("original", proof["original_source_paths"]),
            ("seed_proof", seed_proof["input_paths"])):
        paths.update({f"{prefix}/{name}": Path(path) for name, path in source_paths.items()})
    modules = (audit, audit.metric_audit, sources, sources.shared, sources.randomization,
               audit.runner, cv, calibration, evaluation)
    paths.update({f"code/{Path(m.__file__).name}": Path(m.__file__) for m in modules})
    paths["code/eval_lecardv2_sailer_fusion.py"] = Path(__file__)
    hashes = {name: sha(path) for name, path in paths.items()}
    reference = read(paths["seed_proof/seed42/manifest.json"])
    roles = reference["fold"]["roles"]
    groups = {}
    for split in ("train", "val", "test"):
        subset = calibration.load_pairs(paths[f"original/{split}_pairs.jsonl"])
        require(not set(groups) & set(subset), "Original query pools overlap")
        groups.update(subset)
    sailer, originals, bundles = {}, {}, {}
    for role in ("calibration", "test"):
        cache = read(paths[f"sailer/fold_1/{role}_scores.json"])
        subset = {q: groups[q] for q in roles[role]}
        expected_qrels = {q: [{"candidate_id": c, "label": label, "relevance": rel}
                             for c, label, rel in items] for q, items in subset.items()}
        audit.compare(cache["qrels"], expected_qrels, "SAILER candidate qrels")
        require(cache["identity"]["role"] == role and cache["identity"]["run_id"] == proof["run_id"]
                and cache["identity"]["reference_run_id"] == reference["run_id"],
                "SAILER role cache identity differs")
        sailer[role] = cache["scores"][audit.runner.METHOD]
        if role == "test":
            audit.compare(measured(sailer[role], subset)["per_query_metrics"],
                          read(paths["sailer/result.json"])["methods"][audit.runner.METHOD][
                              "test_per_query_metrics"], "Original SAILER metrics")
    for seed in SEEDS:
        original = read(paths[f"seed_proof/seed{seed}/result.json"])
        manifest = read(paths[f"seed_proof/seed{seed}/manifest.json"])
        require(manifest["fold"] == reference["fold"]
                and manifest["settings"]["seed"] == seed
                and manifest["settings"]["batch_size"] == 96, "Changed seed recipe or roles")
        require(original["selection"]["method"] == "fusion_bm25_charge_jaccard"
                and original["test_used_for_selection"] is False, "Original selection differs")
        originals[seed] = original
        bundle = {"seed": seed, "roles": roles,
                  "identity": {"training_seed": seed, "lse_provenance": original["provenance"],
                               "lse_checkpoint_sha256": original["training"]["checkpoint_sha256"],
                               "sailer_run_id": proof["run_id"]}}
        for role in ("calibration", "test"):
            cache = read(paths[f"seed_proof/seed{seed}/fold_1/{role}_scores.json"])
            require(cache["identity"] == {
                "provenance": original["provenance"],
                "checkpoint_sha256": original["training"]["checkpoint_sha256"]},
                "LSE evidence cache identity differs")
            subset = {q: groups[q] for q in roles[role]}
            cv.validate_scores(cache["scores"], subset, ("bm25", "charge", "lse"))
            combined = {"sailer": sailer[role], **cache["scores"]}
            normalized(combined, subset)
            bundle[role] = {"groups": subset, "scores": combined}
        bundles[seed] = bundle
    audit.verify_hashes(paths, hashes)
    return bundles, originals, paths, hashes


def freeze(bundles, output, plan_hash):
    chosen_hashes = {}
    for seed in SEEDS:
        bundle = bundles[seed]
        selected = calibrate(bundle["calibration"]["scores"], bundle["calibration"]["groups"])
        verify_selection(selected)
        path = output / f"seed{seed}_calibration.json"
        save(path, {"seed": seed, "identity": bundle["identity"], "plan_sha256": plan_hash,
                    "selection": selected})
        chosen_hashes[path.name] = sha(path)
        print(f"Seed {seed} frozen: " + str(
            {name: r["weights"] for name, r in selected["methods"].items()}), flush=True)
    marker = {
        "plan_sha256": plan_hash, "calibration_sha256": chosen_hashes,
        "all_three_selections_frozen_before_new_test_evaluation": True,
    }
    save(output / "selection_complete.json", marker)
    return {"experiment_plan.json": plan_hash, **chosen_hashes,
            "selection_complete.json": sha(output / "selection_complete.json")}


def verify_barrier(output, barrier):
    audit.verify_hashes({name: output / name for name in barrier}, barrier)
    marker = read(output / "selection_complete.json")
    require(marker["plan_sha256"] == barrier["experiment_plan.json"]
            and marker["all_three_selections_frozen_before_new_test_evaluation"] is True
            and marker["calibration_sha256"] == {
                f"seed{s}_calibration.json": barrier[f"seed{s}_calibration.json"] for s in SEEDS},
            "Selection barrier inconsistent")


def evaluate_all(bundles, originals, output, barrier):
    verify_barrier(output, barrier)
    tested = {}
    for seed in SEEDS:
        bundle = bundles[seed]
        record = read(output / f"seed{seed}_calibration.json")
        require(record["seed"] == seed and record["identity"] == bundle["identity"]
                and record["plan_sha256"] == barrier["experiment_plan.json"]
                and record["selection"]["calibration_query_ids"] == bundle["roles"]["calibration"],
                "Frozen seed identity differs")
        split = bundle["test"]
        result = evaluate_frozen(record["selection"], split["scores"], split["groups"])
        original = originals[seed]
        for key, name in (("bm25", "bm25"), ("charge", "charge_jaccard"), ("lse", "model")):
            audit.compare(result["methods"][key]["metrics"], original["methods"][name]["test_metrics"],
                          "Unchanged original single expert")
            audit.compare(result["methods"][key]["per_query_metrics"],
                          original["methods"][name]["test_per_query_metrics"], "Original single rows")
        norms = {e: evaluation.minmax_normalize_scores(split["scores"][e], split["groups"])
                 for e in ("bm25", "charge", "lse")}
        target = original["methods"][original["selection"]["method"]]
        values = calibration.fuse(norms, split["groups"], target["cache_weights"])
        pipeline = {**measured(values, split["groups"], True), "scores": values,
                    "weights": target["cache_weights"], "zero_weight_experts": []}
        audit.compare(pipeline["metrics"], target["test_metrics"], "Original pipeline metrics")
        audit.compare(pipeline["per_query_metrics"], target["test_per_query_metrics"], "Pipeline rows")
        result["methods"]["original_selected_pipeline"] = pipeline
        result.update(seed=seed, identity=bundle["identity"],
                      calibration_sha256=barrier[f"seed{seed}_calibration.json"])
        save(output / f"seed{seed}_test.json", result)
        tested[seed] = result
        print(f"Seed {seed}: frozen test scores evaluated and independent metrics checked.", flush=True)
    verify_barrier(output, barrier)
    return tested


def summarize(tested):
    require(set(tested) == set(SEEDS), "All three planned seeds required")
    queries = tested[42]["test_query_ids"]
    require(len(queries) == len(set(queries)) == 160
            and all(r["test_query_ids"] == queries for r in tested.values()),
            "Expected the same 160 unique queries, not 480")
    tables, equal_tables, mean_rows = {}, {}, {}
    for arm, names, table in (("methods", METHODS, tables),
                             ("equal_weight_families", tuple(FAMILIES), equal_tables)):
        require(all(tuple(r[arm]) == tuple(names) for r in tested.values()), "Method coverage differs")
        for name in names:
            table[name] = {}
            if arm == "methods":
                mean_rows[name] = {}
            for seed in SEEDS:
                rows = tested[seed][arm][name]["per_query_metrics"]
                require(set(rows) == set(queries), "Paired method query coverage differs")
                for m in METRICS:
                    require(all(type(rows[q][m]) in (float, int) and np.isfinite(rows[q][m])
                                and 0 <= rows[q][m] <= 1 for q in queries), "Invalid metric value")
                    audit.metric_audit.close(statistics.mean(rows[q][m] for q in queries),
                                            tested[seed][arm][name]["metrics"][m], "Query mean")
            for m in METRICS:
                values = [tested[s][arm][name]["metrics"][m] for s in SEEDS]
                table[name][m] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values),
                                  "seed_values": {str(s): v for s, v in zip(SEEDS, values)}}
            if arm == "methods":
                mean_rows[name] = {q: {
                    m: statistics.mean(tested[s][arm][name]["per_query_metrics"][q][m] for s in SEEDS)
                    for m in METRICS} for q in queries}
    for name in ("sailer", "bm25", "charge", "sailer_bm25", "sailer_charge",
                 "original_selected_pipeline"):
        for seed in (43, 44):
            audit.compare(tested[seed]["methods"][name]["per_query_metrics"],
                          tested[42]["methods"][name]["per_query_metrics"],
                          f"Deterministic branch differs across seeds/{name}")
    return {"test_query_ids": queries, "unique_query_count": 160, "seed_count": 3,
            "training_seeds": list(SEEDS), "summary": tables, "equal_weight_summary": equal_tables,
            "seed_mean_per_query_metrics": mean_rows,
            "seed_averaging_is_not_ranking_ensemble": True}


def paired_tests(summary, plan):
    require(plan == experiment_plan(), "Fixed experiment/statistical plan changed")
    rows = summary["seed_mean_per_query_metrics"]
    queries = summary["test_query_ids"]
    require(summary["unique_query_count"] == len(queries) == len(set(queries)) == 160,
            "Incorrect paired query count")
    require(set(rows) == set(METHODS) and all(set(r) == set(queries) for r in rows.values()),
            "Paired metric coverage differs")
    tests, seen = [], {}
    for family, experts in FAMILIES.items():
        for comparator in COMPARATORS:
            baseline = experts[1] if comparator == "second_expert" else comparator
            for metric in METRICS:
                a, b = [rows[baseline][q][metric] for q in queries], [
                    rows[family][q][metric] for q in queries]
                key = (tuple(a), tuple(b))
                contrast_id = f"{family}/{comparator}/{metric}"
                duplicate = seen.get(key)
                if duplicate is None:
                    raw = sources.shared.paired_analysis(
                        a, b, [1] * len(queries), REPETITIONS, REPETITIONS, RESAMPLING_SEED)
                    seen[key] = (contrast_id, raw)
                else:
                    raw = duplicate[1]
                result = {k: v for k, v in raw.items() if k not in (
                    "fold_differences", "baseline_fold_mean", "target_fold_mean", "delta_fold_mean")}
                result.update(
                    id=contrast_id, family=family, comparator=comparator, baseline=baseline,
                    metric=metric, baseline_query_mean=statistics.mean(a),
                    target_query_mean=statistics.mean(b), delta_query_mean=raw["delta_fold_mean"],
                    identical_contrast_to=duplicate[0] if duplicate else None,
                )
                tests.append(result)
        print(f"Paired comparisons completed: {family}", flush=True)
    require(len(tests) == plan["statistical_plan"]["test_count"] == 36, "Holm family changed")
    for row, adjusted in zip(tests, sources.shared.holm_adjust([r["p_raw"] for r in tests])):
        reject = adjusted < plan["statistical_plan"]["alpha"]
        row.update(p_holm=adjusted, reject_after_holm=reject,
                   decision=("fusion_higher" if reject and row["delta_query_mean"] > 0 else
                             "fusion_lower" if reject else "not_rejected"))
    return {"tests": tests, "distinct_paired_vector_comparison_count": len(seen),
            "query_count": 160, "comparison_count": 36,
            "query_seed_averaging": plan["statistical_plan"]["aggregation"]}


def verify_saved(output, bundles, originals, barrier, summary):
    verify_barrier(output, barrier)
    rebuilt = {}
    for seed in SEEDS:
        bundle = bundles[seed]
        chosen = read(output / f"seed{seed}_calibration.json")
        audit.compare(chosen["selection"],
                      calibrate(bundle["calibration"]["scores"], bundle["calibration"]["groups"]),
                      "Entire saved calibration grid reconstruction")
        result = read(output / f"seed{seed}_test.json")
        current = evaluate_frozen(chosen["selection"], bundle["test"]["scores"],
                                  bundle["test"]["groups"])
        for arm in ("methods", "equal_weight_families"):
            expected = {n: r for n, r in result[arm].items() if n != "original_selected_pipeline"}
            audit.compare(current[arm], expected, "Saved test scores and rows")
        pipeline = result["methods"]["original_selected_pipeline"]
        original = originals[seed]["methods"][originals[seed]["selection"]["method"]]
        audit.compare(pipeline["metrics"], original["test_metrics"], "Original pipeline unchanged")
        audit.compare(pipeline["per_query_metrics"], original["test_per_query_metrics"], "Pipeline rows")
        rebuilt[seed] = result
    audit.compare(summarize(rebuilt), summary, "Saved summary reconstruction")
    verify_barrier(output, barrier)


def write_summary(output, summary, stats, weights):
    lines = [
        "# LeCaRDv2 SAILER缓存级融合诊断", "",
        "固定32校准/160测试查询，三种两路融合及全部LSE种子42/43/44。"
        "先保存完整计划和三种子选择，再计算新融合测试指标。无训练、模型前向或服务器访问。"
        "旧测试结果已知，此新增分析是探索性，不是预注册或独立确认。", "",
        "## 校准权重", "",
        "| 融合 | seed42 | seed43 | seed44 |",
        "| --- | --- | --- | --- |",
    ]
    for family, experts in FAMILIES.items():
        cells = ["/".join(f"{weights[str(s)][family][e]:.2f}" for e in experts) for s in SEEDS]
        lines.append(f"| {LABELS[family]} | " + " | ".join(cells) + " |")
    lines += [
        "", "权重顺序为SAILER/第二专家；零权重表示该专家未参与，不宣称新增贡献。"
        "网格含21个端点配置，按SAILER权重升序首个精确最大值选择。", "",
        "## 测试指标", "",
        "融合与LSE相关分支为三种子均值±样本SD，ddof=1；"
        "不含LSE的确定性分支重复三次仅为对齐，不是三次独立训练。", "",
        "| 方法 | MAP | NDCG@10 | NDCG@20 | NDCG@30 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in METHODS:
        row = summary["summary"][name]
        lines.append(f"| {LABELS[name]} | " + " | ".join(
            f"{row[m]['mean']:.6f}±{row[m]['sample_sd']:.6f}"
            if name in ("lse", "sailer_lse") else f"{row[m]['mean']:.6f}" for m in METRICS) + " |")
    lines += ["", "## 精确等权参照", "",
              "| 融合 | MAP | NDCG@10 |", "| --- | ---: | ---: |"]
    for name in FAMILIES:
        row = summary["equal_weight_summary"][name]
        lines.append(f"| {LABELS[name]}，0.5/0.5 | {row['map']['mean']:.6f}"
                     f"±{row['map']['sample_sd']:.6f} | {row['ndcg@10']['mean']:.6f}"
                     f"±{row['ndcg@10']['sample_sd']:.6f} |")
    lines += [
        "", "## 条件配对比较", "",
        "差值为融合减参照。每查询先平均三种子的指标，再对相同160查询作配对符号翻转"
        "和bootstrap各20,000次；这不是分数集成、不是480独立样本。"
        "全部36项一起Holm校正，重复比较仍计入并标记。"
        "下表展示MAP/NDCG@10，其他指标与原始p保存在statistics.json。", "",
        "| 融合 | 参照 | 指标 | 差值 | 条件95%区间 | Holm p | 决策 |",
        "| --- | --- | --- | ---: | --- | ---: | --- |",
    ]
    for row in stats["tests"]:
        if row["metric"] not in ("map", "ndcg@10"):
            continue
        lo, hi = row["conditional_ci95"]
        lines.append(
            f"| {LABELS[row['family']]} | {LABELS[row['baseline']]} | {row['metric']} | "
            f"{row['delta_query_mean']:+.6f} | [{lo:+.6f}, {hi:+.6f}] | "
            f"{row['p_holm']:.6f} | {row['decision']} |")
    lines += [
        "", "## 解释边界", "",
        "区间只覆盖固定三种子预测及既定校准选择下的查询变化，不包含训练、选轮次和校准"
        "不确定性。查询或复用候选依赖可能未捕获。三种子平均正差不表示每种子、每查询都改善。"
        "未拒绝不等于等效或无作用，比较显著性不同不等于两种效应显著不同。", "",
        "SAILER＋LSE含目标数据训练信号，不再是纯零样本；SAILER＋Charge使用显式元数据。"
        "这不是同输入结构消融，不证明罪名正确性因果作用或节点不可替代。"
        "独立原方法不被新融合替换，未按测试选择新主方法、最佳种子或三路配置。"
        "LeCaRD已有结果及论文正文、摘要、表格和图片保持不动。",
    ]
    with (output / "统计结论.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def run(output, prior_audit):
    require(not output.exists(), "Refusing to overwrite an existing experiment")
    bundles, originals, paths, hashes = source_inputs(prior_audit)
    for directory in {Path(p).parent for n, p in paths.items()
                      if n.startswith("sailer/") or "/seed" in n} | {audit.RELEASE}:
        require(output.resolve() != directory.resolve()
                and directory.resolve() not in output.resolve().parents,
                "Experiment output must be separate from source artifacts")
    output.mkdir(parents=True, exist_ok=False)
    plan = {**experiment_plan(), "input_sha256": hashes,
            "input_paths": {n: str(p.resolve()) for n, p in paths.items()},
            "source_run_ids": {str(s): b["identity"] for s, b in bundles.items()}}
    save(output / "experiment_plan.json", plan)
    barrier = freeze(bundles, output, sha(output / "experiment_plan.json"))
    audit.verify_hashes(paths, hashes)
    tested = evaluate_all(bundles, originals, output, barrier)
    summary = summarize(tested)
    stats = paired_tests(summary, experiment_plan())
    verify_saved(output, bundles, originals, barrier, summary)
    audit.verify_hashes(paths, hashes)
    weights = {str(s): {name: r["weights"] for name, r in read(
        output / f"seed{s}_calibration.json")["selection"]["methods"].items()} for s in SEEDS}
    report = {
        "complete": True, "audit_passed": True, "protocol": experiment_plan()["protocol"],
        "experiment_plan_sha256": barrier["experiment_plan.json"], "barrier_sha256": barrier,
        **summary, "calibration_weights": weights,
        "source_hashes_unchanged": True, "all_calibration_grids_and_test_scores_reconstructed": True,
        "training_performed": False, "model_inference_performed": False,
        "server_access_performed": False, "new_test_selection_performed": False,
        "software": {"python": platform.python_version(), "numpy": np.__version__},
        "limitations": experiment_plan()["limitations"],
        "input_sha256": hashes, "input_paths": plan["input_paths"],
        "test_artifact_sha256": {f"seed{s}_test.json": sha(output / f"seed{s}_test.json") for s in SEEDS},
    }
    save(output / "analysis.json", report)
    save(output / "statistics.json", stats)
    write_summary(output, summary, stats, weights)
    names = ("experiment_plan.json", "selection_complete.json", "analysis.json", "statistics.json",
             "统计结论.md", *(f"seed{s}_{role}.json" for s in SEEDS for role in ("calibration", "test")))
    save(output / "complete.json", {
        "experiment_complete": True, "artifact_sha256": {n: sha(output / n) for n in names}})
    print("All grids/test scores reconstructed; original input hashes unchanged.", flush=True)
    for name in FAMILIES:
        print(name, {m: summary["summary"][name][m] for m in ("map", "ndcg@10")}, flush=True)
    print("Saved:", output, flush=True)
    return report, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior_audit", type=Path, default=audit.DEFAULT_OUTPUT / "audit.json")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    run(args.output_dir, args.prior_audit)


if __name__ == "__main__":
    main()
