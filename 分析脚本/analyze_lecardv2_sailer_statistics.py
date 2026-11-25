"""Exploratory paired comparisons of fixed v2 SAILER, BM25 and selected fusion."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
import statistics

import numpy as np

import audit_lecardv2_sailer as audit
import analyze_ablation_statistics as shared
import summarize_main_results as randomization


read, sha, require, save = audit.read, audit.sha, audit.require, audit.cv.save_json
METRICS = audit.METRICS
TARGETS = ("bm25", "fusion_bm25_charge_jaccard")
REPETITIONS, SEED = 20000, 42
DEFAULT_OUTPUT = audit.RESULTS / "lecardv2_sailer_statistics_20261118"
LABELS = {"bm25": "BM25", "fusion_bm25_charge_jaccard": "BM25＋Charge（当前所选流程）"}


def analysis_plan():
    return {
        "targets": list(TARGETS), "baseline": "sailer_zero_shot", "metrics": list(METRICS),
        "test_count": 8, "query_count": 160,
        "statistic": "Unweighted mean of target-minus-SAILER paired query metrics",
        "test": "Two-sided paired query sign-flip randomization",
        "permutations": REPETITIONS, "resampling_seed": SEED,
        "monte_carlo_correction": "(extreme+1)/(permutations+1)",
        "bootstrap_repetitions": REPETITIONS,
        "bootstrap": "Paired resampling of 160 queries; linear 2.5/97.5 percentile intervals",
        "multiplicity": "Holm over these eight comparisons, not all paper experiments",
        "alpha": 0.05, "fitting_or_recalibration_performed": False,
        "timing": "Saved before p-values, after descriptive test results were already known; "
                  "exploratory follow-up, not preregistered or independent confirmation",
        "seed_policy": "Three LSE seeds remain descriptive. The selected target is an untrained "
                       "BM25+Charge branch with identical query metrics across seeds. "
                       "No best-seed choice and no pooling into n=480.",
        "limitations": [
            "Conditional on fixed scores, selected weights and query-level exchangeability.",
            "Intervals exclude training, model selection and calibration uncertainty.",
            "Shared candidates or related queries may induce dependence not captured by query resampling.",
            "Different inputs and pretraining; no same-information architecture or causal label test.",
            "SAILER pretraining overlap cannot independently be excluded.",
            "No rejection is not equivalence or noninferiority.",
            "New baseline added after historical test results were known.",
            "No new training, altered ranking choices, paper tables or images.",
        ],
    }


def verify_audit(path):
    proof = read(path)
    marker = read(path.parent / "complete.json")
    require(marker["audit_complete"] is True and marker["audit_sha256"] == sha(path),
            "Audit completion marker differs")
    require(proof["audit_passed"] and proof["all_13_result_files_byte_verified"]
            and proof["independent_main_metric_checks_passed"]
            and proof["baseline_comparison"]["baseline_cache_metrics_recomputed"],
            "Required input audit did not pass")
    audit.verify_hashes({n: Path(p) for n, p in proof["input_paths"].items()}, proof["input_sha256"])
    audit.verify_hashes({n: Path(p) for n, p in proof["original_source_paths"].items()},
                        proof["original_source_sha256"])
    audit.verify_hashes({p: Path(p) for p in proof["runtime_code_sha256"]}, proof["runtime_code_sha256"])
    require(sha(Path(audit.__file__)) == proof["audit_code_sha256"]
            and sha(Path(audit.metric_audit.__file__)) == proof["independent_metric_code_sha256"],
            "Auditing code changed")
    require(sha(audit.SEED_PROOF) == proof["baseline_comparison"]["three_seed_summary_sha256"],
            "Baseline summary changed")
    baseline = read(audit.SEED_PROOF)
    audit.verify_hashes({n: Path(p) for n, p in baseline["input_paths"].items()}, baseline["input_sha256"])
    return proof


def compute_report(proof, plan):
    require(plan == analysis_plan(), "Fixed paired comparison plan changed")
    queries = proof["test_query_ids"]
    require(len(queries) == len(set(queries)) == 160, "Expected 160 unique test queries")
    sailer = proof["independent_per_query_metrics"]["test"]
    require(set(sailer) == set(queries), "SAILER paired query coverage differs")
    tests = []
    for target in TARGETS:
        rows = proof["baseline_comparison"]["paired_baselines"][target]
        require(set(rows) == set(queries), "Target paired query coverage differs")
        for metric in METRICS:
            a = [sailer[q][metric] for q in queries]
            b = [rows[q][metric] for q in queries]
            result = shared.paired_analysis(a, b, [1] * len(queries),
                                            REPETITIONS, REPETITIONS, SEED)
            for name, expected in (("baseline_fold_mean", proof["test_metrics"][metric]),
                                   ("target_fold_mean",
                                    proof["baseline_comparison"]["summary"][target][metric]["mean"])):
                audit.metric_audit.close(result[name], expected, name)
            row = {k: v for k, v in result.items() if k not in (
                "fold_differences", "baseline_fold_mean", "target_fold_mean", "delta_fold_mean")}
            row.update(target=target, baseline="sailer_zero_shot", metric=metric,
                       baseline_query_mean=statistics.mean(a), target_query_mean=statistics.mean(b),
                       delta_query_mean=result["delta_fold_mean"])
            tests.append(row)
            print(f"Computed {len(tests)}/8: {target}/{metric}", flush=True)
    require(len(tests) == plan["test_count"], "Comparison family differs")
    for row, adjusted in zip(tests, shared.holm_adjust([r["p_raw"] for r in tests])):
        row.update(p_holm=adjusted, reject_after_holm=adjusted < plan["alpha"])
    return {"query_ids": queries, "unique_query_count": 160, "tests": tests,
            "sailer_metrics": proof["test_metrics"],
            "three_seed_descriptive_summary": proof["baseline_comparison"]["summary"],
            "recorded_environment": proof["recorded_environment"],
            "recorded_timings": proof["recorded_timings"],
            "timing_scope": proof["timing_scope"]}


def write_summary(output, report):
    lines = [
        "# LeCaRDv2 SAILER核查与固定预测配对比较", "",
        "完整13文件指纹、原案例/候选/角色、官方模型记录及独立四指标重算通过。"
        "服务器权重字节未由本地独立读取；本地官方模型字节与运行记录一致。", "",
        "## 描述性结果", "",
        "| 方法 | MAP | NDCG@10 | NDCG@20 | NDCG@30 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    lines.append("| SAILER零样本（一个固定模型） | " + " | ".join(
        f"{report['sailer_metrics'][m]:.6f}" for m in METRICS) + " |")
    for name, label in (("bm25", "BM25"), ("model", "LSE三种子均值±样本SD"),
                        ("fusion_bm25_model", "BM25＋LSE三种子均值±样本SD"),
                        ("fusion_bm25_charge_jaccard", "BM25＋Charge（当前所选流程）")):
        table = report["three_seed_descriptive_summary"][name]
        lines.append("| " + label + " | " + " | ".join(
            f"{table[m]['mean']:.6f}±{table[m]['sample_sd']:.6f}"
            if name in ("model", "fusion_bm25_model") else f"{table[m]['mean']:.6f}"
            for m in METRICS) + " |")
    lines += [
        "", "## 配对比较", "",
        "差值为目标减SAILER。双侧配对查询符号翻转20,000次，配对查询bootstrap20,000次；"
        "Holm仅覆盖下表8项，95%区间为未校正条件百分位区间。", "",
        "| 目标 | 指标 | 差值 | 条件95%区间 | 原始p | Holm p | 提升/持平/下降 |",
        "| --- | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for row in report["tests"]:
        lo, hi = row["conditional_ci95"]
        lines.append(
            f"| {LABELS[row['target']]} | {row['metric']} | {row['delta_query_mean']:+.6f} | "
            f"[{lo:+.6f}, {hi:+.6f}] | {row['p_raw']:.6f} | {row['p_holm']:.6f} | "
            f"{row['target_wins']}/{row['ties']}/{row['baseline_wins']} |")
    timings = report["recorded_timings"]
    encoding = sum(r["encode_seconds"] for r in timings.values())
    scoped = sum(r[k] for r in timings.values()
                 for k in ("load_seconds", "encode_seconds", "pair_scoring_seconds"))
    lines += [
        "", "## 耗时口径", "",
        f"运行记录：校准编码{timings['calibration']['encode_seconds']:.3f}秒，"
        f"测试编码{timings['test']['encode_seconds']:.3f}秒，编码合计{encoding:.3f}秒。"
        f"两角色模型加载＋编码＋配对评分合计{scoped:.3f}秒。"
        "不包括文件哈希、数据解析、读写及其他开销，也不是总墙钟时间。"
        "此前半小时到一小时预留明显偏保守，不是实测。", "",
        "## 结论边界", "",
        "这是已有测试点估计知晓后新增的探索性比较，不是预注册或独立确认。"
        "三种子仍共享160查询，不是480个独立样本。"
        "SAILER只报告一个固定零样本模型，不制造训练种子SD。"
        "查询区间不包括重训、早停和校准不确定性；同库候选复用及相关查询依赖可能未捕获。", "",
        "当前最终流程是BM25＋Charge，LSE权重为0。"
        "高于SAILER不证明LSE节点结构贡献；SAILER与LSE接近也不证明等效。"
        "LeCaRD旧五折强基线比较不能被v2结果替换。", "",
        "## 下一步", "",
        "无需重训或重跑本SAILER。建议先做缓存级SAILER融合诊断，"
        "使用固定32校准查询选择SAILER＋BM25、SAILER＋Charge、SAILER＋LSE的权重，"
        "独立保存完整计划和配置后再评估同160测试查询；三个LSE种子均保留。"
        "这项尚未执行，用于检查信号互补或冗余，不保证指标提升。"
        "旧v2 Cross-Encoder来源核查及最终贡献定位仍独立待办。论文正文、表格及图片未修改。",
    ]
    with (output / "统计结论.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior_audit", type=Path, default=audit.DEFAULT_OUTPUT / "audit.json")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing analysis")
    proof = verify_audit(args.prior_audit)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plan_path = args.output_dir / "analysis_plan.json"
    save(plan_path, analysis_plan())
    plan_hash = sha(plan_path)
    report = compute_report(proof, read(plan_path))
    require(sha(plan_path) == plan_hash, "Analysis plan changed during computation")
    verify_audit(args.prior_audit)
    report.update(
        audit_passed=True, analysis_plan=analysis_plan(), analysis_plan_sha256=plan_hash,
        prior_audit_sha256=sha(args.prior_audit), training_performed=False,
        recalibration_performed=False, test_selection_performed=False,
        software={"python": platform.python_version(), "numpy": np.__version__},
        code_sha256={str(path): sha(path) for path in (
            Path(__file__), Path(audit.__file__), Path(shared.__file__), Path(randomization.__file__))},
    )
    save(args.output_dir / "analysis.json", report)
    write_summary(args.output_dir, report)
    save(args.output_dir / "complete.json", {
        "analysis_complete": True,
        "artifact_sha256": {name: sha(args.output_dir / name)
                            for name in ("analysis_plan.json", "analysis.json", "统计结论.md")}})
    for row in report["tests"]:
        print(f"{row['target']}/{row['metric']}: delta={row['delta_query_mean']:+.6f}; "
              f"Holm={row['p_holm']:.6f}; W/T/L="
              f"{row['target_wins']}/{row['ties']}/{row['baseline_wins']}")
    print("Saved:", args.output_dir)


if __name__ == "__main__":
    main()
