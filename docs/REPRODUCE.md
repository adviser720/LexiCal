# Reproduction Guide

## 1. Two Replay Levels

1. **Numerical replay:** run the root helpers using included query metrics.
   This needs NumPy only. It verifies revised table arithmetic, seed SD,
   the two principal paired comparisons, the saved v2 Holm family, and
   the arithmetic of recorded technical timing repeats.
2. **Training/inference replay:** obtain processed inputs and local models,
   then run the original experiment entries. This additionally requires
   PyTorch, Transformers, and the recorded preprocessing/score references.

Numerical replay is not a claim that neural predictions or GPU timings were
independently regenerated. Some historical provenance scripts depend on
original server artifacts and absolute-path fingerprints. Do not remove
those checks merely to make an artifact from a new location pass.

## 2. Required Inputs

LeCaRD `data_dir`:

```text
cases.jsonl
train_pairs.jsonl
val_pairs.jsonl
test_pairs.jsonl
split_report.json
```

LeCaRDv2 `data_dir`:

```text
cases.jsonl
train_pairs.jsonl
val_pairs.jsonl
test_pairs.jsonl
```

Cases have unique `case_id`, nonempty `raw_text` when referenced, and a
`charges` list (possibly empty). Lexical `legacy_fields` also uses the
recorded element/evidence, skeleton/path and article fields.

Pair objects:

```json
{"case_id_a":"q_demo","case_id_b":"c_demo","label":1,"relevance":3,"pair_type":"positive","sample_weight":1.0}
```

These IDs are synthetic. Pair labels equal `int(relevance > 0)`.
Candidate pools include all provided candidates; do not sample only
positives or change evaluation units.

V2's preserved original score cache is:

```text
references/lecardv2_expert_router_score_cache.json
```

Only its BM25/Charge scores are used in new LSE training. Historical LSE
entries are retained solely to preserve the original file fingerprint.

## 3. LeCaRD: Three Training Seeds

Examples use paths relative to the repository root. Substitute your
existing processed-data/model paths, not the historical server paths.
The pretrained directory for the seed-repeat wrapper must be named
`chinese-roberta-wwm-ext`, as checked by the original protocol.

Original seed 42:

```bash
python run_experiment.py lecard_seed42 \
  --data_dir data/lecard --model_name models/chinese-roberta-wwm-ext \
  --output_dir outputs/lecard_seed42 \
  --seed 42 --folds 5 --early_stop_queries 10 --calibration_queries 10 \
  --epochs 8 --patience 3 --batch_size 96 --lr 2e-5 \
  --num_workers 2 --accumulation_steps 1 --device cuda \
  --input_mode raw_text+charges --lexical_text_mode legacy_fields \
  --alpha_step 0.05 --fusion_metric ndcg@10 --dry_run
```

Remove `--dry_run`, add `--resume`, and repeat exactly the other settings.
The original seed-42 entry builds lexical scores; the repeat entry uses
the preserved original lexical cache and the same five folds.

Seed 43:

```bash
python run_experiment.py lecard_repeat \
  --data_dir data/lecard --model_name models/chinese-roberta-wwm-ext \
  --output_dir outputs/lecard_seed43 --training_seed 43 --split_seed 42 \
  --epochs 8 --patience 3 --batch_size 96 --lr 2e-5 \
  --num_workers 2 --accumulation_steps 1 --device cuda --dry_run
```

After preflight, replace `--dry_run` with `--resume --check_model`.
Then remove `--check_model`, keep `--resume`, to train.
For seed 44 change only `--training_seed 44` and the output directory.
Do not use `--seed 43` on the old five-fold entry: it also changes splits.

Per-seed completion: `summary.json` has `complete=true`,
`completed_folds=5`, `query_count=107`.
Keep all five fold results, calibration/test scores, training histories,
split manifests, and checkpoint files locally.

## 4. LeCaRDv2: Three Training Seeds

The split roles stay 576 training, 32 early-stop, 32 calibration, and
160 test queries.

```bash
python run_experiment.py lecardv2_lse \
  --data_dir data/lecardv2 \
  --score_cache references/lecardv2_expert_router_score_cache.json \
  --model_name models/chinese-roberta-wwm-ext \
  --output_dir outputs/lecardv2_seed42 --seed 42 \
  --epochs 8 --patience 3 --batch_size 96 --lr 2e-5 \
  --num_workers 2 --accumulation_steps 1 --device cuda --dry_run
```

After preflight, replace `--dry_run` with `--resume`.
Use new output directories and `--seed 43` / `--seed 44` for the other runs.
The original v2 entry has no `--check_model` option.
All configuration selection uses calibration queries before test scoring.

Outputs: root `manifest.json`, `result.json`, `complete.json`;
`fold_1/` role manifest, histories, calibration and test score JSON,
selection-freeze marker, and `model/best.pt`.

## 5. LeCaRD Input/Structure Controls

Use the seed-42 arguments in section 3, changing entry and output only:

- `lecard_facts`: append `--case_representation flat_concat --flat_max_seq_len 256`.
- `lecard_charges_flat`: append `--case_representation flat_concat --flat_max_seq_len 256`.
- `lecard_no_interaction`: append `--node_interaction none`.

All keep `--input_mode raw_text+charges`. The facts-only runtime implements
the controlled removal internally; do not change the lexical input to
raw-text-only. Query roles, visible fact prefix, and train budget stay fixed.
Inspect the entry's `--help` before starting.

## 6. Baselines

LeCaRD Cross-Encoder:

```bash
python run_experiment.py lecard_cross_encoder \
  --data_dir data/lecard \
  --fold_manifest lecard_cross_encoder_20261114/reference_manifest.json \
  --reference_summary lecard_cross_encoder_20261114/reference_summary.json \
  --model_name models/text2vec-base-chinese --output_dir outputs/lecard_ce \
  --text_mode legacy_fields --epochs 8 --patience 3 \
  --batch_size 8 --eval_batch_size 16 --lr 2e-5 --weight_decay 0.01 \
  --max_length 512 --max_chars_per_case 1200 --accumulation_steps 1 \
  --seed 42 --device cuda --dry_run
```

LeCaRDv2 Cross-Encoder:

```bash
python run_experiment.py lecardv2_cross_encoder \
  --data_dir data/lecardv2 \
  --score_cache references/lecardv2_expert_router_score_cache.json \
  --model_name models/text2vec-base-chinese --output_dir outputs/lecardv2_ce \
  --text_mode legacy_fields --epochs 8 --patience 3 \
  --batch_size 8 --eval_batch_size 16 --lr 2e-5 --weight_decay 0.01 \
  --max_length 512 --max_chars_per_case 1200 --accumulation_steps 1 \
  --seed 42 --device cuda --dry_run
```

Remove `--dry_run`, add `--resume` for training. The v2 entry additionally
supports `--resume --check_model`. These are one-seed baselines; do not
invent training-seed SD for them.

LeCaRD zero-shot SAILER:

```bash
python run_experiment.py lecard_sailer \
  --data_dir data/lecard \
  --fold_manifest lecard_sailer_20261114/reference_manifest.json \
  --reference_summary lecard_sailer_20261114/reference_summary.json \
  --model_dir models/SAILER_zh --output_dir outputs/lecard_sailer \
  --batch_size 16 --max_length 512 --device cuda --dry_run
```

LeCaRDv2 zero-shot SAILER:

```bash
python run_experiment.py lecardv2_sailer \
  --data_dir data/lecardv2 \
  --score_cache references/lecardv2_expert_router_score_cache.json \
  --model_dir models/SAILER_zh --output_dir outputs/lecardv2_sailer \
  --batch_size 16 --max_length 512 --device cuda --dry_run
```

Both pin the published model revision. After data preflight, use
`--resume --check_model` for a small forward test; then remove
`--check_model` and keep `--resume` to score. These entries do not train.
Their historical instructions explain explicit model downloading.

## 7. Computation Benchmarks

The original benchmarks are **hash-locked replay tools for the original
seed-43 run**, not configurable performance suites for arbitrary retraining.
They require the exact original run files, processed inputs and, for LeCaRD,
checkpoints and encoder files. A new training output will normally fail the
original benchmark reference hashes. That failure must not be bypassed.

LeCaRD lexical preflight:

```bash
python run_experiment.py lecard_lexical_preflight \
  --run_dir original_runs/lecard_seed43 --data_dir data/lecard \
  --output_dir outputs/lecard_lexical_preflight
```

LeCaRD:

```bash
python run_experiment.py lecard_cost \
  --run_dir original_runs/lecard_seed43 --data_dir data/lecard \
  --model_name models/chinese-roberta-wwm-ext \
  --output_dir outputs/lecard_cost \
  --batch_size 96 --repeats 3 --warmups 1 --cpu_threads 1 \
  --device cuda --dry_run
```

After preflight, replace `--dry_run` with `--resume --check_model`;
then remove `--check_model` for timing.

LeCaRDv2:

```bash
python run_experiment.py lecardv2_cost \
  --run_dir original_runs/lecardv2_seed43 --data_dir data/lecardv2 \
  --score_cache references/lecardv2_expert_router_score_cache.json \
  --output_dir outputs/lecardv2_cost \
  --repeats 3 --warmups 1 --cpu_threads 1 --device cpu --dry_run
```

Then use `--resume --check_scores`, then `--resume` for timing.
V2 uses CPU only; its selected pipeline contains no LSE.
Keep warmups, cyclic ordering, thread settings, and repeat counts unchanged.

## 8. Statistics, Calibration Sensitivity And RRF

The original implementations and their local imports are in `分析脚本/`.

| Analysis | Script |
| --- | --- |
| LeCaRD three-seed summary | `summarize_lecard_seed_repeats.py` |
| V2 three-seed summary | `summarize_lecardv2_seed_repeats.py` |
| LeCaRD main paired comparison | `analyze_lecard_main_comparison.py` |
| V2 paired comparisons | `analyze_lecardv2_disjoint_statistics.py` |
| Input/node controls | `analyze_ablation_statistics.py` |
| LeCaRD calibration subsets | `diagnose_calibration_size.py` |
| V2 calibration subsets | `diagnose_lecardv2_disjoint_calibration_size.py` |
| Equal weighting | `analyze_lexical_equal_weight.py`, `analyze_lecardv2_equal_weight.py` |
| RRF | `analyze_lecardv2_rrf.py` |
| Charge groups | `analyze_lecardv2_charge_groups.py` |

Run each in its own process. Their original CLI is preserved; use `--help`
and the explicit input flags where available. They additionally require
prior complete run records, score files, pair files and provenance reports
under the original `待核查结果/` layout. Those reports are not all included
in this code-only export. Several also verify historical absolute paths.

The portable root replay avoids those machine-specific audit dependencies
and exports no legal case text. It is the supported first check of this
release. RRF and calibration code is provided, but full artifact-level
reexecution of those analyses still requires the original score/provenance
inputs, not just the exported per-query metric CSV.

## 9. Resume And Troubleshooting

- New empty output: no `--resume`.
- Existing preflight output: same arguments plus `--resume`.
- Interrupted run: same code, input bytes, model files, paths and settings.
- Changing a seed, batch size, path or source bytes: use a new output.
- Existing complete run: verified reuse, not automatic retraining.
- `jieba not found`: expected character-tokenizer path for the paper.
- Hash mismatch: inspect data/version/tokenizer/line endings; do not edit hashes.
- `--check_model` unrecognized: use it only on entries supporting that flag.
- CUDA OOM: the measured device reported approximately 48 GiB, and LSE
  allocated 25.574 GiB peak. A stock 24 GB RTX 4090 may not fit batch 96.
  A smaller batch is a changed setting, not an identical protocol replay.
- `Refusing a nonempty output directory`: choose a new directory.
- Wrong same-named module: use the root dispatcher in a separate process.
