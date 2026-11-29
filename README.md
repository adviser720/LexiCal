# LexiCal

Code for **When Do Legal Labels Help? Calibrated Evidence Fusion for Legal
Case Retrieval**, by Jianyi Li, Hongbin Xiao, Shuru Tan, and Zhi Li.

This release collects the implementations used for the revised LeCaRD and
LeCaRDv2 experiments. LexiCal calibrates a lexical backbone, an expert group,
and nonnegative fusion weights. LSE is one expert, not a mandatory component
of the selected pipeline.

## Start Here

The numerical replay does not require a GPU, datasets, or model downloads.

```bash
python -m pip install -r requirements-analysis.txt
python verify_release.py
python analyze_release.py --output_dir outputs/numerical_replay
python -B -m unittest discover -s tests -v
```

`verify_release.py` checks file hashes and Python syntax; it does not
validate the experimental results. `analyze_release.py` recomputes per-seed
means, sample SDs, and paired comparisons from exported query metrics,
checks the recorded timing arithmetic, and compares the replay against
the archived numerical reference and the main table. It does not recompute
neural scores or establish checkpoint provenance.

### LeCaRD Table 2 and Table 6

`results/paper_tables.json` transcribes the affected LeCaRD entries in
Tables 2 and 6 of the manuscript. The archived `results/query_metrics.csv`
and `results/numerical_reference.json` still describe the runs in
[`v1.0.0`](https://github.com/adviser720/LexiCal/tree/v1.0.0).
The manuscript's Cross-Encoder MAP, SAILER NDCG values, and LexiCal means
and per-seed NDCG@10 differ from those archived runs. Matching per-query
outputs for these entries have not been verified. The archived LeCaRD
paired statistics in `paper_tables.json` do not validate the transcribed
values.

As a result, the main-table comparison in `analyze_release.py` and its
corresponding test do not pass on this branch. To replay the archived
runs with their original tables, use the `v1.0.0` tag.

## Training Environment

Python 3.11 is recommended for a new installation. The measured server used
Python 3.9.25, PyTorch 2.6.0+cu124, Transformers 4.57.6, NumPy 1.26.4,
scikit-learn 1.6.1, psutil 7.2.2, and one CPU thread for timing.
CUDA/package compatibility should be checked on the target machine.

```bash
python -m venv .venv
# Linux:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-runtime.txt
```

**Do not install jieba for the paper protocol.** The recorded runs used the
fallback character tokenizers. Some preserved historical requirements files
list jieba; use the root requirements for this release instead.
Installing jieba can change sparse scores, calibration, and fingerprints.

## Experiment Entry Points

Run each experiment in a separate Python process. The historical folder
names are retained to isolate incompatible same-named modules and preserve
runtime fingerprints. `run_experiment.py` dispatches to those exact scripts
without changing arguments or training behavior.

```bash
python run_experiment.py --list
python run_experiment.py lecard_seed42 --help
python run_experiment.py lecard_repeat --help
python run_experiment.py lecardv2_lse --help
```

| Name | Experiment |
| --- | --- |
| `lecard_seed42` | Original five-fold LSE training and calibration |
| `lecard_repeat` | Training seeds 43/44, fixed split seed 42 |
| `lecardv2_lse` | Fixed 576/32/32/160 roles, training seeds 42/43/44 |
| `lecard_facts` | Facts-only flat control |
| `lecard_charges_flat` | Facts-plus-charges flat control |
| `lecard_no_interaction` | Self-only node control |
| `lecard_cross_encoder` / `lecardv2_cross_encoder` | Supervised baseline |
| `lecard_sailer` / `lecardv2_sailer` | Zero-shot baseline |
| `lecard_lexical_preflight` | CPU lexical reconstruction before timing |
| `lecard_cost` / `lecardv2_cost` | Frozen scoring-time benchmarks |

Full commands, input/output schemas, resume rules, and analysis routes:
[Reproduction Guide](docs/REPRODUCE.md).

## Data And Models

Dataset originals, processed case text, relevance files, and model weights
are **not** included. Obtain the datasets from their authors:

- [LeCaRD](https://github.com/myx666/LeCaRD)
- [LeCaRDv2](https://github.com/THUIR/LeCaRDv2)

Models used: `hfl/chinese-roberta-wwm-ext`, `shibing624/text2vec-base-chinese`,
and `CSHaitao/SAILER_zh`. Download local model directories before training.
SAILER's release scripts pin revision
`7b6bd0c2f3eca94c7bf89c79469ec523080dc040` and verify model files.
The historical server model names alone do not certify identical bytes to
every later Hub download.

Exact training replay additionally requires the paper's processed fields.
The lexical `legacy_fields` text includes recorded structure fields, not
only raw facts. Preparation scripts do not regenerate those extracted
fields. Hash-locked scripts will reject rebuilt inputs with different bytes.
Do not edit reference hashes to bypass this check.
See [Input Availability](docs/INPUT_AVAILABILITY.md).

The included v2 score cache and LeCaRD lexical references contain numerical
scores and IDs, not case text. Historical LSE entries in the v2 cache are
ignored by the new LSE training entry.

## Layout

- Root helpers: verification, experiment dispatch, numerical replay.
- Dated experiment directories: byte-preserved training/evaluation code,
  input references, and historical instructions.
- `tools/`: processed-data preparation utilities.
- `results/`: revised main tables, seed/query metrics, figure-3 source data.
- `分析脚本/`: original analysis and provenance-check implementations.
- `公开代码/`: historical shared modules imported by those analysis scripts.
- `docs/`: current reproduction and input-availability guides.

Original Chinese directory names are intentional; use UTF-8 filenames.
The original analysis scripts may require the original artifact directory
layout and prior hash-bound provenance records. They are not all runnable
from this code-only export. The root numerical replay is portable.

## Scope

LeCaRD averages five test-fold means before computing training-seed SD.
LeCaRDv2 averages 160 test queries. The three training seeds reuse the same
queries and do not create 321 or 480 independent evaluation units.
The selected v2 BM25+Charge pipeline is deterministic and excludes LSE.

Timing concerns resident-index candidate-pool ranking, not full-corpus
retrieval or standalone request latency. Technical timing repeats are not
training seeds. This release does not rerun training or GPU timing during
packaging.

## License And Citation

The existing author code license is MIT; see [LICENSE](LICENSE).
Dataset and pretrained-model licenses remain with their owners.
`CITATION.cff` records author names and the paper title; publication DOI,
conference bibliographic fields, and repository URL should be added only
after they are assigned or confirmed.
