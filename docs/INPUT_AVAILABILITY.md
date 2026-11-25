# Input Availability

## Included

- Author-written training, evaluation, calibration, baseline and timing code.
- Exact experiment reference JSON and file hashes.
- Numerical lexical cache, query IDs, and selection references.
- Numerical main tables and per-query metrics for seeds 42/43/44.
- Figure-3 numerical source CSV.
- MIT license carried forward from the existing public-code directory.

## Not Included

- Legal case text or original/processed `cases.jsonl`.
- Dataset original relevance files and training pairs.
- Model weights, optimizer states and checkpoints.
- API tokens, credentials, `.git`, IDE files, caches or local virtual environments.
- Manuscript drafts, reviewer comments and internal writing/audit narratives.
- All original path-bound provenance reports and full run artifacts.

Original experiment references and historical instructions retain some
historical machine path strings because their exact bytes are fingerprinted.
These are provenance strings, not live download locations or credentials.
Current examples in `REPRODUCE.md` use replaceable relative paths.

## Access Routes

| Material | Route |
| --- | --- |
| LeCaRD originals | Dataset authors' repository: https://github.com/myx666/LeCaRD |
| LeCaRDv2 originals | Dataset authors' repository: https://github.com/THUIR/LeCaRDv2 |
| LSE pretrained encoder | https://huggingface.co/hfl/chinese-roberta-wwm-ext |
| Cross-Encoder initial encoder | https://huggingface.co/shibing624/text2vec-base-chinese |
| SAILER encoder | https://huggingface.co/CSHaitao/SAILER_zh/tree/7b6bd0c2f3eca94c7bf89c79469ec523080dc040 |
| Numerical results | `results/` in this release |
| Exact processed structure fields and complete original run artifacts | Not deposited in this code-only release |

## Exact Training Replay Boundary

The supplied preparation utilities accept existing processed fields.
They do not recreate all historical legal-label/structure extraction.
Original cases transformed using a different extraction procedure or a
different JSON serialization will not match the locked input hashes.

Before describing the public repository as supporting full end-to-end
replication of the final scores, the authors need to settle the
redistribution/access route for the exact processed fields and original
hash-bound artifacts, including dataset-license constraints.
Do not claim those inputs are publicly available merely because code and
numerical outputs have been uploaded.

This does not prevent inspecting the model implementations, evaluation and
calibration logic, or reproducing table arithmetic and main query statistics
from the included numeric source data.
