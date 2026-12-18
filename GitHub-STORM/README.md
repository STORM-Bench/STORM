# STORM

**Benchmarking Multimodal Large Language Models for Visual Ordinal Regression**

STORM asks how a model can handle several rating scales while keeping the meaning of each scale intact. This repository supports three levels of verification.

| Goal | Start here | Requirements |
|---|---|---|
| Check reported values and answer formats | `audit/check.py`, `test_release.py` | Python 3.10+, NumPy for interval replay |
| Verify membership and build private records | `prepare.py` | Companion split CSVs. A local index is needed for image joins. |
| Train or evaluate the controlled models | `train.py`, `evaluate.py`, `score.py`, `run_age.py` | Locally obtained images, labels and model files. GPU details below. |

## 1. Run the offline checks

Run from this directory. No dataset or model download is needed for these checks.

~~~sh
python3 -B test_release.py
python3 -IB audit/check.py
python3 -m pip install -r requirements-audit.txt
python3 -IB audit/check.py --intervals
~~~

The [table audit](audit/README.md) covers 1,340 printed positions across 23 tables with interval replay enabled. It distinguishes values recomputed from aggregates, intervals replayed from saved draws and historical transcriptions. The V30 update retains the core checks and adds 48 checks for the five-point comparisons in Tables 7 and 8. The [readout audit](audit/README.md#tables-7-and-8-in-v30) includes optional paired resampling for users with the aligned private scores. The audit exposes rounding and denominator discrepancies in the historical results. It cannot certify the historical checkpoints. The [scoring rules](audit/scoring_rules/README.md) include diagnostic categories for invalid outputs.

## 2. Verify the fixed splits

Place the companion dataset repository beside this checkout. Set DATA to the directory containing `data/full.csv`, `data/lite.csv` and `data/test.csv`. Preserve the CSVs as downloaded.

~~~sh
DATA=../HuggingFace-STORM
python3 -B prepare.py "$DATA"
~~~

Expected totals are 527,520 for Full, 123,179 for Lite and 80,382 for Test. Lite is a subset of Full. Both sets of training keys are disjoint from the test keys within each collection. The six controlled experiments use Lite only. `splits.json` pins the CSV byte digests and collection counts.

### Build a private local index

Create `private/index.csv` with one row for each local item. This example uses fictitious filenames and targets.

~~~csv
dataset,image_path,fine_label
UTK,faces/example.jpg,31
SPAQ,photos/sample.jpg,3
~~~

- Use the collection keys in `splits.json`, including `Morph`, `Eyepacs` and `HistoricalColor`. Paths may be absolute or relative to the private CSV. If you renamed a file, add an `original_basename` column with the original name and extension. `prepare.item_key` normalizes to Unicode NFC, applies case folding and hashes a version string, dataset name and basename separated by zero bytes.
- Use integer fine IDs from `metadata/levels.json` in the dataset repository. Keep ages in years except for Adience. For SPAQ, ChallengeDB, KonIQ, AVA and TAD66K you may instead leave the fine label blank and supply a `mos` column with the original mean opinion score. Inner cut points in `edges.json` belong to the lower grade. For Aesthetic, a space-separated `votes` field with 1–5 votes gives the recorded minimum vote minus one. A supplied fine label takes precedence.
- The published quality boundaries use full-collection extrema. TAD66K has different training and test boundaries. Keep the benchmark references fixed when reproducing the main comparison. Source versions and numerical precision can affect a derived label. A successful key match does not independently verify an individual target.
- Extra rows from the same source are ignored. Missing files, unknown datasets, repeated matched keys and out-of-range labels stop the join. Verify that local files and labels correspond to the expected source versions. No images, item-level targets, raw answers or checkpoints are included.

~~~sh
python3 -B prepare.py "$DATA" --index private/index.csv --cell coarse_mixed --out private/joint
python3 -B prepare.py "$DATA" --index private/index.csv --domain IQA --out private/IQA
python3 -B prepare.py "$DATA" --index private/index.csv --utk-only --out private/utk
~~~

The first command builds a 123,179-item training file and the fixed test file. The second selects only the quality domain. The last requires just the 2,410 UTK test records. Use `--test-only` to skip training rows for other evaluations. Use a fresh directory for every build. Generated manifests contain private paths and targets. Never commit them.

## 3. Controlled training and inference

Use an isolated CUDA environment. The [training dependencies](requirements-train.txt) reflect archived environment records. Install a PyTorch build for your accelerator first. The original training used two GPUs per model, a single node, FSDP, BF16 compute, FP32 optimizer state, a global batch of 256 (2 × 4 × 32), AdamW at 5e-6, weight decay 0.01 and one cosine schedule without warmup. Each run starts from a fresh copy of Qwen2.5-VL-3B-Instruct. Use the same local model snapshot for every condition. The seed is 42. Only assistant answer tokens including the end token contribute to training loss.

~~~sh
BASE=private/Qwen2.5-VL-3B-Instruct
torchrun --standalone --nproc_per_node=2 train.py --model "$BASE" --data private/joint --out private/joint-run
python3 -B evaluate.py --model private/joint-run/final --data private/joint --out private/joint.jsonl
python3 -B score.py private/joint private/joint.jsonl
~~~

Training reads only the training records and their metadata. The test run uses the exported final model. Evaluation runs two interleaved shards sequentially on one GPU. It uses batches of eight, a per-image fallback on CUDA memory exhaustion, an image budget of 602,112 pixels and one greedy generation with up to 64 new tokens. Leave Python assertions enabled. Portable entry points replace the original host queue, device selection, paths and restart machinery. Use fresh output locations.

### Which comparison to run

| Question | Settings | Evaluation |
|---|---|---|
| Does reporting a group change the fine prediction? | Run `direct_numeric`, `coarse_numeric`, `direct_text`, `coarse_text`, `direct_mixed` and `coarse_mixed` separately. Change `--cell` and output paths at preparation time. | All 14 collections, 80,382 images. Each run has 482 updates. |
| Does sharing one set of weights help? | Compare joint `coarse_mixed` against four separate preparations with `--domain FAE`, `IAA`, `IQA` and `DR`. Train and evaluate each once. | 13 collections, 80,250 images. HistoricalColor has no expert. Each expert restarts its own optimizer schedule. |

The four training sets contain 41,937, 38,607, 9,836 and 32,799 records, respectively. Together they use the same examples as joint training. Update counts are 164, 151, 39 and 129. A dataset determines the expert before scoring. To compute differences, supply the second run or the four disjoint expert files after `--against`.

~~~sh
python3 -B score.py private/direct_numeric private/direct_numeric.jsonl --against private/coarse_numeric.jsonl
python3 -B score.py private/joint private/joint.jsonl --domain-comparison --against private/FAE.jsonl private/IAA.jsonl private/IQA.jsonl private/DR.jsonl
~~~

The command reports **second minus first** in percentage points for accuracy. Reverse the latter sign to read a joint advantage. Invalid fine answers count as errors. Single-system MAE uses valid predictions and paired MAE uses jointly valid records. MAE stays in each collection's own units. Micro accuracy weights images equally. Macro accuracy weights collections equally. The scorer requires the exact set of keys for the requested scope. Group consistency is scored separately. Both structures see the coarse menu. A requested group is returned together with the fine answer in one generation.

## 4. Frozen UTK controls

Use a separate environment with [age dependencies](requirements-age.txt). Use the original base weights. Expose one GPU per process. This experiment uses 12,544 pixels and a limit of 12 new tokens per call. Standard menus use one-based IDs at 8, 16, 32, 64 and 116 levels. The recursive method builds each next menu from the selected branch. The matched condition holds both menus and input token counts fixed while changing the requested output.

~~~sh
python3 -B run_age.py --data private/utk --weights "$BASE" --out private/options.jsonl
python3 -B run_age.py --data private/utk --weights "$BASE" --matched --out private/matched.jsonl
python3 -B run_age.py --summarize private/matched.jsonl
~~~

The default uses one shard. For multiple processes pass the same `--shards N` and a different `--rank 0` through `N-1`, GPU and output path per process. Summarize all files for a condition together and verify n = 2,410. The reported standard evaluation used 12 shards. The matched experiment used three with randomized blocks of 24 orders. Timing begins before image read and ends after synchronization. Latencies depend on hardware and scheduling. The standard and matched prompts differ. Their effects cannot be attributed to answer length alone.

## Scope, access and privacy

This redistribution focuses on the controlled 3B experiments and the numerical audit. It does not reproduce all historical model runs. The 7B checks, frozen scalar-age baseline, wording experiment and specialist comparisons are covered at the aggregate level. Obtain all weights and source data separately under their respective terms. The aggregate files include small class counts. Split keys are deterministic and can be linked by holders of candidate filenames. Keep local indexes, model outputs and checkpoints outside version control. Do not use these research results for medical decisions or identifying individuals.

The portable code was tested on CPU with synthetic records, protocol round trips, split integrity checks and the archived numerical summaries. The exported GPU entry points have not undergone a fresh end-to-end training run. See the audit documentation for the limits of each result.
