# STORM

**Benchmarking Multimodal Large Language Models for Visual Ordinal Regression**

Use Python 3.10+ with assertions enabled. Run the CPU checks from this directory.

```sh
python3 -B test_release.py
python3 -m pip install numpy Pillow
python3 -B test_workflows.py
```

The second suite generates its own inputs. The [historical audit](audit/README.md) has its own table numbering, earlier baseline comparisons and a five-point grid diagnostic. Its results do not verify the current Full or two-view comparisons.

## Private inputs

The public ORD examples illustrate the format. Supply your own authorized images, labels and split membership. Keep records, scores and weights outside the checkout. Keys can be recomputed from known filenames.

* Membership CSV header `split,dataset,original_basename`. Use rows such as `full,AVA,example.png` in original order within each split. Repeat each Lite item in Full. Split names are lowercase.
* Index CSV header `dataset,image_path,fine_label`. Use one row per image, e.g. `AVA,images/example.png,2`. Paths are absolute or relative to the CSV. Add `original_basename` for renamed files. See [dataset names](splits.json) and [labels](protocol.py). Use years for CACD, Morph and UTK. An empty label can use `mos` for sources in [edges.json](edges.json) or space-separated `votes` for Aesthetic (minimum minus one). Interior cut points belong to the lower grade.

```sh
P=../private
python3 local_splits.py "$P/membership.csv" "$P/keys"
python3 prepare.py "$P/keys" --local --index "$P/index.csv" --out "$P/lite"
python3 prepare.py "$P/keys" --local --index "$P/index.csv" --out "$P/full" --split full
```

Local manifests use `data/{full,lite,test}.csv` with `position,dataset,item_key`, one-based positions and LF endings. Local mode checks the generated metadata. Omit `--local` for strict checks against the original digests in this repository. Key matches do not verify content or labels.

## Joint models and domain experts

Use [training dependencies](requirements-train.txt), a local Qwen2.5-VL-3B-Instruct directory in `BASE` and one host. Training requires benchmark sizes. Both Joint runs start from the base and use one pass with global batch 256. Use fresh output paths.

```sh
torchrun --standalone --nproc_per_node=2 train.py --model "$BASE" --data "$P/lite" --out "$P/lite-run"
torchrun --standalone --nproc_per_node=6 train.py --model "$BASE" --data "$P/full" --out "$P/full-run"
for run in lite full; do
  python3 evaluate.py --model "$P/$run-run/final" --data "$P/$run" --out "$P/$run.jsonl"
done
python3 score.py "$P/lite" "$P/lite.jsonl" --against "$P/full.jsonl" --intervals --exclude-training "$P/full"
```

* Table 2 uses matched Joint runs for averages. The marked HCI cells are historical references. The scorer uses actual HistoricalColor predictions, including in the 11-collection classification mean. Exact ages enter 14-collection micro and macro accuracy.
* Table 3 uses Lite with each combination of direct/coarse and numeric/text/mixed, e.g. `--cell coarse_mixed`. Table 4 uses four separate Lite runs with `--domain FAE`, `IAA`, `IQA` or `DR`. Compare the Joint output to those files via `--domain-comparison --against FILE1 FILE2 FILE3 FILE4`. This excludes HCI and computes experts minus Joint on 80,250 images. Negate and reverse interval endpoints for Joint minus experts.
* Accuracy counts invalid answers as misses. Paired MAE uses common valid images in each dataset's units. Differences are second minus first. Optional intervals use 2,000 paired image draws per dataset. Optional exclusion adds a separate comparison after removing the union of byte and size-plus-RGB matches on both sides. Supply Lite for the Lite-only comparisons.

## Separate MOS scoring model

Tables 7 and 8 use one scoring model initialized from an independent direct numeric Lite run. Repeat the Lite workflow with `--cell direct_numeric` and fresh directories. Set `DIRECT` to its final model.

```sh
python3 continuation.py "$P/keys" "$P/draws.csv" "$P/scoring" --local
torchrun --standalone --nproc_per_node=6 train.py --model "$DIRECT" --data "$P/scoring" --out "$P/scoring-run"
python3 views.py "$P/lite" "$P/storm.csv" --storm "$P/scoring-run/final"
# In the independent Q-Align environment with your own trusted adapter on PYTHONPATH
python3 views.py "$P/lite" "$P/qalign.csv" --qalign my_adapter:score
python3 ratings.py "$P/reference.csv" "$P/storm.csv" "$P/qalign.csv"
```

* Supply a preselected ordered `draws.csv` with index columns plus `mos,votes`. Each of 512 blocks contains 192 distinct non-Lite Full AVA entries, 24 SPAQ, 8 ChallengeDB, 8 TAD66K and 24 other Lite draws. Supply ten AVA vote counts from low to high, separated by spaces. Supply training MOS for the other three rating sources. The caller handles selection, eligibility and content screening. [Continuation](continuation.py) validates membership, quotas and source ranges. The hard label and projected distribution each contribute half at the first digit. EOS stays hard.
* STORM uses the conditional expectation over digits 0–4. In the official [Q-Align](https://github.com/Q-Future/Q-Align) environment, provide a callable `score(dataset, rgb_image)` returning the native scalar in [0,1] from the appropriate aesthetic or quality model. Alternatively supply `dataset,item_key,qalign,qalign_mirror` directly. Mirror after RGB decoding and before preprocessing. The two-view result averages scalar outputs equally.
* Reference CSV header `dataset,item_key,mos,main,rgb_match`. Include all six test collections. Mark primary rows with 1 for the AVA official test intersection, all TAD66K and Aesthetic, and IQA rows absent from the published IQA training list. Mark size-plus-RGB matches to Lite or added AVA training images with 1. Other flags are 0. Supply verified flags locally. Use `--local` on ratings for other sizes. The code joins exact keys and recomputes tied ranks per paired draw. Differences are STORM minus Q-Align. Unlisted images may still have been seen.

## Frozen age controls

Prepare with `--utk-only`. In the [age environment](requirements-age.txt), use `python3 run_age.py --data "$P/utk" --weights "$BASE" --out "$P/age.jsonl"`. Add `--matched` with a fresh path for matched prompts. Summarize via `python3 run_age.py --summarize "$P/age.jsonl"`.

CPU tests cover synthetic records and schedule arithmetic. GPU runs require local weights and data. Host-specific restarts, specialist training pipelines and legacy Q-Align runtime patches are outside this release.
