# STORM V30 · Offline checks for the revised results

The 1,292 core positions retain the V27 reference files and their original line numbers. V30 adds the lower panels of Tables 7 and 8. The standard check covers 1,246 positions. Enabling interval replay brings the total to 1,340.

This package checks selected quantitative entries across all 23 numbered tables. It separates original score transcriptions, count and metric checks, and interval checks. It includes the scoring rules used for the six 3B training conditions. The inputs are grouped counts, aggregate errors, sums of products and bootstrap summaries. The scripts run locally without a GPU, credentials or an internet connection.

## Run the checks

Run these commands inside the audit subdirectory. Use Python 3.10 or newer. The following commands require only the Python standard library.

~~~sh
python3 -IB check.py
python3 -IB supplement.py
python3 -IB tables.py > results.md
python3 -IB tables.py --json > results.json
~~~

With NumPy 1.26 or newer installed, also run

~~~sh
python3 -IB check.py --intervals
python3 -IB intervals.py > intervals.md
python3 -IB intervals.py --redraw > fresh.md
~~~

The original core check covers **619 entries in 14 tables** and **579 entries in nine other tables**. The latter include 374 historical transcriptions, 177 counts and point estimates, and 28 endpoint checks against stored bounds. It also cross-checks the 84 dataset-by-condition groups, verifies 201 minority-class margins and runs eight tests of the scoring module. The interval option recomputes **94 additional endpoints** for 47 paired intervals from saved replicate aggregates. The core checks account for 1,292 positions with interval replay. Repeated entries are counted at each printed position. Each comparison uses the precision of its source table. Counts without decimal places must agree exactly. Run the default replay before exploring fresh draws.

The scoring command accepts one JSON object per line. For instance, this synthetic record has a correct fine label and an inconsistent group.

~~~sh
echo '{"raw":"late | nineteen forties","target":1}' | python3 -IB scoring_rules/scoring.py HistoricalColor coarse_text
~~~

See [the scoring guide](scoring_rules/README.md) for the full menus, field parsing, synthetic failure cases and the separate UTK diagnostic.

## What is checked

| V27 table | Calculation and scope |
|---|---|
| 3, C3 | Six models on one fixed set of 80,382 test images. Micro accuracy weights images equally. Macro accuracy weights datasets equally. Recall averages supported classes first and datasets second. The interaction subtracts two group-first minus direct differences using unrounded estimates. |
| C4 | Validity partitions within each format and transitions between numeric and combined answers. A prefix check on UTK is a separate diagnostic. It leaves official scoring unchanged. |
| C5 | Within each of nine training sources the threshold is the median of **positive** training frequencies. An included class has positive training count strictly below that threshold and nonzero test support. This yields 67 classes and 10,424 images. |
| 4, E1 | Joint minus domain-model accuracy on 80,250 images. The domain comparator uses four separately fitted models. HCI has no corresponding expert. The E1 errors use the intersection of valid predictions. |
| 5 | Frozen 3B with numeric menus at five granularities. The second panel uses 116 options and also includes the direct age control. Timing and token aggregates describe the original runs. Blank scalar output and timing fields are unavailable. |
| B1 | Frozen 3B with equal input token counts within each comparison. The time difference uses totals in nanoseconds before rounding. These are distinct prompts and runs from Table 5. |
| 6 | Each model's valid-prediction MAE comes from its own error histogram. UTK uses years. Other rows use grade steps. Both specialists used UTK training images. The joint model had no UTK training images. |
| 7, 8 | SRCC uses centered midranks and PLCC uses centered raw values. Each dataset and scope is processed separately. The AVA common-test row has 1,974 images. The full AVA row includes 23,576 images listed for Q-Align training. An unlisted IQA image has no match in the checked training list. Other exposure may exist. |
| 9 | Three sets of grade names on the same 4,472 images with a frozen model. Changed predictions include transitions between two wrong grades. This is separate from the fine-tuned runs. |
| A3 | Unordered image pairs with unequal opinion scores. Ties use equal grades after removing equal-score pairs. The Aesthetic reference uses the lowest vote, so it can reverse the order given by the mean. |
| D1 | Fine answers from the two frozen backbones. Error counts separate one out-of-range value, several distinct matched values and no match. These runs differ in hardware and software. |

For accuracy, invalid answers count as errors. MAE uses the documented valid denominator. In six-condition results, `coarse` means two fields in one generation. Online recursive division appears separately in Table 5. The joint model in Tables 4 and 6–8 is the combined two-field 3B condition. The fixed 14-dataset test set contains 74,090 within-source images, 6,160 transfer images in represented domains and 132 HCI images.

## Data and methods

* `tables.py` computes point estimates without reading the expected results. The six bits in `correct_patterns.csv` run from the most significant to the least significant in the order direct numeric, group-first numeric, direct text, group-first text, direct combined, group-first combined. Zero counts are retained. `labels.csv` holds the training and test supports and the corresponding correct counts. `split.csv` gives Lite training sizes.
* `validity.csv`, `valid_pairs.csv` and `numeric_pairs.csv` describe field validity. The paired correctness totals in `domain_pairs.csv` and `minority_pairs.csv` preserve which side alone was right. `base_errors.csv` partitions frozen-model errors.
* `errors.csv` reserves −1 for invalid answers. `domain_error.csv` gives common-valid error totals. `age.csv` and `matched.csv` contain totals for distinct UTK experiments. Some integer sums were recovered from full-precision means and their denominators. Replaying these data does not measure hardware speed.
* `products.csv` stores the sums of squares and cross-products of centered scores and doubled centered midranks. For each correlation the script divides the cross-product sum by the geometric mean of the squared sums. `grades.csv` includes grade frequencies, tied opinion-score counts and the recorded reversal count. Individual ranks, reversals and image matches cannot be reconstructed from these summaries.
* `menu_counts.csv` counts observed tuples of dataset, reference and three menu predictions. The code cross-checks the resulting margins against `iqa_confusion.csv` and `iqa_switches.csv`. The order of grade IDs is 0 to 4. A uses bad, poor, fair, good, excellent. B substitutes terrible and outstanding for the endpoints. C uses very poor, below average, average, above average, very good.
* `reference.csv` contains rounded values extracted separately from the frozen V27 clean source. The first column gives the source line. The record index for a point estimate starts at zero in its output panel. For intervals, field 0 is the lower endpoint and 1 is the upper endpoint. The code checks this file only after computing the estimates. File integrity is checked against `SHA256SUMS`.

## Nine additional tables

Run *supplement.py* to display all conditional rounding exceptions. Its checks also run as part of *check.py*. The supplementary reference contains the numbers as printed in V27 with file-relative line numbers. For Table 2 the file is storm-v27-historical.tex. All other line numbers use storm-v27-clean.tex. The underlying manuscript files are held separately by the authors.

| Tables | Entries | Calculation and evidence |
|---|---:|---|
| 1, C1, C2 | 102 | Source inventory, training and test sizes, and totals. An unused training split is represented by zero. Inventory values in counts.csv come from the submission. Full, Lite and Test come from the archived manifest audit. |
| 2, B2 | 374 | Check the V27 numbers against original.csv, transcribed from the submitted source. B2 includes 50 dataset values. The shared 3B Lite values also have to agree with Table 2. |
| A1 | 42 | Fixed predictions on 14,076 images. Recompute each accuracy difference from gained and lost hits, and each MAE from summed absolute errors. |
| A2 | 24 | Vote rules for the same joint and domain predictions. Use the four paired correctness counts per rule. The integer-only subset excludes 45 half-level medians. |
| B3 | 9 | Frozen 7B on 2,410 faces with 116 numeric options. The two-field result uses a diagnostic whitespace parser. Official comma validity remains zero. |
| E2 | 28 | Each model uses its own valid denominator for its MAE. The paired difference uses the joint and domain error sums on common-valid images in domain_error.csv. |

A1, A2 and E2 include 28 interval endpoints. These are checked against the full-precision interval summaries. Replicate draws for these three tables are not included. A2 and E2 convert domain minus joint to joint minus domain by negating and reversing the endpoints. A1 and A2 report differences in percentage points. Some error sums were recovered from full-precision means after verifying that the product with the valid count was within 0.0000001 of an integer.

Table 2 compares each printed per-dataset score to a grid with the stated test count. A score passes if some integer divided by that count is within 0.0005, including exact ties. The MAE check assumes integer absolute errors and the full test denominator. A mismatch diagnoses the assumptions. It cannot establish the historical scoring procedure or justify replacing any reported value. D1 uses separate frozen-model evaluations. The retinal check compares the new count to a range compatible with the rounded historical scores. No historical answer enters the new paired comparisons.

## Paired uncertainty

The default replay uses saved replicate aggregates. Percentile endpoints use the 2.5th and 97.5th percentiles with linear interpolation. The resampling unit is the image within each specified stratum. The intervals describe sampling variability for the fitted models and fixed training runs. They do not account for variation between training seeds, repeated identities or multiple comparisons.

| Table | Replicates and input |
|---|---|
| 3 | 20,000 paired draws per dataset in `counts.npz`. Each row contains six correct counts. All six configurations share each resample. |
| C5 | 20,000 draws within minority classes. `minority.npz` contains derived replicate statistics in percentage points for class-then-dataset recall and pooled accuracy. |
| 4, E1 | 2,000 draws per dataset. `domains.npz` was regenerated locally from the original paired counts and checked against the archived interval endpoints. The stored counts use domain minus joint. The reported sign is reversed before taking quantiles. |
| 9 | 2,000 draws within each dataset. `menu_draws.csv` contains pooled switch counts, net correct counts and changes in summed absolute error. The three statistics in a contrast share draws. The two contrasts use successive draws. |
| B1 | 20,000 draws for each menu size. `timing.npz` contains the resampled sums of the paired timing differences in nanoseconds. The individual timing pairs remain private. |

The optional `--redraw` mode regenerates bootstrap samples from grouped counts for Tables 3, 4, 9, C5 and E1. It uses PCG64 with seed 42 and the ordering in `intervals.py`. B1 always uses the saved sums. The same seed can yield different multinomial samples across environments. On the verification machine, fresh draws shifted an endpoint by at most 0.022 percentage points for Table 3 and 0.112 percentage points for Table 9. Use the saved replicates for exact comparisons with the printed intervals.

## Scope and provenance

The core reference is the V27 clean TeX with SHA-256 `1fe0adea09d9ae1742d523c06f31f8c4fcdc68eb4b54b443e07c1d9eb1e74d7e`. The separate Table 2 source has SHA-256 `84c58e381f1a664781579f4e991f7cd6340bd90d93a64880a2cc6d267f1c5b79`. Historical checks establish agreement with the submitted numbers. The package cannot reproduce the original inference runs, establish checkpoint identity or recover the historical denominators. The two unreported fields for direct age in Table 5 remain blank.

This audit subdirectory contains no photographs, file identifiers for individual images, raw model answers, split manifests, weights or training runs. It includes small aggregate class counts and synthetic scoring examples. The repository root provides entry points for the controlled 3B runs. Historical model reconstruction and full specialist pipelines are outside this audit. Access to source images remains subject to the respective dataset terms.

## Tables 7 and 8 in V30

The two lower panels add **48 printed entries** across six comparison sets. Each row contains two Q-Align correlations on the five-point grid, two differences from Joint 3B and four confidence limits. The upper panels retain the original continuous scores. The clean TeX used to extract the lower panels has SHA-256 `1dff20e8f872ab8d1bff2a2dfd101ef4ba2f5e0f06b25a66e25e5e40a71fc3ef`.

Run `python3 -IB grid.py` inside this directory to check these entries alone. The standard check also invokes this module.

| Dataset | Scope in the files | Images | Inclusion rule |
|---|---|---:|---|
| AVA | common | 1,974 | Intersection with the published Q-Align AVA test list |
| TAD66K | full | 14,076 | Full benchmark test split |
| Aesthetic | full | 1,370 | Full benchmark test split |
| SPAQ | unlisted | 459 | Absent from the published IQA training list |
| ChallengeDB | unlisted | 233 | All test images were absent from that list |
| KonIQ | unlisted | 593 | Absent from the published IQA training list |

An unlisted filename gives limited evidence about training exposure. The published aesthetic fine-tuning recipe lists AVA only. Cross-dataset image overlap with TAD66K and Aesthetic remains unverified.

* The grid rounds a continuous score in [0, 1] to 0, 0.25, 0.5, 0.75 or 1. Exact half steps go up. This sensitivity check changes the score resolution. The most likely class cannot be recovered from a weighted mean.
* Each comparison uses the same images and original mean opinion scores (MOS). SRCC uses average ranks for ties. PLCC uses the raw scores without fitting a mapping. Differences are five-point Q-Align minus Joint 3B, calculated before rounding.
* `data/grid_products.csv` stores centered sums of squares and products for MOS and the rounded scores. Rank columns use doubled midranks. `data/products.csv` supplies the companion continuous and Joint 3B quantities. For each correlation, divide the cross-product by the geometric mean of the sums of squares.
* `data/grid_intervals.csv` contains four order statistics per difference. For 2,000 sorted draws, zero-based positions 49 and 50 bracket the lower percentile. Positions 1949 and 1950 bracket the upper percentile. Linear interpolation gives the two reported limits. These aggregate checks cannot verify the image joins or regenerate the draws. `grid_reference.csv` supplies the printed values for the final comparison.

### Optional paired resampling with private scores

If you have the original aligned scores, keep them outside the repository. Run `python3 -IB grid.py --scores /path/to/private.csv` with NumPy 1.26 or later. Use a CSV with exactly the header `dataset,scope,mos,qalign,joint`. Supply one aligned row per included image with the names and scopes above. Use full precision, the continuous Q-Align score and the integer Joint 3B grade from 0 through 4. The script checks group sizes and point estimates. The caller is responsible for matching image identifiers and filtering the training list before discarding identifiers.

Within each set the script resets PCG64 to seed 42, draws 2,000 paired image samples with replacement, recomputes ranks within each draw and evaluates all three readouts together. It prints differences for all three comparisons and checks the five-point versus Joint 3B limits. A constant score vector stops this replay. All original draws were defined. Exact replay depends on the original within-set order and score precision. The released aggregates do not include individual scores or image identifiers.
