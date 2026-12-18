# Offline scoring for the 3B Lite six-cell experiment

This folder covers the fixed 14-dataset Qwen2.5-VL-3B Lite factorial experiment. The rules apply to the six cells listed below. Other historical runs, scalar age controls, recursive decoding and specialist models have separate protocols.

## Run locally

Use Python 3.9 or later from this directory. The module uses only the standard library. Tests passed on Python 3.9.6, 3.12.16 and 3.14.6. All example answers and test inputs are synthetic.

~~~sh
python3 -B -m unittest -v
shasum -a 256 -c SHA256SUMS

python3 -B scoring.py HistoricalColor coarse_text <<'END'
{"raw":"late | nineteen forties","target":1}
{"raw":"mid | nineteen fifties","target":2}
END

python3 -B scoring.py UTK direct_mixed --leading <<'END'
{"raw":"0 (infant (2-6))","target":17}
{"raw":"17 (seventeen)"}
END
~~~

Each input line is a JSON object with a string `raw` and an optional integer fine `target`. Each output line contains the scores in the same order. Omitting the target leaves correctness null. Supply valid fine IDs from the chosen dataset. Invalid input types, reference IDs and unknown dataset or cell keys raise errors.

In the first pair, the first answer has a correct fine label and a conflicting coarse label. The second has a correct fine label and an unrecognized coarse word. In the UTK pair, the nested parentheses yield `other_invalid` with a diagnostic prefix of zero. The second fine ID is valid and its correctness is unknown.

~~~python
from scoring import score, utk_leading, vocabulary

cuts, fine, coarse = vocabulary("UTK", "coarse_mixed")
assert cuts == (7, 24, 47, 116)
assert fine[25] == "25 (twenty-five)"
assert coarse[2] == "2 (adult)"
result = score("UTK", "coarse_mixed", "2 (adult) | 25 (twenty-five)", 21)
assert result["coarse_fine_consistent"] and not result["fine_correct"]
assert utk_leading("direct_numeric", "-5") == -5
~~~

## Supported menus

Use exact keys. The cell keys are `direct_numeric`, `direct_text`, `direct_mixed`, `coarse_numeric`, `coarse_text` and `coarse_mixed`. The two-field cells use a coarse field followed by an ASCII vertical bar and a fine field. Each coarse ID starts at zero within its dataset. The first inclusive upper bound covering the fine ID determines its group. The complete rendered menus are available from `vocabulary`.

| Dataset keys | Fine IDs | Inclusive upper bounds | Coarse names in order |
|---|---|---|---|
| AVA, TAD66K, Aesthetic | 0–4 | 1, 2, 4 | below average, average, above average |
| SPAQ, ChallengeDB, KonIQ | 0–4 | 1, 2, 4 | below fair, fair, above fair |
| Eyepacs, DeepDRiD, APTOS | 0–4 | 0, 2, 4 | normal, early, advanced |
| HistoricalColor (HCI) | 0–4 | 1, 2, 4 | early, mild, late |
| Adience | 0–7 | 1, 3, 5, 7 | baby, teenager, adult, elder |
| CACD | 14–62 | 24, 47, 62 | teenager, adult, elder |
| Morph | 16–77 | 24, 47, 77 | teenager, adult, elder |
| UTK | 1–116 | 7, 24, 47, 116 | baby, teenager, adult, elder |

## Formal scoring

1. A direct answer uses the entire string. A two-field answer must split into exactly two parts. A missing or extra separator invalidates both fields. Given two parts, each field is evaluated independently, even if its partner is empty.
2. Lowercase each field, strip boundary whitespace, remove trailing ASCII periods, replace ASCII hyphens with spaces and collapse whitespace. Apply the same normalization to the menu. Numeric cells match a decimal ID string, text cells an English name, and mixed cells the complete `ID (name)`. Matching uses the entire normalized field. The archived hyphen rule makes synthetic UTK numeric `-5` match ID 5. Numeric `+5` and `005` fail. This behavior is preserved.
3. A matched fine field is `valid`. Only a failed match can become `explicit_out_of_range`. For the expected number of fields, strip the fine field and apply Python `re.fullmatch` with `([+-]?\d+)(?:\s*\([^()]*\))?\.?` to the original stripped field. An integer outside the fine range qualifies. If the expression fails, CACD, Morph and UTK also check the normalized field against English age words for 0–150 inclusive. A recognized age outside the dataset range qualifies. This failure check applies across all three styles. All remaining failures are `other_invalid`. The aggregate columns for these failure classes are `explicit_outside_fine` and `other_invalid_fine`.
4. Fine correctness compares the parsed fine ID to the optional reference. Count invalid fine predictions as errors on the full denominator. Evaluate coarse correctness independently against the reference group. Consistency compares the predicted group to the group of the predicted fine ID only when both are valid. Missing consistency is null. Count conflicts as `joint_valid` minus `coarse_fine_consistent` in the aggregate table. All group metrics are inapplicable to direct answers.

## Separate UTK diagnostic

`utk_leading` applies only to UTK numeric and mixed cells. It reads the raw direct answer or the second field after exactly one separator and matches `^\s*([+-]?[0-9]+)(?=\s|\(|\Z)`. A prefix outside 1–116 triggers the diagnostic. No match returns `None`. This function never feeds a value into formal parsing or correctness. The `utk_diagnostic` rows in `archive_audit.json` contain cell, number with a prefix, number outside, overlap with formal outside, and additional outside counts. Direct mixed has 97 outside under this diagnostic, including 31 formal cases and 66 additional cases counted as other invalid in the official breakdown.

## Verification and limits

The read-only CPU replay used the archived `protocol.py` parser and a separate implementation of the `audit_cells.py` counting rules. It checked the recorded hashes of 168 prediction shards and the corresponding manifests, unique image keys per dataset, the ordered rank splits, targets, dataset and cell, and stored fine and coarse predictions. All 84 dataset-by-cell counts matched the archived reference for the nine metrics included here. Each cell covered the same 80,382 images.

| Check | Result |
|---|---:|
| Fine records across six cells | 482,292 |
| Valid fine / correct fine | 481,621 / 208,545 |
| Explicit outside / other invalid | 224 / 447 |
| Valid coarse / correct coarse across three paired cells | 241,146 / 171,489 |
| Jointly valid / consistent | 240,809 / 240,800 |

All 224 explicit cases came from UTK. Other invalid cases comprised 258 UTK and 189 HCI records. HCI text yielded 66/132 valid fine answers in direct mode and 9/132 in two-field mode. All nine jointly valid text answers conflicted. These totals pool repeated observations of the same images across cells.

The local checks exercise 3,792 rendered combinations, including inconsistent pairs, synthetic failures and the command line. They compare the complete vocabulary, age spelling and aggregate fingerprints with the server replay. Private per-image outputs are outside this bundle. Running the local tests verifies the menus and aggregate integrity and does not repeat the private record replay.

`aggregate_counts.csv` contains only counts, sorted by dataset and cell. Blank group fields denote direct cells. `archive_audit.json` records the original source fingerprints and the replay environment. To reproduce its three content digests, encode compact ASCII-escaped JSON with separators `(",", ":")` as UTF-8 without a trailing newline and compute SHA-256. Use the ordered count rows without the header, converting counts to integers and blanks to null. For the menus use ordered rows of dataset, cell, cuts, fine ID/name pairs and coarse ID/name pairs in ascending ID order. For ages use the ordered list of words from zero through 150. `test_scoring.py` implements all three checks. `SHA256SUMS` covers the local files as bytes.
