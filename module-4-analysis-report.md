# Module 4: Analysis and report (what Arun sees)

Read `00-shared-contract.md` first.

## What this module is, and why
It turns the saved records into conclusions: how much the score dropped, which answers flipped, and whether the drop is real or just luck. Then it builds the report. This is the product's face, and the place where honest statistics matter most.

**Arun's view:** one page with the original score, the twisted score, the drop with a range, the flip counts, a "real or luck" verdict, the noise floor, five before-and-after examples, and the quality of the checks.

## Build these
1. `analysis/stats.py`: read `runs/records.jsonl` and `data/validated.jsonl`. Pair each original record with its twisted record by `item_id` and `run`, for every `(twist, strength)`. Only use variants with status `passed`. Then compute:
   - accuracy for original and twisted, each with a Wilson 95% interval (`statsmodels.stats.proportion.proportion_confint`);
   - the drop in percentage points;
   - the flip table: right to right, right to wrong, wrong to right, wrong to wrong;
   - the exact McNemar p-value (`statsmodels.stats.contingency_tables.mcnemar`, `exact=True`) on the two flip counts;
   - a Holm adjustment across all tested twists (`statsmodels.stats.multitest.multipletests`), reported next to the raw p-value.
   **Exclude any pair where either side has `correct` null, and report how many pairs were excluded.**
2. Noise floor: accuracy per run on original questions only, then the spread (standard deviation, or range if fewer than 3 runs) across runs. Mark any twist whose drop is smaller than the noise floor as "inside the noise".
3. Controls: report control twists separately. A drop on a control is highlighted as the strongest finding.
4. `analysis/failures.py`: pick five right-to-wrong examples (seeded, spread across twists) with the original question, the variant, and both model outputs.
5. `report/build.py`: write `runs/report.json` (all numbers) and a single self-contained `runs/report.html`. Sections: claim vs reproduced vs twisted (the claimed score is an optional input, show a dash if absent); per-twist table (drop, interval, flips, p, adjusted p, inside noise?); controls; noise floor; five examples side by side; validator quality (read `validator_summary.json` and `handcheck.jsonl`, show a dash if absent); run details (read `run_manifest.json`: model, settings, seed, date, rerun command); a limitations section.
6. `tools/make_sample_records.py`: generate a realistic fake `records.jsonl` and `validated.jsonl` for testing, so this module never has to wait for the others.

## Wording rules
Use "robustness gap under our tests". Never "false claim" or "the lab lied". Every number comes from code. Never put an unreadable answer in the wrong column.

## Do not build
Model calls, twist generation, validation, a web UI.

## Tests (required)
- McNemar on known counts gives the known p-value; the drop and flip counts are right on a hand-built tiny dataset.
- Pairs with a null on either side are excluded and counted.
- A drop smaller than the noise floor is labelled "inside the noise".
- The report builds from the sample data and from a nearly empty input without crashing.

## Done when
`report.html` opens in a browser from the sample data, and every number in it can be traced to a line in the JSON.

## Prompt to give your coding assistant
> You are building Module 4 (Analysis and report) of a project called Twist Test. Read `00-shared-contract.md` and follow its file formats exactly. Build the statistics (paired accuracy with Wilson intervals, drop, flip table, exact McNemar, Holm adjustment, noise floor), the failure-example picker, and a single-file HTML report plus a JSON of all numbers, as specified in this brief. Pairs with an unreadable answer on either side must be excluded and counted, never treated as wrong. Also build a sample-data generator so you can develop and test without the other modules. Use the wording "robustness gap under our tests". Write the tests listed in this brief. When finished, give a short README with the exact commands.
