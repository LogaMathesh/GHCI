# Module 3: Checks (are the twisted questions fair?)

Read `00-shared-contract.md` first.

## What this module is, and why
A twisted question can be broken: a paraphrase might turn "gives away 5" into "receives 5". Then the model's wrong answer is our fault, not the model's. This module decides which variants can be trusted. It is what makes the final report believable, so it is the module not to skip.

**Arun's view:** the report says `[__] kept, [__] rejected, [__] flagged, flaw rate [__]%`, and he can open the rejected list and see why.

## Build these
1. `checks/rules.py`: `rule_check(item, variant) -> (ok: bool, reason: str)`. For variants whose `answer_changed` is false: normalise both questions (Arabic-Indic digits to ASCII, English number words to digits) and require the **same multiset of numbers**, and `variant.answer == item.answer`. For `answer_changed` true, skip the number check and only confirm an answer exists.
2. `checks/judge.py`: a meaning judge. Given the original and the variant, ask a validator model "Do these two questions ask the same thing, with the same assumptions and the same answer? Reply YES or NO." Return a bool.
3. `checks/solver.py`: the second-model solver. The validator model solves the original and the variant. Rule: if it solves the original correctly but the variant incorrectly, mark the variant `flagged`. If it fails the original, return `unverified` (it gives no information). Use `ask` and `extract`/`is_correct` from Module 1; until that lands, use a stub with the same signatures.
4. `checks/validate.py`: `python -m twisttest.checks.validate --items data/items.jsonl --variants data/variants.jsonl --validator-address ... --validator-model ... --model-under-test <name> --out data/validated.jsonl`. Status logic: rule check fails gives `rejected`; solver or judge objects gives `flagged`; solver could not verify gives `unverified`; otherwise `passed`. Put the reason in `validator_notes`. **Refuse to run if the validator model name equals the model under test.** Cache validator replies so reruns are free. Safe-family variants may skip the model checks (rule check only), controlled by a flag.
5. `runs/validator_summary.json`: counts per status per twist, the validator's own accuracy on the original questions, and the validator model name.
6. `checks/handcheck.py`: a command line tool that samples 30 variants (seeded, spread across twists), shows original, variant and expected answer, and asks `ok`, `flawed` or `skip`. Append to `runs/handcheck.jsonl` (`variant_id`, `verdict`, `note`). When done, print the flaw rate overall and per twist.

## Do not build
Twist generation, scoring of the model under test, statistics, reports.

## Tests (required)
- `rule_check` accepts `arabic_digits` and `digits_as_words` variants of the same question, and rejects one with a changed number.
- Status logic with a stub validator for each branch (passed, flagged, rejected, unverified).
- The tool refuses when validator equals model under test.
- Hand-check sampling is seeded and writes valid lines.

## Done when
You run `validate` on a sample variants file and get a `validated.jsonl` plus a summary, and `handcheck` runs end to end on a few items.

## Prompt to give your coding assistant
> You are building Module 3 (Checks) of a project called Twist Test. Read `00-shared-contract.md` and follow its file formats exactly. Build the rule checker (number multiset and answer preserved, with number-word and Arabic digit normalisation), the meaning judge, the second-model solver, the `validate` command producing `validated.jsonl` and `validator_summary.json`, and the interactive hand-check tool. The validator model must never be the model under test, and unverifiable cases are `unverified`, never silently `passed`. Use stubs for the model call until Module 1's `ask` and `extract` exist. Write tests for each status branch. When finished, give a short README with the exact commands.
