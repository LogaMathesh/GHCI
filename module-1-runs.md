# Module 1: Runs (loader, model connection, cache, scoring)

Read `00-shared-contract.md` first.

## What this module is, and why
It is the foundation. It loads benchmark questions, asks a model, reads the model's answer, and marks it right or wrong. Every other module depends on it, and the hardest risk in the whole project lives here: reading the final answer out of a model's free-form reply. If this is wrong, every score is wrong.

**Arun's view when it works:** he runs one command pointing at his model and sees `Original score: [__]%` plus how many answers could not be read.

## Build these
1. `sources/gsm8k.py`: load the GSM8K test split with Hugging Face `datasets` (`gsm8k`, config `main`). The raw answer is a worked solution ending in `#### <number>`. Take the number after `####`, remove commas, and store it as `answer`. Write `data/items.jsonl` for the first N questions (default 50). Item ids: `gsm8k-test-<index>`.
2. `runner/adapter.py`: `ask(address, model, prompt, key, temperature)` using the `openai` client with `base_url=address`. Default temperature 0. Handle timeouts and retry up to 3 times with a short back-off. Return the text only.
3. `runner/cache.py`: save every reply on disk, keyed by a sha256 of `(model, prompt, temperature, run)`. Same key returns the saved reply with no model call. **The run number must be part of the key**, otherwise repeats would be identical.
4. `runner/run.py`: command line `python -m twisttest.runner.run --items data/items.jsonl [--variants data/validated.jsonl] --address ... --model ... --runs 3 --out runs/records.jsonl`. For each item (kind `original`) and, if given, each variant with status `passed` (kind `twisted`), call `ask`, extract, score, and append a record. Must be resumable: skip records already in the output. Print progress and a final summary.
5. `prompts/gsm8k_v1.txt`: one fixed prompt. Default: ask for step-by-step reasoning and to finish with a final line `Answer: <number>`.
6. `scoring/extract.py`: `extract(text)` returns the final number as an ASCII string or `None`. Order: (a) the number on the last `Answer:` line; (b) else the last number in the text. Handle: commas (`1,200`), `$`, `%`, trailing periods, units after the number, Arabic-Indic digits (`٣١` becomes `31`), `31.0` equals `31`. Return `None` if there is no number. `is_correct(extracted, answer)` compares numerically and returns `None` when `extracted` is `None`.

The runner also accepts `--answer-mode exact` for custom text-label or short
text-answer datasets. It extracts the last `Answer:` or `Label:` line and
compares normalized text; the default `numeric` mode preserves GSM8K behavior.
`twisttest.run_all` passes this option through and records it in the manifest.

## Defaults chosen (change before building if you disagree)
50 questions; temperature 0; fixed-final-line prompt; an unreadable answer is `correct: null` and counted separately, never as wrong.

## Do not build
Twists, validation, statistics, reports, UI.

## Tests (required)
- At least 30 extractor cases: plain answers, commas, currency, percentages, decimals, Arabic-Indic digits, text with several numbers, no number, answers with units.
- Cache returns the same reply without calling the model; a different run number does not hit the cache.
- Resuming a run does not duplicate records.
- Use a stub `ask`; no network.

## Done when
You run 50 questions against a model, open `records.jsonl`, and agree with every right/wrong/null mark you read. The summary prints the score and the unreadable count.

## Prompt to give your coding assistant
> You are building Module 1 (Runs) of a project called Twist Test. Read `00-shared-contract.md` and follow its file formats, function signatures and rules exactly. Build the GSM8K loader, the OpenAI-compatible model adapter, the on-disk cache (run number inside the key), the resumable runner that writes `records.jsonl`, and the answer extractor and scorer, as specified in this brief. Do not build twists, validation, statistics or reports. Write at least 30 extractor tests plus cache and resume tests, using a stub model with no network. Treat answer extraction as the highest-risk part: when in doubt, return `None` rather than guess. When finished, give a short README with the exact commands to run it.
