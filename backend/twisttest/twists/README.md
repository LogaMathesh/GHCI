# Module 2: Twists

Module 2 rewords GSM8K math questions without changing their answers. A model's score on the originals can then be compared with its score on the rewordings.

- Six rule-based twists (version 1) and eight Gemini rephrasing styles (outside version 1).
- The answer is always copied from the benchmark. No model writes or edits an answer.
- **No results are reportable yet**, because Module 3 (the checker) has not been built.

Status and test results below are as of 2026-12-07.

## Where it sits

Modules pass files to each other. Module 1 never calls Module 2, and nothing in Module 1's FastAPI app imports it.

```mermaid
flowchart TD
    A["Module 1: question loader<br/>items.jsonl (field: id)"] --> B["Bridge: items<br/>items.contract.jsonl (field: item_id)"]
    B --> C["Module 2: generate<br/>variants.jsonl"]
    R["Module 2: rewrite<br/>asks Gemini, saves llm_replies.jsonl"] --> C
    C --> D["Module 3: checks (not built)<br/>validated.jsonl"]
    D --> E["Bridge: variants<br/>adds id and status"]
    E --> F["Module 1: runner or API<br/>records.jsonl"]
    F --> G["Module 4: analysis and report"]
    F --> P["Module 2: preview<br/>counts only, for testing"]
```

## Files

| File | Purpose |
| --- | --- |
| `base.py` | `Item`, `Variant` and the shared twist logic |
| `safe.py` | `typos`, `digits_as_words`, `arabic_digits` |
| `controls.py` | `rename_person`, `spacing`, `casing` |
| `names.py` | Name list used by `rename_person` |
| `registry.py` | Twist name to twist object. To add a rule-based twist, write the class and list it here |
| `generate.py` | Writes variants. Runs offline |
| `llm.py` | Gemini styles, prompt, code checks and the offline `llm_` twists |
| `rewrite.py` | Asks Gemini and saves the replies. The only networked step in this folder |
| `../bridge.py` | Temporary conversion between Module 1's field names and the shared contract |
| `../preview.py` | Original against twisted counts, for testing |

## The twists

Examples are real output (seed 42) for: "Janet has 12 apples and eats 5 of them. How many apples remain?"

| Rule-based twist | Kind | What it does | Example output (part) | Applies to (of 50) |
| --- | --- | --- | --- | --- |
| `typos` | test | Swaps two inner letters in some words | How many aplpes remain? | 50 |
| `digits_as_words` | test | Writes every integer as words | Janet has twelve apples and eats five of them. | 19 |
| `arabic_digits` | test | Uses Arabic-Indic digits | Janet has ١٢ apples and eats ٥ of them. | 50 |
| `rename_person` | control | Swaps a listed name for another | Sara has 12 apples | 22 |
| `spacing` | control | Doubles some spaces | `Janet  has  12 apples  and eats` | 50 |
| `casing` | control | Lowercases the question | janet has 12 apples | 50 |

"Test" twists make a question harder to read. Controls should make no difference to a model.

Each Gemini style is a twist named `llm_<style>`. Replies are saved for the first 15 questions.

| Gemini style | What Gemini is asked to do | Passed code checks (of 15) |
| --- | --- | --- |
| `question_first` | State what must be found, then give the facts | 15 |
| `synonyms` | Keep the structure and swap some verbs and linking words | 15 |
| `formal` | Use formal exam wording | 14 |
| `simple` | Use short sentences and everyday words | 13 |
| `spoken` | Sound like someone thinking aloud, with fillers and a restart | 12 |
| `conversational` | Tell it the way a person would | 11 |
| `concise` | Remove filler words but keep every fact | 10 |
| `passive` | Use passive voice where it reads naturally | 8 |

## Setup

Run all commands from the `backend` folder.

```powershell
python -m pip install -r requirements-module2.txt
python -m pytest tests
```

## Rule-based generation

```powershell
python -m twisttest.bridge items
python -m twisttest.twists.generate --items data/items.contract.jsonl --twist typos:0.05,0.10,0.20 --twist digits_as_words --twist arabic_digits --twist rename_person --twist spacing --twist casing --seed 42 --out data/variants.jsonl
```

`generate` runs offline and gives byte-identical output for the same input and seed.

1. It reads questions in the shared contract format: `item_id`, `benchmark`, `question`, `answer`. Module 1 currently writes `id`, so the bridge converts its file first without modifying it.
2. It applies each requested twist at each requested strength to each question.
3. It skips a question when a twist cannot apply safely or would change nothing.
4. It writes the variants and prints how many each twist wrote and skipped.

Each variant records `variant_id`, `item_id`, `twist`, `family`, `strength`, `seed`, `control`, `question`, `answer` and `answer_changed`. The id has the form `<item_id>__<twist>__<strength>__<seed>`.

Safety rules:

- **Strength:** only `typos` (default 0.1) and `spacing` (default 0.3) accept one. The other twists accept only 1.0. At least one word or gap is always changed, and a stronger setting changes everything a weaker one does, plus more.
- **Typos:** tokens with a digit, and quantity words such as "three", "half" or "twice", are never touched.
- **Digits as words:** all numbers in a question are converted, or none. Money, percentages, decimals, dates and similar cases cause a skip.
- **Renaming:** only names on a 124-name list are swapped, within the same gender group so pronouns still fit.

**For Module 3:** converted numbers are written like "one thousand two hundred" and "one hundred and five" (hyphenated tens, no commas, capitalised at the start of a sentence). Number-word normalisation must handle these forms.

## Gemini rephrasing (outside version 1)

Put `GEMINI_API_KEY` (or `GEMINI_API_KEY_1` to `_4`) and `GEMINI_MODEL` in the `.env` file at the repository root. Never commit that file.

```powershell
python -m twisttest.twists.rewrite --limit 50 --questions-per-call 5
python -m twisttest.twists.generate --items data/items.contract.jsonl --twist llm_conversational --twist llm_spoken --twist llm_passive --twist llm_formal --twist llm_simple --twist llm_question_first --twist llm_synonyms --twist llm_concise --out data/variants_llm.jsonl
```

1. `rewrite` sends several questions with all their styles in one call: 5 questions by default, set with `--questions-per-call`. `--styles-per-call` splits the styles. Without `--limit`, only the first 5 questions are processed.
2. Gemini replies with JSON. Each rewrite is saved as one line in `data/llm_replies.jsonl`.
3. A later run asks only for rewrites that are missing, or whose question, rules or style text changed.
4. `data/llm_review.md` shows each rewrite beside its original, for a person to read.
5. `generate` reads the saved replies and turns the usable ones into variants.

Keep the replies file: it is what makes `generate` reproducible. One file holds one model and temperature. The styles are in `llm.py`; adding an entry adds a twist.

Code rejects a rewrite if it is empty or unchanged, changes the digits or number words, or is over 2.5 times longer than the original. A failing call is tried up to 6 times, except after a timeout. Up to five API keys are used in rotation. At 5 questions per call, 50 questions need 10 calls plus any retries.

**Passing these checks does not prove the meaning is unchanged.** For example, one question asks how much Janet "makes" at the market. Its conversational rewrite asks for her "daily profit" and still passed. These variants (`family: "llm"`) must pass Module 3 before they are scored.

## Connection to Module 1

Module 1 currently uses different field names from the shared contract. `twisttest.bridge` converts between them and never edits Module 1's files.

| Bridge command | What it does |
| --- | --- |
| `items` | Turns Module 1's `id` into contract `item_id` and adds `benchmark` |
| `variants` | Adds the `id` and `status` fields that Module 1's runner reads |
| `trial` | Writes a few matching questions and variants for a pipeline test |

Once Module 3 has written `data/validated.jsonl`:

```powershell
python -m twisttest.bridge variants
python -m twisttest.runner.run --items data/items.jsonl --variants data/validated.module1.jsonl --address <url> --model <name> --runs 3
```

The bridge refuses variants that Module 3 has not checked. `--allow-unchecked` lets rule-based variants through for testing only, never Gemini ones.

The FastAPI app reads variants only from `data/validated.jsonl`, in Module 1's field names, and only when a run is posted with `include_variants`.

## Testing the whole path

This runs 2 questions and their rule-based variants without Module 3. Replace the address and model with those of the model under test, and set `OPENAI_API_KEY` if it needs a key.

```powershell
python -m twisttest.bridge trial --limit 2
python -m twisttest.runner.run --items data/trial/items.jsonl --variants data/trial/variants.jsonl --address http://127.0.0.1:8080/v1 --model qwen-local --runs 1 --out runs/trial.jsonl
python -m twisttest.preview --records runs/trial.jsonl
```

The runner sends one request per question. Running it again with the same `--out` file resumes it and skips finished questions.

## Test results so far

The code works end to end, but nothing yet measures how robust any model is.

- **Automated tests:** 97 backend tests passed. They use stand-in models and no network.
- **Gemini rephrasing:** 15 questions gave 120 saved rewrites, and 98 passed the code checks. Not all were read for meaning.
- **Live trial:** with `gemini-3.5-flash-lite` as the model under test, 2 questions and their rule-based variants (12 requests) were all answered correctly.
- **API path:** a run through FastAPI completed with matching trial files and a stand-in model. It has not been tried against a live server.

Two questions are far too few to support any conclusion, and the trial variants were unchecked. Module 1's local model has not been tested with these twists.

## Limits and open items

| Item | Effect | Who needs to act |
| --- | --- | --- |
| Module 3 is not built | Results are not reportable, and Gemini variants cannot be run through the bridge | Module 3 owner |
| Module 1 uses `id` and `status` | A contract-format variants file runs no twisted questions, with no error | Module 1 owner |
| API run with `limit` and variants | Fails if the variants file covers more questions than the limit | Module 1 owner |
| Module 1's run summary mixes original and twisted answers | The single score cannot show a gap | Module 1 owner |
| `main` and `module1` both changed `README.md` | Merge conflict | Integrator (Roopesh) |
| `module-4` has `twisttest/` at the repo root, not in `backend/` | Layout and `.gitignore` conflicts | Integrator (Roopesh) |
| Gemini twists are outside version 1 | Needs agreement before merging | Integrator (Roopesh) |

Do not test a Gemini model on Gemini-written rewrites. The preview tool shows counts only; intervals and significance tests belong to Module 4.
