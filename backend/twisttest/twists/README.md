# Module 2: Twists

Rewrites of benchmark questions that are meant to leave the answer unchanged: six rule-based twists, plus optional Gemini rephrasings (below). `generate` never calls a model. Input items must be in the shared contract format (`item_id`, `benchmark`, `question`, `answer`). Module 1 currently writes `id` instead, so convert its file first with `twisttest.bridge`, which never modifies Module 1's files. From the `backend` folder:

```powershell
python -m pip install -r requirements-module2.txt
python -m twisttest.bridge items
python -m twisttest.twists.generate --items data/items.contract.jsonl --twist typos:0.05,0.10,0.20 --twist digits_as_words --twist arabic_digits --twist rename_person --twist spacing --twist casing --seed 42 --out data/variants.jsonl
python -m pytest tests
```

To ask a model the twisted questions, Module 1's runner needs its own field names. After Module 3 has written `data/validated.jsonl`, convert and run it as below. Until Module 3 exists, `python -m twisttest.bridge variants --in data/variants.jsonl --allow-unchecked` allows a trial run of the pipeline; those results are not checked and should not be reported.

```powershell
python -m twisttest.bridge variants
python -m twisttest.runner.run --items data/items.jsonl --variants data/validated.module1.jsonl --address <url> --model <name> --runs 3
```

`generate` prints how many variants each twist wrote and skipped. A twist skips an item when it cannot apply safely or would leave the question unchanged. `typos` (default 0.1) and `spacing` (default 0.3) take a strength; at least one word or gap is always changed, and a stronger setting changes a superset of the places a weaker one does. The other twists accept only 1.0. `typos` never touches a token with a digit or a quantity word such as "three", "half" or "twice". `digits_as_words` converts every integer in a question or none. `rename_person` swaps only names on its list, within the same group so pronouns still fit. For Module 3: converted numbers are written like "one thousand two hundred" and "one hundred and five" (hyphenated tens, no commas, capitalised at the start of a sentence), so number-word normalisation must handle those forms.

## Gemini rephrasings (outside version 1)

Put `GEMINI_API_KEY` (or `GEMINI_API_KEY_1` to `_4`) and `GEMINI_MODEL` in the `.env` file at the repository root. From the `backend` folder:

```powershell
python -m twisttest.twists.rewrite --limit 5
python -m twisttest.twists.generate --items data/items.contract.jsonl --twist llm_conversational --twist llm_spoken --twist llm_passive --twist llm_formal --twist llm_simple --twist llm_question_first --twist llm_synonyms --twist llm_concise --out data/variants_llm.jsonl
```

`rewrite` is the only step that uses the network. Each API call carries several questions and all their styles, and asks for JSON back: 5 questions per call by default, set with `--questions-per-call` (`--styles-per-call` splits the styles). It saves one line per question and style in `data/llm_replies.jsonl`, asks again only for rewrites that are missing or whose question, rules or style text changed, and writes `data/llm_review.md` for a person to read. Keep the replies file: it is what makes `generate` reproducible. One file holds one model and temperature. The styles are in `llm.py`; each entry becomes a twist named `llm_<style>`. Code rejects rewrites whose digits or number words differ, that are unchanged, or that are far longer than the original. That does not show the meaning is unchanged, so these variants (`family: "llm"`) must pass Module 3 before they are scored; the bridge refuses them unchecked. Answers always come from the benchmark.

## Seeing results

Module 1 never calls this module: they exchange files. `generate` writes the variants, Module 3 will check them, `bridge variants` renames the fields, and Module 1's runner reads that file. The FastAPI app reads only `data/validated.jsonl`, in Module 1's field names, when a run is posted with `include_variants`. For a small test, `python -m twisttest.bridge trial --limit 2` writes matching files in `data/trial/` for the runner. After a run, `python -m twisttest.preview --records runs/trial.jsonl` compares original and twisted answers per twist (counts only; Module 4 does the statistics).
