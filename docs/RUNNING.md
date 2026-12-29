# Running Twist Test on your own model

## What this does

Twist Test asks a model the same GSM8K maths questions twice: once as written, and once
reworded in ways that should not change the answer (typos, numbers as words, renamed people...).
It then reports whether the model's score really drops on the reworded questions, or only by chance.

## Setup

You need Git and Python 3.11. In PowerShell:

```powershell
git clone https://github.com/LogaMathesh/GHCI
cd GHCI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

All tests should pass. Activate the venv (`.\.venv\Scripts\Activate.ps1`) in every new terminal.

## Try it with no model

The stub server is a fake model that always answers with the first number in the question.
It needs no key and no internet. Open two terminals in the repo folder.

Terminal 1 (leave it running, Ctrl+C to stop):

```powershell
python tools\stub_model_server.py
```

Terminal 2:

```powershell
python -m twisttest.run_all --items data\items.jsonl `
  --twists typos:0.05,0.10,0.20 digits_as_words arabic_digits rename_person spacing casing `
  --seed 42 --model stub --address http://127.0.0.1:8089/v1 --run-id stub-test
```

The scores are meaningless on the stub. It only shows that every stage runs and the files come out right.

## Run your own model

Put the API key in an environment variable for this terminal only. Do not type it into the command itself:

```powershell
$env:LLM_KEY = "paste-your-key-here"
python -m twisttest.run_all --items data\items.jsonl `
  --twists typos:0.05,0.10,0.20 digits_as_words arabic_digits rename_person spacing casing `
  --seed 42 --model MODEL_NAME --address ADDRESS --key $env:LLM_KEY --run-id my-model-s42
```

Replace `ADDRESS` and `MODEL_NAME`. Any server that speaks the OpenAI chat-completions API works:

| Where the model runs | `--address` | `$env:LLM_KEY` | `--model` |
|---|---|---|---|
| Hosted OpenAI-compatible provider (OpenAI shown) | `https://api.openai.com/v1` | your provider key | the provider's exact model name, e.g. `gpt-4o-mini` |
| Ollama | `http://127.0.0.1:11434/v1` | `ollama` | the exact name shown by `ollama list`, e.g. `llama3.1:8b` |
| llama.cpp server | `http://127.0.0.1:8080/v1` | `none` | the model name the server reports (any name usually works) |

Useful extra flags (see `python -m twisttest.run_all --help`):

- `--originals-runs 3` / `--twisted-runs 1`: how many times each question is asked.
- `--temperature 0`: the default.
- `--claimed-accuracy 0.8`: the score the model is advertised to get, shown in the report.
- `--validator-address URL --validator-model NAME`: a second model that re-solves each reworded
  question to double-check it. It must be a different model from `--model`. Without it only the rule checks run.

The terminal echoes every command it runs, with the key shown as `***`.

## View the report

Each run writes `runs\<run-id>\report.html`, which you can open directly. To browse all runs:

```powershell
python -m twisttest.report.api --port 8000
```

Then open `http://127.0.0.1:8000/` for the list of runs, or
`http://127.0.0.1:8000/runs/<run-id>/report.html` for one report. It only listens on this computer.

## What is in a run folder

`runs\<run-id>\` holds:

- `items.jsonl`: the original questions and their correct answers.
- `variants.jsonl`: the reworded questions.
- `validated.jsonl`: the variants plus the checker's verdict (passed, flagged, rejected or unverified).
- `validator_summary.json`: how many variants passed or failed each check.
- `records.jsonl`: every model answer, the extracted number, and whether it was correct.
- `run_manifest.json`: the settings, file hashes and the command to rerun (key shown as `***`).
- `report.json`: the numbers behind the report.
- `report.html`: the report to read.

## Rules for comparing models

- Use the same `--seed` and the same `--items` file for every model you compare.
- Give each run its own `--run-id`. `run_all` refuses to overwrite an existing run folder.
- `runs/` is ignored by git. Share a report by sending the folder, not by committing it.
- Never commit API keys, and never paste keys into issues, chat or screenshots.

## How to check a run

```powershell
python tools\check_files.py --run-dir runs\<run-id>
```

It checks that every file follows the shared format. `run_all` already runs it as its last stage.
Add `--strict` to treat warnings as failures.

## Reading the report honestly

- With about 20 questions, most verdicts will say "not clearly real". That means there is not
  enough data to tell, not that the model is robust. Use more questions for firm answers.
- The noise floor is how much the score moves between the repeated runs of the original questions.
  A drop inside that spread is not evidence of anything.
- Controls (`rename_person`, `spacing`, `casing`) should stay near zero. If a control drops
  clearly, suspect the setup (prompt, answer extraction, server) before blaming the model.
- Look at some reworded questions yourself. The hand-check tool samples them for you:

  ```powershell
  python -m twisttest.checks.handcheck --help
  python -m twisttest.checks.handcheck --validated runs\<run-id>\validated.jsonl `
    --items runs\<run-id>\items.jsonl --out runs\<run-id>\handcheck.jsonl --n 30
  ```

## Known limits

- Only GSM8K questions for now.
- Only safe twists (`typos`, `digits_as_words`, `arabic_digits`) and controls
  (`rename_person`, `spacing`, `casing`). There are no stress-test twists yet.
- Rate-limit errors (HTTP 429) are retried automatically, up to 8 times, before a run fails.

## Modules

| Module | What it does | Folder | Owner |
|---|---|---|---|
| 1. Runner | Asks the model each question, reads the final number and marks it right or wrong | `twisttest/runner/`, `twisttest/scoring/` | TODO |
| 2. Twists | Writes the reworded questions | `twisttest/twists/` | TODO |
| 3. Checks | Checks each reworded question still has the same answer | `twisttest/checks/` | TODO |
| 4. Analysis and report | Statistics, verdicts, `report.html` and the local web viewer | `twisttest/analysis/`, `twisttest/report/` | TODO |
| Pipeline | Runs all stages into one run folder and checks the files | `twisttest/run_all.py`, `tools/` | TODO |
