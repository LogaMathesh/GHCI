# Pipeline notes: Module 1 integration

Module 1 (Runs) came from branch `origin/module1` (commit `fb76d32`), where it
lived under `backend/`. On the pipeline branch it now follows the shared
contract layout:

| From (origin/module1) | To |
|---|---|
| `backend/twisttest/sources/` | `twisttest/sources/` |
| `backend/twisttest/runner/` | `twisttest/runner/` |
| `backend/twisttest/scoring/` | `twisttest/scoring/` |
| `backend/twisttest/prompts/` | `twisttest/prompts/` |
| `backend/data/items.jsonl` | `data/items.jsonl` (converted to `item_id`, `benchmark`, `question`, `answer`) |
| `backend/tests/test_extract.py` | `tests/test_m1_extract.py` |
| `backend/tests/test_gsm8k_source.py` | `tests/test_m1_gsm8k_source.py` |
| `backend/tests/test_runner.py` | `tests/test_m1_runner.py` |
| `backend/requirements.txt` | merged into `requirements.txt` |

New: `tools/stub_model_server.py` (deterministic OpenAI-compatible stub) and
`tests/test_m1_stub_server.py`.

## Left out, and why

Everything below is still available on branch `origin/module1` under `backend/`.

| File | Why it was left out |
|---|---|
| `backend/app/` (`__init__.py`, `main.py`) | FastAPI service that queues runs in the background. Not part of the contract: modules talk through JSONL files, and the runner is a command line (`python -m twisttest.runner.run`). It also wrote records in the old field names. |
| `backend/tests/test_api.py` | Tests for `backend/app` only. Its name would also clash with Module 4's `tests/test_api.py`. |
| `backend/benchmark.py` | Standalone llama-cli benchmark with its own prompt, extractor (`last_number`) and output format. Neither the loader nor the runner uses it, and it duplicates Module 1's scoring. |
| `backend/download_dataset.py` | Downloads GSM8K Parquet files with `huggingface_hub`. The loader does not need it: `twisttest/sources/gsm8k.py` reads `data/test.parquet` if present and otherwise loads the public Parquet file through `datasets`. |
| `backend/README.md` | Described the FastAPI service, a `py -3.14` venv and `unittest` commands that no longer apply. The commands that matter are below. |
| Requirements `pandas`, `pyarrow`, `huggingface-hub`, `fastapi`, `uvicorn[standard]` from `backend/requirements.txt` | Only needed by the dropped files (`benchmark.py`, `download_dataset.py`, `app/`). `pyarrow` and `huggingface-hub` still arrive as dependencies of `datasets`; `fastapi` and `uvicorn` stay in the root file for Module 4. |

## Field-name changes (old Module 1 name -> contract name)

- items: `id` -> `item_id`; added `benchmark: "gsm8k"`.
- variants input: `id` -> `variant_id`, `status` -> `validator_status`; `answer` is now required.
- records: `id` -> `record_id` (`<variant_id or item_id>__run<run>`), `response` -> `model_output`,
  `extracted` -> `extracted_answer`; added `variant_id` (null for originals) and `failure_type`
  (`null` / `"wrong_answer"` / `"unreadable"`); dropped `question` and `answer`. `temperature` is kept.

## Running Module 1

```
python -m twisttest.sources.gsm8k --limit 50 --out data/items.jsonl
python -m twisttest.runner.run --items data/items.jsonl --variants data/validated.jsonl --address http://127.0.0.1:8080/v1 --model NAME --runs 3 --out runs/records.jsonl
python -m pytest -q tests/test_m1_*.py
```

Replies are cached under `runs/cache/` (ignored by git through `runs/`), keyed by
sha256 of (model, prompt, temperature, run). To try the pipeline without a real
model, start `python tools/stub_model_server.py` and use `--address http://127.0.0.1:8089/v1`.
