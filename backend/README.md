# GSM8K FastAPI backend

This directory contains the GSM8K local-model runner and an HTTP API. The
original project in `..\24252` is left unchanged. The backend uses the
`data/items.jsonl` input and writes each API job's JSONL records under
`runs\<run-id>\records.jsonl`.

## Set up the environment

Create the virtual environment in the workspace root (the parent directory of
`backend`). Run these commands from the workspace root:

```powershell
py -3.14 -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install -r .\backend\requirements.txt
```

For each new terminal, activate the same environment before running commands.
The commands below assume the current directory is `backend`:

```powershell
Set-Location .\backend
& "..\.venv\Scripts\Activate.ps1"
```

If `data/items.jsonl` needs to be regenerated, use the included GSM8K source
module. It reads the already downloaded `data/test.parquet`, or the public
`openai/gsm8k` `main/test` Parquet file if the local file is absent:

```powershell
Set-Location .\backend
python download_dataset.py
python -m twisttest.sources.gsm8k --limit 50 --out data/items.jsonl
```

## Start the local model and API

Start the existing local llama.cpp model server in one PowerShell window:

```powershell
Set-Location .\backend
$llamaServer = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama-server.exe"
& $llamaServer --model ..\24252\models\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --alias qwen-local --host 127.0.0.1 --port 8080 --ctx-size 4096 --threads 4
```

In another window, from this directory, start the FastAPI application:

```powershell
Set-Location .\backend
& "..\.venv\Scripts\Activate.ps1"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Submit a background run from another PowerShell window:

```powershell
$run = Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/runs" `
  -ContentType "application/json" `
  -Body '{"runs":1,"limit":1}'
$run.id
Invoke-RestMethod -Uri "http://127.0.0.1:8000/runs/$($run.id)"
```

Poll the status endpoint until the run is complete, then fetch its records from
`/runs/{run_id}/records`. The `limit` is optional; omit it to run all 50 items.

The model endpoint and name can be changed with `TWISTTEST_ADDRESS` and
`TWISTTEST_MODEL`. The API key is read from `OPENAI_API_KEY` and defaults to
`local`, which is suitable for the local llama.cpp server.

## Endpoints

- `GET /health` — API and input data health.
- `GET /items?offset=0&limit=100` — paginated GSM8K items.
- `GET /items/{item_id}` — a single item (404 when absent).
- `POST /runs` — queue a background evaluation; JSON body accepts `runs`
  (default 3, 1–20), `temperature` (default 0), and `include_variants`
  (default false). Optional `limit` evaluates only the first N items, useful
  for quick checks. Returns HTTP 202 and a run ID.
- `GET /runs/{run_id}` — job status, progress, and completed summary.
- `GET /runs/{run_id}/records?offset=0&limit=100` — paginated JSONL records
  after the job completes or fails.

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.
Job status is held in the API process; completed JSONL records remain on disk.
The default server bind address is loopback. Add authentication before exposing
the API to an untrusted network.

## Tests

Run the offline unit and API tests with:

```powershell
Set-Location .\backend
& "..\.venv\Scripts\Activate.ps1"
python -m unittest discover -s tests -v
```
