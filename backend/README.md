# GHCI backend and local workbench

This directory contains the original GSM8K runner plus the GHCI local model
workbench. The workbench connects to OpenAI-compatible endpoints, imports
text or image-question datasets, evaluates runs asynchronously, and streams
stage and per-item updates to its frontend.

## Start the workbench

From the repository root, install the Python and frontend dependencies:

```powershell
py -3.14 -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install -r .\backend\requirements.txt
Set-Location .\frontend
npm install
```

In one terminal, start the API:

```powershell
Set-Location <GHCI folder>\backend
& "..\.venv\Scripts\Activate.ps1"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal, start the frontend:

```powershell
Set-Location <GHCI folder>\frontend
npm run dev
```

Open `http://127.0.0.1:5173`. To serve the production frontend from FastAPI
instead, run `npm run build` in `frontend`, then open `http://127.0.0.1:8000`.

### Dataset formats

Text datasets can be JSONL or CSV with `item_id`, `question`, and `answer`
columns. Image datasets use those fields plus an `image` column containing the
uploaded image filename. A dataset contains one modality at a time. Images
can be PNG, JPEG, or WebP, up to 10 MB and 40 megapixels each.

```jsonl
{"item_id":"example-1","question":"What is 2 + 2?","answer":"4"}
```

```jsonl
{"item_id":"picture-1","question":"What color is the car?","answer":"red","image":"car.png"}
```

The UI offers exact-text or numeric answer scoring, and preselects numeric for
a text dataset whose answers are all numbers. Text variation runs use
the existing full Twist Test pipeline and produce the normal JSONL artifacts,
manifest, and robustness report. Image runs support question answering or
classification with text answer keys. Selecting grayscale or low-resolution
evaluates both the original and transformed image for each item, and shows the
accuracy of each separately. An image answer given as a sentence counts only if
it contains the expected answer as a whole word and none of the dataset's other
answers. This rule does not understand negation: "not green" counts as "green".

### Image editing

"Image editing" runs `twisttest.image.run_all` (see `docs/IMAGE_RUNNING.md`)
from the browser. Install `requirements-image.txt` in the same environment.
The pack list shows `runs/image/sample-pack` and every folder with an
`items.jsonl` under `data/image/`. The connection check reads model
information only and never makes a picture. Both keys go to the test process
through its environment.

### Run updates and storage

The workbench API is under `/app`: `/app/models/test`,
`/app/datasets/import`, `/app/assets`, `/app/runs`, and each run's
`/events`, `/stream`, `/records`, and (for text robustness runs) `/report`.
The stream uses Server-Sent Events and supports reconnecting with the last
event ID. Run status, records, and event history are stored in SQLite; run
artifacts and uploaded images stay under `backend/runs`.

API keys are held in memory only for the active run and are not written to
SQLite, manifests, or event records. The server binds to loopback in the
commands above. Do not expose it to an untrusted network without adding
authentication and a data/secret threat model.

## Existing GSM8K API

The remaining instructions below describe the legacy GSM8K API and runner.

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
