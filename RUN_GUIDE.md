# Run guide: Module 2 (Twists)

How to run Module 2 on its own, and together with Module 1. All commands are for Windows PowerShell.

For what the module does and how it works, see [backend/twisttest/twists/README.md](backend/twisttest/twists/README.md).

| Part | What you need |
| --- | --- |
| 1. Setup | Python and git |
| 2. Module 2 on its own | Nothing else: no model, no key, no network |
| 3. Gemini rephrasing | A Gemini API key |
| 4. With Module 1 | A model to test (local server or hosted API) |

## 1. Setup (once)

**Step 1.** Get the code. `module2-llm` has everything; `module2` has the rule-based part only.

```powershell
git clone https://github.com/LogaMathesh/GHCI.git
cd GHCI
git switch module2-llm
```

**Step 2.** Create the virtual environment in the project root and install the packages. Tested with Python 3.14.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements-module2.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` first.

**Step 3.** Go to the `backend` folder and run the tests. They use no network.

```powershell
cd backend
python -m pytest tests
```

**Every command below runs from the `backend` folder with the environment activated.** In a new terminal:

```powershell
cd <your GHCI folder>
.\.venv\Scripts\Activate.ps1
cd backend
```

## 2. Module 2 on its own

**Step 1.** Convert the question file to the shared contract format. `data\items.jsonl` (50 GSM8K questions) is already in the repository.

```powershell
python -m twisttest.bridge items
```

This writes `data\items.contract.jsonl`.

**Step 2.** Generate the twisted questions.

```powershell
python -m twisttest.twists.generate --items data/items.contract.jsonl --twist typos --twist digits_as_words --twist arabic_digits --twist rename_person --twist spacing --twist casing --seed 42 --out data/variants.jsonl
```

It prints how many variants each twist wrote and skipped. Skips are normal.

**Step 3.** Look at the output.

```powershell
Get-Content data\variants.jsonl -TotalCount 3 -Encoding utf8
```

To try other strengths, write `--twist typos:0.05,0.10,0.20`.

### Using your own questions

Module 2 does not need Module 1. Any file in the contract format works:

```powershell
'{"item_id":"demo-1","benchmark":"gsm8k","question":"Janet has 12 apples and eats 5 of them. How many apples remain?","answer":"7"}' | Set-Content data\my_items.jsonl -Encoding utf8
python -m twisttest.twists.generate --items data/my_items.jsonl --twist typos --twist casing --out data/my_variants.jsonl
Get-Content data\my_variants.jsonl -Encoding utf8
```

Delete both `my_` files afterwards so they are not committed.

## 3. Gemini rephrasing (optional, `module2-llm` only)

**Step 1.** Create a file named `.env` in the project root (not in `backend`) with these two lines. Never commit it; git already ignores it.

```text
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-3.5-flash-lite
```

**Step 2.** Do Part 2, Step 1 if you have not.

**Step 3.** Ask for rewrites.

```powershell
python -m twisttest.twists.rewrite --limit 20 --questions-per-call 5
```

Rewrites for the first 15 questions are already saved in the repository, so this asks only for the other 5, in one batch. A busy server can add retries. If some fail, run the same command again.

**Step 4.** Read `data\llm_review.md`. Check that each rewrite means the same as its original.

**Step 5.** Turn the saved replies into variants. This step is offline.

```powershell
python -m twisttest.twists.generate --items data/items.contract.jsonl --twist llm_conversational --twist llm_spoken --twist llm_passive --twist llm_formal --twist llm_simple --twist llm_question_first --twist llm_synonyms --twist llm_concise --out data/variants_llm.jsonl
```

Questions without a saved reply are reported as skipped. These variants cannot be scored until Module 3 checks them.

## 4. With Module 1

Module 1 does not call Module 2. They share files, and `twisttest.bridge` converts the field names between them.

Module 3 (the checker) is not built yet, so this part uses the `trial` command, which marks unchecked rule-based variants as passed. **Use it to test the pipeline only. Do not report its results.**

### 4.1 Choose the model to test

Set these in the terminal you will use.

**Option A: Module 1's local model.** Start the llama.cpp server in another terminal, as described in [backend/README.md](backend/README.md). The model file is not in this repository. This option was not tested while writing this guide.

```powershell
$address = "http://127.0.0.1:8080/v1"
$model = "qwen-local"
```

**Option B: a hosted model**, for example Gemini:

```powershell
$address = "https://generativelanguage.googleapis.com/v1beta/openai/"
$model = "gemini-3.5-flash-lite"
$env:OPENAI_API_KEY = Read-Host "Paste the API key"
```

Module 1 reads the key from `OPENAI_API_KEY` whichever provider it belongs to.

### 4.2 Command line

**Step 1.** Create matching questions and variants for 2 questions.

```powershell
python -m twisttest.bridge trial --limit 2
```

**Step 2.** Run Module 1's runner. This makes 12 model requests.

```powershell
python -m twisttest.runner.run --items data/trial/items.jsonl --variants data/trial/variants.jsonl --address $address --model $model --runs 1 --out runs/trial.jsonl
```

**Step 3.** Compare original and twisted answers.

```powershell
python -m twisttest.preview --records runs/trial.jsonl
```

The runner skips anything already in the `--out` file, even if you changed the model. Use a new file name for each model, for example `runs/trial-qwen.jsonl`, and pass the same name to `preview --records`.

### 4.3 Through Module 1's FastAPI app

The app reads variants only from `data\validated.jsonl`. That is Module 3's file, so check that you do not already have a real one.

**Step 1.** In the terminal from 4.1, create the trial files, copy the variants into place and start the server.

```powershell
python -m twisttest.bridge trial --limit 2
if (Test-Path data\validated.jsonl) { Write-Warning "data\validated.jsonl already exists; not overwriting it" } else { Copy-Item data\trial\variants.jsonl data\validated.jsonl }
$env:TWISTTEST_ADDRESS = $address
$env:TWISTTEST_MODEL = $model
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Step 2.** In a second terminal, start a run. `limit` must equal the number used for `trial`.

```powershell
$run = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/runs -ContentType "application/json" -Body '{"runs":1,"limit":2,"include_variants":true}'
$run.total_records
```

It should show 12. If it shows 2, no variants were picked up.

**Step 3.** Check the status until it says `completed`, then read the records.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/runs/$($run.id)
(Invoke-RestMethod http://127.0.0.1:8000/runs/$($run.id)/records).records | Format-Table id, kind, extracted, correct
```

The same calls can be made in a browser at `http://127.0.0.1:8000/docs`.

**Step 4.** Stop the server with Ctrl+C, then remove the trial copy so nobody mistakes it for checked data.

```powershell
Remove-Item data\validated.jsonl
```

If you set a key, clear it in that terminal with `Remove-Item Env:OPENAI_API_KEY`.

### 4.4 Real runs, once Module 3 exists

Module 3 will write `data\validated.jsonl` in the contract format. Convert it, then use the runner:

```powershell
python -m twisttest.bridge variants
python -m twisttest.runner.run --items data/items.jsonl --variants data/validated.module1.jsonl --address $address --model $model --runs 3 --out runs/full.jsonl
```

Use the command line for this. The FastAPI app reads `data\validated.jsonl` directly and, until Module 1 follows the contract, would find no twisted questions in it.

## Troubleshooting

| Problem | Cause and fix |
| --- | --- |
| `No module named twisttest` | You are not in the `backend` folder |
| `No module named num2words` or `dotenv` | Activate the environment and install `requirements-module2.txt` |
| A run contains only original questions | The variants file has no `status` field. Convert it with the bridge |
| `references unknown item` | The API `limit` does not match the `trial --limit` |
| Every line says `skipped` | The `--out` file already holds those results. Use a new name |
| HTTP 429 or 503 from the runner | The provider is busy or rate-limiting. Run the same command again; it resumes |
| `holds replies from ...` | `GEMINI_MODEL` differs from the model that wrote the saved replies. Pass `--replies` with a new file name, and the same to `generate` |
| Connection error | The model server is not running, or `$address` is wrong |
