# Testing an image-editing model on product photos

## What this does

It gives an image model product photos and requests such as "Place this on a wooden table and keep
the label unchanged", plus harder versions (blurry photo, cluttered photo, typos). It then checks
every output and reports how often the picture is usable, why the others failed, and the speed and cost.

| Check | Question | Who answers |
|---|---|---|
| Preservation | Are the product's shape, colour and label unchanged? | Code. The AI judge only if code cannot locate the product |
| Accuracy | Are object counts, sides and added text correct? | Code and the AI judge; if they disagree, "needs review" |
| Instruction | Was the request followed? | AI judge |
| Quality | Are there visible defects? | AI judge |

An output is usable only if every check that applies passes. Undecided outputs are counted
separately, never as a pass. If code measures damage, that stands even when the judge sees none.

**Note on the shared contract:** it says no AI output reaches a score unverified. Instruction and
Quality do depend on an AI judge. That is why people must rate a sample of outputs (step 4), and why
the report shows how often they agreed. Agree this exception with the integrator.

## Setup

Python 3.11 or newer, in PowerShell:

```powershell
pip install -r requirements.txt -r requirements-image.txt
python -m twisttest.image.detector --download
```

The second command fetches the 36 MB object counter. It is needed only for requests with `counts`.

## From the browser

The workbench (`backend\README.md`) can start the same test: choose "Image editing". It uses the default
versions and two clean runs. Results go to `backend\runs\<run-id>`.

## Try it with no key

Terminal 1:

```powershell
python tools\stub_image_server.py
```

Terminal 2:

```powershell
python tools\make_sample_products.py
$env:FAKE_KEY = "none"
python -m twisttest.image.run_all --pack runs\image\sample-pack\items.jsonl `
  --provider openai --address http://127.0.0.1:8090/v1 --model stub-sloppy --key-env FAKE_KEY `
  --judge-address http://127.0.0.1:8090/v1 --judge-model stub-judge --judge-key-env FAKE_KEY `
  --price-per-image 0.05 --run-id try-sloppy
```

Open `runs\image\try-sloppy\report.html`. The products are drawings and the "models" are scripts, so
the numbers mean nothing about real models. `stub-good` and `stub-echo` behave differently.

## Try a real model for free

Checked on 2026-12-26: Google's image models allow **zero** pictures on a free key, but its text models,
which can act as judge, do work. Cloudflare Workers AI has a free daily allowance of 10,000 "neurons". By
its published prices that is roughly 80-90 edits a day with FLUX.2 klein 4B.

1. Make a free account at https://dash.cloudflare.com. Open Workers AI, choose the REST API option, create
   an API token there, and copy the account ID.
2. Then, with a free Gemini key in `GEMINI_API_KEY`:

   ```powershell
   $env:CLOUDFLARE_ACCOUNT_ID = "your-account-id"
   $env:CLOUDFLARE_API_TOKEN = "your-token"
   python -m twisttest.image.run_all --pack runs\image\sample-pack\items.jsonl --max-products 1 --clean-runs 1 `
     --twists prompt_typos --provider cloudflare --model "@cf/black-forest-labs/flux-2-klein-4b" `
     --key-env CLOUDFLARE_API_TOKEN --judge-address https://generativelanguage.googleapis.com/v1beta/openai `
     --judge-model gemini-3.5-flash-lite --judge-key-env GEMINI_API_KEY --price-per-image 0 --run-id free-1
   ```

- This model accepts photos smaller than 512x512 only, so photos are shrunk to 504 pixels. Labels must still
  be readable at that size; other words are skipped. To compare another model with it, add `--max-side 504` there.
- When the day's allowance is used up, the run stops. Start the same command the next day to continue.
- Free judges are sometimes overloaded. The run waits and retries, and can be started again. The larger
  Gemini Flash models were overloaded when this was written; the Flash Lite ones answered.

## 1. Make the real test pack

1. Put one photo per product in `data\image\photos\`. Take them yourself: product near the middle,
   plain background, label sharp and readable. Do not use confidential products, because the photos
   are sent to the model's and the judge's provider.
2. Make outlines and look at every preview:

   ```powershell
   python tools\make_product_masks.py
   ```

3. Write `data\image\items.jsonl`, one line per request (two per product is a good start):

   ```json
   {"item_id": "shampoo-table", "product_id": "shampoo", "photo": "photos/shampoo.jpg", "mask": "masks/shampoo.png", "product": "green shampoo bottle", "label_text": "FRESH SHAMPOO 500ML", "request": "Place the green shampoo bottle on a wooden table and keep the label unchanged.", "asks": ["Is the product standing on a wooden table?"]}
   ```

   - `asks`: yes/no questions where yes means the request was followed.
   - `counts` (optional): `{"orange": {"count": 2, "side": "left"}}`. Use only common objects such as
     orange, apple, banana, cup, book or vase, and add `"product_class": "bottle"` if the product is one itself.
   - `add_text` (optional): text the model must add. Put it in quotes in the request too.
   - Name the product in the request, so it is clear which object is meant in a cluttered photo.

4. Check the pack:

   ```powershell
   python -m twisttest.image.check_pack
   ```

## 2. Pilot first

Keys go in environment variables, never in the command. See the cost without calling anything by
adding `--plan-only`. A 5-product pilot:

```powershell
$env:IMAGE_KEY = "paste-your-key-here"
$env:JUDGE_KEY = "paste-your-judge-key-here"
python -m twisttest.image.run_all --max-products 5 --provider gemini --model MODEL_NAME `
  --key-env IMAGE_KEY --judge-address JUDGE_ADDRESS --judge-model JUDGE_NAME --judge-key-env JUDGE_KEY `
  --price-per-image PRICE --run-id pilot
```

- `--provider` is `openai` (also for servers that copy its `/images/edits` format; add `--address`), `gemini` or `cloudflare`.
- `--judge-address` is any OpenAI-compatible chat address whose model accepts pictures. For Gemini:
  `https://generativelanguage.googleapis.com/v1beta/openai`.
- `--param quality=high` passes an extra setting to the model.
- The printed price covers the pictures only, not the judge.

Compare every pilot verdict with your own eyes. If needed, change the limits at the top of
`twisttest\image\preserve.py`. **Do this before the full runs, and never on pictures people will rate.**
The current limits were set on drawings, so expect to adjust them for real photos.

## 3. Full runs and comparison

Run each model with the same pack, seed and judge, then:

```powershell
python -m twisttest.image.compare runs\image\model-a runs\image\model-b
```

It refuses runs that took a different test. If a run stops, start the same command again: finished
pictures and judgements are reused, not paid for twice.

## 4. Check the checker

Open `review.html` in the run folder. Two people each rate the pictures, save, and put the downloaded
`human_ratings-<name>.jsonl` in the run folder. Then:

```powershell
python -m twisttest.image.report --run-dir runs\image\<run-id>
```

A check that agrees with people less than 80% of the time is marked "indicative only".

## Claimed scores

`--claims claims.json` holds a list like
`[{"metric": "preservation", "value": 0.95, "source": "vendor website"}]`. A difference is shown only for
`usable`, `preservation`, `accuracy`, `instruction` and `quality`. Anything else is "not comparable".

## Known limits

- With 40 requests, only drops of about 18 points or more can be called real.
- Plain or very shiny products may not be located by code; the judge alone then checks them.
- A strong change of viewing angle can look like stretching.
- Label words of one letter are not checked, and unreadable small print on the clean photo is skipped.
- Only label text the reader supports is compared; it was tried on Latin letters only.
- Speed includes the network and depends on `--workers`.

## Tests

```powershell
python -m pytest -q tests\test_image_checks.py tests\test_image_pipeline.py
```

They use no key and no internet, and take about two minutes. Without `requirements-image.txt` they are skipped.
