# Twist Test: shared contract (everyone reads this first)

Twist Test measures how much a model's benchmark score survives harmless rewording. It takes benchmark questions, twists them in ways that must not change the answer, checks the twists are fair, asks the model both versions, scores the answers, and builds a report.

Four people build four modules in parallel. The only way that works is if everyone agrees on the file formats and function signatures below. **Do not change this contract without telling the integrator (Roopesh).**

## Principles
1. GenAI proposes, code checks. No LLM output reaches a score unverified.
2. Every number in a report comes from code. An LLM may explain numbers, never produce them.
3. Every step reads and writes files. Modules talk through JSONL files, not through each other's internals.
4. Everything is seeded and reproducible. The same inputs give the same outputs.
5. Small scope. Version 1 is one benchmark (GSM8K) and rule-based twists.

## Tech
Python 3.11. Packages: `datasets`, `openai`, `num2words`, `statsmodels`, `scipy`, `pytest`. All JSONL files are UTF-8 and written with `ensure_ascii=False` (Arabic digits must stay readable). Tests must not call the network or a real model: use stubs.

## Folder layout
```
twisttest/
  sources/      # Module 1
  runner/       # Module 1
  scoring/      # Module 1
  twists/       # Module 2
  checks/       # Module 3
  analysis/     # Module 4
  report/       # Module 4
  data/         # items.jsonl, variants.jsonl, validated.jsonl
  runs/         # records.jsonl, manifests, summaries
  configs/      # Integrator
  tests/        # each module adds its own tests/test_<module>.py
```
A module only writes inside its own folders and to the files it owns.

## File formats (one JSON object per line)

**data/items.jsonl** (written by Module 1). Invented example:
```json
{"item_id":"gsm8k-test-0","benchmark":"gsm8k","question":"Priya has 3 packs of 12 pencils and gives away 5. How many are left?","answer":"31"}
```
`answer` is a string holding the final number, without commas.

**data/variants.jsonl** (written by Module 2):
```json
{"variant_id":"gsm8k-test-0__arabic_digits__1.0__42","item_id":"gsm8k-test-0","twist":"arabic_digits","family":"safe","strength":1.0,"seed":42,"control":false,"question":"Priya has ٣ packs of ١٢ pencils and gives away ٥. How many are left?","answer":"31","answer_changed":false}
```
`family` is `safe`, `recomputed` or `llm`. `control` is true for twists that must change nothing (rename, spacing, casing). `variant_id` is `<item_id>__<twist>__<strength>__<seed>`.

**data/validated.jsonl** (written by Module 3): every variants line plus
```json
{"validator_status":"passed","validator_notes":""}
```
`validator_status` is one of `passed`, `flagged`, `rejected`, `unverified`. Module 4 treats only `passed` as usable, and reports how many of each there were.

**runs/records.jsonl** (written by Module 1), one line per question asked:
```json
{"record_id":"r-000001","item_id":"gsm8k-test-0","variant_id":null,"kind":"original","model":"arun-model","run":1,"model_output":"... Answer: 31","extracted_answer":"31","correct":true,"failure_type":null}
```
`kind` is `original` or `twisted` (twisted lines carry the `variant_id`). `correct` is `true`, `false`, or `null` when no answer could be read. `null` is never counted as wrong; it is reported separately.

**runs/validator_summary.json** (Module 3) and **runs/handcheck.jsonl** (Module 3): see Module 3.
**runs/run_manifest.json** (integrator): model, settings, seed, date, versions, rerun command.

## Function signatures (shared)
```python
# runner/adapter.py  (Module 1)
def ask(address: str, model: str, prompt: str, key: str | None = None,
        temperature: float = 0.0) -> str: ...

# scoring/extract.py  (Module 1)
def extract(text: str) -> str | None: ...                      # final number as an ASCII string, or None
def is_correct(extracted: str | None, answer: str) -> bool | None: ...   # None when extracted is None

# twists/base.py  (Module 2)
@dataclass
class Item:    item_id: str; benchmark: str; question: str; answer: str
@dataclass
class Variant: variant_id: str; item_id: str; twist: str; family: str; strength: float
               seed: int; control: bool; question: str; answer: str; answer_changed: bool
class Twist(Protocol):
    name: str
    family: str          # "safe" | "recomputed" | "llm"
    control: bool
    def apply(self, item: Item, strength: float, seed: int) -> Variant | None: ...   # None = cannot twist this item
```
Until another module lands, develop against a stub of its functions and a small hand-written sample file in the format above.

## Rules for everyone
- Same input and same seed must give byte-identical output files.
- Never change an answer key with an LLM. Keys come from the benchmark or from code.
- Report counts of anything skipped, rejected or unreadable. Silent dropping is a bug.
- Every module ships tests and a one-paragraph README that says how to run it.
- Wording in anything user-facing: "robustness gap under our tests". Never "false claim".

## Ownership
| Module | Owner folders | Writes |
|---|---|---|
| 1 Runs | sources, runner, scoring | items.jsonl, records.jsonl |
| 2 Twists | twists | variants.jsonl |
| 3 Checks | checks | validated.jsonl, validator_summary.json, handcheck.jsonl |
| 4 Analysis and report | analysis, report | report.html, report.json |
| Integrator | configs, run.sh | run_manifest.json |
