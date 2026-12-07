# Module 2: Twists (making the changed questions)

Read `00-shared-contract.md` first.

## What this module is, and why
It takes original questions and produces twisted versions whose answers are guaranteed not to change. Version 1 uses plain code only (no AI), because nobody can argue code-made twists broke the question. Each twist is a small plug-in with the same shape, so new twists can be added without touching anything else.

**Arun's view:** in the report he sees rows like "typos at 10%", "digits as words", "Arabic digits", and controls such as "rename a person", each with a score drop.

## Build these
1. `twists/base.py`: `Item`, `Variant` and the `Twist` protocol exactly as in the contract.
2. `twists/registry.py`: a dictionary from twist name to twist object.
3. Controls (twists that must change nothing):
   - `rename_person`: replace a first name from a fixed list of about 100 common names with a different name from the list that is not already in the question. Match whole words, case-sensitive. If no listed name appears, return `None`.
   - `spacing`: add an extra space between some words. Strength is the fraction of gaps (seeded).
   - `casing`: lowercase the whole question. Digits are unaffected.
4. Safe twists:
   - `typos`: strength is the fraction of eligible words (4 or more letters, no digits) that get one typo (swap two adjacent inner letters). Seeded. **Never touch any token that contains a digit.**
   - `digits_as_words`: convert standalone integers (0 to 999999) to English words with `num2words`. If any number in the question is a decimal, percentage, money amount, date, ordinal or otherwise unsafe, convert none and return `None`.
   - `arabic_digits`: map `0-9` to `٠-٩` for every digit in the question. The answer stays ASCII.
5. `twists/generate.py`: `python -m twisttest.twists.generate --items data/items.jsonl --twist typos:0.05,0.10,0.20 --twist digits_as_words --twist arabic_digits --twist rename_person --seed 42 --out data/variants.jsonl`. For every item and twist (and strength), call `apply`; skip `None` results but **count them per twist and print the counts**. Variant ids follow the contract. Write with `ensure_ascii=False`.

## Do not build
LLM twists (paraphrase, distractors) or recomputed twists (new numbers). They come later and need the validator. Do not call any model.

## Tests (required)
- Same seed gives byte-identical output.
- For `typos`, `spacing`, `casing`, `rename_person`: every number in the variant equals the numbers in the original.
- `answer` equals the item's answer and `answer_changed` is `false` for all of them.
- `digits_as_words` returns `None` for a question containing `$12.50`, `15%` or `3rd`.
- `arabic_digits` leaves no ASCII digit in the question.
- `generate` prints how many items each twist skipped.

## Done when
You run `generate` on 50 items and open the file: the variants read naturally, no number or answer has changed, and the skip counts are printed.

## Prompt to give your coding assistant
> You are building Module 2 (Twists) of a project called Twist Test. Read `00-shared-contract.md` and follow its file formats and the `Twist` protocol exactly. Build the plug-in registry and these rule-based twists: rename_person, spacing, casing (controls), typos (with a strength dial), digits_as_words, arabic_digits, and the `generate` command that writes `data/variants.jsonl`. Every twist must be seeded and deterministic and must never change an answer or a number. Return `None` whenever a twist cannot be applied safely, and print the skip counts. Do not call any model and do not build LLM or recomputed twists. Write tests for determinism, number preservation and the unsafe cases listed in this brief. When finished, give a short README with the exact commands.
