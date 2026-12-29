"""Run GSM8K examples through llama.cpp's llama-cli and score final answers."""
import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def last_number(text: str):
    matches = re.findall(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)", text.replace("$", ""))
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def target_number(answer: str):
    match = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", answer)
    return float(match.group(1).replace(",", "")) if match else last_number(answer)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to a GGUF model")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--limit", type=int, default=20, help="0 means full split")
    parser.add_argument("--llama-cli", default="llama-cli", help="CLI path/name")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args, extra = parser.parse_known_args()

    cli = shutil.which(args.llama_cli) if not Path(args.llama_cli).exists() else args.llama_cli
    if not cli:
        parser.error("llama-cli not found; install llama.cpp or set --llama-cli")
    model = Path(args.model)
    if not model.is_file():
        parser.error(f"Model file does not exist: {model}")
    dataset = ROOT / "data" / f"{args.split}.parquet"
    if not dataset.is_file():
        parser.error(f"Dataset missing: {dataset}; run python download_dataset.py")

    df = pd.read_parquet(dataset)
    if args.limit > 0:
        df = df.head(args.limit)
    rows = []
    for idx, row in df.iterrows():
        prompt = ("Solve the following math problem carefully. Show your work, then give "
                  "the final numeric answer on its own line prefixed with ####.\n\n"
                  f"{row['question']}\n\nAnswer:")
        cmd = [str(cli), "-m", str(model), "-p", prompt, "-n", str(args.max_tokens),
               "-c", str(args.ctx_size), "--temp", str(args.temperature), "--no-display-prompt"]
        if args.threads > 0:
            cmd += ["-t", str(args.threads)]
        cmd += extra
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        generated = proc.stdout + ("\n" + proc.stderr if proc.returncode else "")
        pred = last_number(generated)
        gold = target_number(str(row["answer"]))
        rows.append({"row": int(idx), "question": row["question"], "gold_answer": gold,
                     "prediction": pred, "correct": pred is not None and gold is not None and pred == gold,
                     "returncode": proc.returncode, "generation": generated})
        print(f"{len(rows)}/{len(df)}: {'correct' if rows[-1]['correct'] else 'wrong'}", flush=True)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = f"{args.split}-{model.stem}-{stamp}"
    pd.DataFrame(rows).to_json(args.results_dir / f"{stem}.jsonl", orient="records", lines=True, force_ascii=False)
    attempted = sum(r["returncode"] == 0 for r in rows)
    correct = sum(r["correct"] for r in rows)
    summary = {"split": args.split, "model": str(model), "examples": len(rows), "correct": correct,
               "accuracy": correct / len(rows) if rows else 0.0, "successful_runs": attempted,
               "created_utc": stamp, "llama_cli": str(cli), "extra_args": extra}
    (args.results_dir / f"{stem}-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
