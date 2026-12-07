"""Download the public OpenAI GSM8K main train/test Parquet files."""
from pathlib import Path
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FILES = {
    "train": "main/train-00000-of-00001.parquet",
    "test": "main/test-00000-of-00001.parquet",
}


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for split, filename in FILES.items():
        target = DATA / f"{split}.parquet"
        if target.exists():
            print(f"Already present: {target}")
            continue
        downloaded = hf_hub_download(
            repo_id="openai/gsm8k", repo_type="dataset", filename=filename,
            local_dir=DATA / "hf-cache",
        )
        source = Path(downloaded)
        target.parent.mkdir(parents=True, exist_ok=True)
        source.replace(target)
        print(f"Saved {split}: {target}")


if __name__ == "__main__":
    main()
