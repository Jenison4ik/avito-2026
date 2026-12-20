"""Download competition data and model weights into a working project tree."""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent
DATA_URL = (
    "https://stepik.org/media/attachments/lesson/2756239/"
    "%D0%94%D0%B0%D0%BD%D0%BD%D1%8B%D0%B5_%D0%B4%D0%BB%D1%8F_%D0%BA%D0%B0%D0%BD%D0%B4%D0%B8%D0%B4%D0%B0%D1%82%D0%BE%D0%B2.zip"
)
WEIGHTS_REPO = "jnsn4/avito-2026"
RAW = ROOT / "data" / "raw"
NEEDED = [
    RAW / "train.csv",
    RAW / "val.csv",
    RAW / "test.csv",
    ROOT / "models" / "Qwen3.5-4B" / "model.safetensors-00001-of-00002.safetensors",
    ROOT / "models" / "Qwen3.5-4B" / "model.safetensors-00002-of-00002.safetensors",
    ROOT / "models" / "ruBert-base" / "pytorch_model.bin",
    ROOT / "outputs" / "checkpoints" / "init19" / "adapter_model.safetensors",
    ROOT / "outputs" / "checkpoints" / "bert24" / "ro" / "pytorch_model.bin",
    ROOT / "outputs" / "checkpoints" / "hybrid27" / "warm" / "weights.pt",
    ROOT / "outputs" / "checkpoints" / "hybrid27" / "seed28" / "weights.pt",
    ROOT / "outputs" / "checkpoints" / "hybrid27" / "lr28" / "weights.pt",
    ROOT / "outputs" / "checkpoints" / "hybrid27" / "tokenizer" / "tokenizer.json",
    ROOT / "outputs" / "checkpoints" / "presence30" / "best.pt",
    ROOT / "outputs" / "checkpoints" / "fusion20" / "fold0" / "weights.pt",
    ROOT / "outputs" / "checkpoints" / "fusion20" / "fold1" / "weights.pt",
    ROOT / "outputs" / "checkpoints" / "fusion20" / "fold2" / "weights.pt",
    ROOT / "outputs" / "checkpoints" / "ro25" / "fold0" / "epoch2.pt",
    ROOT / "outputs" / "checkpoints" / "ro25" / "fold1" / "epoch2.pt",
    ROOT / "outputs" / "checkpoints" / "ro25" / "fold2" / "epoch2.pt",
    ROOT / "outputs" / "stack32" / "core.npz",
    ROOT / "outputs" / "stack32" / "context.npz",
    ROOT / "outputs" / "stack32" / "binary.npz",
    ROOT / "data" / "processed" / "train.npz",
    ROOT / "data" / "processed" / "val.npz",
    ROOT / "data" / "processed" / "test.npz",
    ROOT / "data" / "processed" / "span_ranking" / "train.npz",
    ROOT / "data" / "processed" / "span_ranking" / "val.npz",
    ROOT / "data" / "processed" / "span_ranking" / "test.npz",
    ROOT / "outputs" / "checkpoints" / "bert24" / "ro" / "data" / "val.npz",
    ROOT / "outputs" / "checkpoints" / "bert24" / "ro" / "data" / "span_ranking" / "val.npz",
]


def data_ready() -> bool:
    return all((RAW / name).is_file() for name in ("train.csv", "val.csv", "test.csv"))


def download_data() -> None:
    if data_ready():
        print("data/raw already has train.csv, val.csv and test.csv")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "data" / "candidate_data.zip"
    print("downloading competition data")
    urlretrieve(DATA_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        for name in ("train.csv", "val.csv", "test.csv"):
            member = next((item for item in zf.namelist() if Path(item).name == name), None)
            if member is None:
                raise SystemExit(f"{name} is missing from the data archive")
            target = RAW / name
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            print("wrote", target.relative_to(ROOT))
    archive.unlink(missing_ok=True)


def download_weights() -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install dependencies first: uv sync") from exc
    print("downloading weights from", WEIGHTS_REPO)
    snapshot_download(
        repo_id=WEIGHTS_REPO,
        repo_type="model",
        local_dir=ROOT,
        ignore_patterns=["README.md", ".gitattributes"],
    )


def check() -> None:
    missing = [str(path.relative_to(ROOT)) for path in NEEDED if not path.is_file()]
    if missing:
        raise SystemExit("Restore incomplete, missing: " + ", ".join(missing))
    print("project is ready: data and weights are in place")


def main() -> None:
    download_data()
    download_weights()
    check()


if __name__ == "__main__":
    sys.exit(main())
