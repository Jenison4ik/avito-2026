from pathlib import Path

import modal

app = modal.App("avito21-single")
vol = modal.Volume.from_name("avito20-span-y2bdg2")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.8.0", "transformers==4.56.2", "pandas==2.3.2", "numpy==2.2.6"
    )
    .add_local_file(Path(__file__).with_name("train.py"), "/root/train21.py")
)


@app.function(
    image=image,
    gpu="L40S",
    cpu=2,
    memory=12288,
    timeout=4650,
    max_containers=1,
    retries=0,
    volumes={"/vol": vol},
)
def run():
    import hashlib
    import os
    import shutil
    import sys

    os.chdir("/vol/sweep21a")
    dst = Path("/tmp/bert21")
    dst.mkdir(exist_ok=True)
    shutil.copy("config.json", dst / "config.json")
    weights = dst / "pytorch_model.bin"
    shutil.copy("/vol/bert.bin", weights)
    assert (
        hashlib.sha256(weights.read_bytes()).hexdigest()
        == "6ab6521e029933cfd0731798544bf7d51876905752e760919c94e5eb4e37f851"
    )
    sys.path.insert(0, "/root")
    import train21

    train21.MODEL_DIR = dst
    train21.sweep("/vol/sweep21a/final", vol.commit)
