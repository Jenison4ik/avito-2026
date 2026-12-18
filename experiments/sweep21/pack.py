import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

folder = Path("outputs/checkpoints/sweep21/upload")
(folder / "data/processed/span_ranking").mkdir(exist_ok=True, parents=True)
shutil.copy("models/ruBert-base/config.json", folder)
for s in ("train", "val"):
    src = Path("data/processed")
    dst = folder / "data/processed"
    shutil.copy(src / f"{s}.npz", dst)
    raw = (src / f"{s}.jsonl").read_bytes()
    d = dict(np.load(src / "span_ranking" / f"{s}.npz"))
    assert str(d["examples_sha256"]) == hashlib.sha256(raw).hexdigest()
    rows = [json.loads(l) for l in raw.splitlines()]
    b = "".join(
        json.dumps(
            dict(
                vertical=r["vertical"],
                target="NONE" if r["target"] == "NONE" else "PRICE",
                chat_id=str(i),
            )
        )
        + "\n"
        for i, r in enumerate(rows)
    ).encode()
    (dst / f"{s}.jsonl").write_bytes(b)
    d["examples_sha256"] = np.array(hashlib.sha256(b).hexdigest())
    np.savez_compressed(dst / "span_ranking" / f"{s}.npz", **d)
