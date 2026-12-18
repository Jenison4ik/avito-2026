import json
from pathlib import Path

import modal

app = modal.App("avito22-qwen4")
vol = modal.Volume.from_name("avito22-q4-c93e56b", create_if_missing=True)
model = "Qwen/Qwen4-35B-A3B"
rev = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


@app.function(
    image=modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=1.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"}),
    volumes={"/cache": vol},
    cpu=4,
    memory=16384,
    timeout=1400,
    max_containers=1,
)
def fetch():
    from huggingface_hub import snapshot_download

    snapshot_download(model, revision=rev, local_dir="/cache/q4", max_workers=6)
    vol.commit()
    print(
        "downloaded",
        sum(p.stat().st_size for p in Path("/cache/q4").glob("*.safetensors")),
    )


image = (
    modal.Image.from_registry("vllm/vllm-openai:qwen4")
    .entrypoint([])
    .run_commands("echo $PATH; which python3; python3 -V; python3 -c 'import importlib.util; print(importlib.util.find_spec(\"vllm\"))'; if ! command -v python; then ln -s $(which python3) /usr/local/bin/python; fi")
    .env({"VLLM_WORKER_MULTIPROC_METHOD": "spawn", "HF_HUB_OFFLINE": "1"})
)


@app.function(image=image, timeout=300, max_containers=1)
def check():
    import vllm

    print(vllm.__version__)


@app.function(
    image=image,
    gpu="B200",
    timeout=2100,
    cpu=6,
    memory=49152,
    max_containers=1,
    retries=0,
    volumes={"/cache": vol},
)
def experiment():
    import math

    import torch
    import torch.nn.functional as F
    from vllm import LLM, SamplingParams

    folder = Path("/cache")
    records = json.loads((folder / "inputs.json").read_bytes())
    db = folder / "votes.json"
    if not db.exists():
        llm = LLM(
            model="/cache/q4",
            tokenizer="/cache/q4/tokenizer-compat",
            skip_tokenizer_init=True,
            language_model_only=True,
            max_model_len=4096,
            gpu_memory_utilization=0.86,
            max_num_seqs=64,
            enforce_eager=True,
            enable_prefix_caching=True,
            trust_remote_code=False,
        )
        votes = []
        for start in range(0, len(records), 500):
            data = records[start : start + 500]
            ps = [
                SamplingParams(
                    temperature=0,
                    max_tokens=1,
                    detokenize=False,
                    allowed_token_ids=list(range(15, 15 + len(d["s"]))),
                )
                for d in data
            ]
            reply = llm.generate(
                [dict(prompt_token_ids=d["ids"]) for d in data], ps, use_tqdm=False
            )
            votes.extend([int(x.outputs[0].token_ids[0]) - 15 for x in reply])
            print("processed", len(votes), flush=True)
        db.write_text(json.dumps(votes))
        vol.commit()
    votes = json.loads(db.read_text())
    features = []
    labels = []
    mask = []
    for r, vote in zip(records, votes, strict=True):
        assert 0 <= vote < len(r["s"])
        best = [max(range(len(r["s"])), key=lambda i: r["s"][i][k]) for k in range(3)]
        rows = []
        for i, s in enumerate(r["s"]):
            rows.append(
                [max(-5, min(5, w / 4)) for w in s]
                + [float(i == j) for j in best]
                + [float(i == 0), float(i == vote), float(vote == 0)]
                + [float(r["v"] == k) for k in range(4)]
            )
        features.append(rows + [[0.0] * 13] * (6 - len(rows)))
        mask.append([i >= len(rows) for i in range(6)])
        labels.append(r["y"] if r["split"] == "train" else -1)
    x = torch.tensor(features, device="cuda")
    y = torch.tensor(labels, device="cuda")
    pad = torch.tensor(mask, device="cuda")
    result = {"votes": votes, "runs": {}}
    for name, q, fp, fn in [
        ("base", False, 0.0, 0.0),
        ("q4", True, 0.0, 0.0),
        ("asym", True, 0.5, 0.25),
        ("base_asym", False, 0.5, 0.25),
    ]:
        torch.manual_seed(42)
        net = torch.nn.Sequential(
            torch.nn.Linear(13, 24), torch.nn.GELU(), torch.nn.Linear(24, 1)
        ).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=0.03)
        data = x.clone()
        if not q:
            data[:, :, 7:9] = 0
        curve = []
        for epoch in range(101):
            z = net(data).squeeze(-1).masked_fill(pad, -1e4)
            if epoch == 100:
                break
            ok = y >= 0
            raw = F.cross_entropy(z[ok], y[ok])
            margin = z[:, 1:].logsumexp(1) - z[:, 0]
            extra = torch.where(
                y == 0, fp * F.softplus(margin), fn * F.softplus(-margin)
            )
            loss = raw + extra[ok].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            curve.append([raw.item(), loss.item()])
        assert math.isfinite(curve[-1][1])
        result["runs"][name] = dict(
            pred=z.argmax(1).tolist(),
            loss=curve,
            state={k: v.tolist() for k, v in net.state_dict().items()},
        )
    (folder / "results.json").write_text(json.dumps(result))
    vol.commit()
