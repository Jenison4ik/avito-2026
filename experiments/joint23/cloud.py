import json
from pathlib import Path

import modal

app = modal.App("avito23-qwen4")
vol = modal.Volume.from_name("avito23-q4-c93e56b", create_if_missing=True)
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


previous = modal.Volume.from_name("avito20-span-y2bdg2")
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.15.0", "transformers==5.27.1", "peft==0.22.0", "accelerate==1.16.0"
)


@app.function(image=image, timeout=300)
def check():
    from transformers import Qwen4MoeForConditionalGeneration

    print("ready")


@app.function(
    image=image,
    gpu="B200",
    volumes={"/work": vol, "/prev": previous},
    timeout=3620,
    scaledown_window=2,
    max_containers=1,
    retries=0,
    cpu=6,
    memory=65536,
)
def train():
    import torch, random, gzip, time, math
    from torch import nn
    import torch.nn.functional as F
    from transformers import Qwen4MoeForConditionalGeneration, BertModel, BertConfig

    from peft import get_peft_model, LoraConfig, get_peft_model_state_dict

    start = time.monotonic()

    def elapsed():
        return round(time.monotonic() - start, 2)

    torch.manual_seed(42)
    rng = random.Random(42)
    root = Path("/work")
    out = root / "run"
    out.mkdir(exist_ok=True)
    data = root / "inputs"

    def read(name):
        with gzip.open(data / (name + ".gz"), "rt") as f:
            return json.load(f)

    tr = [
        r
        for r in read("train")
        if r[3]
        and len(r[0]) <= 512
        and r[2]
        and all(not j or r[1][j - 1][4] >= 0 for j in r[2])
    ]
    va = read("val")
    print(torch.cuda.get_device_name(), len(tr), len(va), flush=True)
    full, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        root / "q4",
        local_files_only=True,
        use_kernels=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        experts_implementation="grouped_mm",
        device_map={"": 0},
        output_loading_info=True,
    )
    assert not [k for k in info["missing_keys"] if "language_model" in k], str(
        info["missing_keys"]
    )[:500]
    base = full.model.language_model
    del full
    net = get_peft_model(
        base,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=["out_proj", "in_proj_qkv", "q_proj", "v_proj"],
            layers_pattern="layers",
            layers_to_transform=list(range(32, 40)),
        ),
    )
    net.train()
    net.print_trainable_parameters()
    assert {
        int(k.split("layers.")[1].split(".")[0])
        for k, p in net.named_parameters()
        if p.requires_grad
    } == set(range(32, 40))
    assert all("lora_" in k for k, p in net.named_parameters() if p.requires_grad)
    print("loaded", elapsed(), torch.cuda.memory_allocated() / 2**30, flush=True)
    d = base.config.hidden_size
    head = nn.ModuleDict(
        dict(
            proj=nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 384)),
            none=nn.Linear(128, 1),
            width=nn.Embedding(25, 128),
            left=nn.Embedding(16, 128),
            right=nn.Embedding(16, 128),
            score=nn.Sequential(
                nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1)
            ),
        )
    ).cuda()
    bert = BertModel(
        BertConfig.from_json_file(str(data / "config.json")), add_pooling_layer=False
    )
    state = torch.load(Path("/prev/bert.bin"), map_location="cpu", weights_only=True)
    bert.load_state_dict(
        {
            k[5:]: v
            for k, v in state.items()
            if k.startswith("bert.") and not k.startswith("bert.pooler.")
        }
    )
    bert.requires_grad_(True).cuda()
    bh = nn.ModuleDict(
        dict(
            projection=nn.Linear(768, 128),
            width_emb=nn.Embedding(24, 16),
            vert_emb=nn.Embedding(4, 16),
            span_proj=nn.Sequential(nn.Linear(544, 128), nn.LayerNorm(128), nn.GELU()),
            span_out=nn.Linear(128, 1),
            none_proj=nn.Sequential(nn.Linear(144, 64), nn.LayerNorm(64), nn.GELU()),
            none_out=nn.Linear(64, 1),
        )
    )
    bh.register_parameter("layer_weights", nn.Parameter(torch.zeros(4)))
    bh.cuda()
    del state
    fusion = nn.ModuleDict(
        dict(
            b=nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 256)),
            q=nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 256)),
            gate=nn.Linear(512, 256),
            score=nn.Sequential(
                nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1)
            ),
            mix=nn.Linear(512, 1),
        )
    ).cuda()
    nn.init.zeros_(fusion.mix.weight)
    nn.init.zeros_(fusion.mix.bias)

    def params(m):
        return [p for p in m.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(
        [
            dict(params=params(bert), lr=2.5e-5),
            dict(params=params(net), lr=1e-4),
            dict(params=params(bh) + params(head), lr=6e-4),
            dict(params=params(fusion), lr=5e-4),
        ],
        fused=True,
    )

    def gpu(x):
        return torch.tensor(x, device="cuda", dtype=torch.long)

    def forward(batch):
        ids, spans, _, windows, verts = zip(*batch)
        n = len(batch)
        m = 64 * math.ceil(max(map(len, ids)) / 64)
        k = max(1, max(map(len, spans)))
        lengths = gpu(list(map(len, ids)))
        ii = torch.arange(n, device="cuda")
        idx = ii[:, None]

        h = net(
            input_ids=gpu([x + [0] * (m - len(x)) for x in ids]),
            # Right-padded causal model. Only real token positions are read.
            use_cache=False,
        ).last_hidden_state
        l, r, q = head.proj(h.float()).chunk(3, -1)
        q = q[ii, lengths - 1]
        a, b, x, y, w, s, e = gpu([z + [[0] * 7] * (k - len(z)) for z in spans]).unbind(
            -1
        )
        z = (
            l[idx, a]
            + r[idx, b]
            + q[:, None]
            + 0.15
            * (
                head.width(b - a)
                + head.left(x.clamp(0, 15))
                + head.right(y.clamp(0, 15))
            )
        )
        qs = head.score(z).squeeze(-1) - head.none(q)
        flat = [item for win in windows for item in win]
        M = max(len(t) for t, _ in flat)
        pos = torch.arange(M, device="cuda")[None, :]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = bert(
                input_ids=gpu([t + [0] * (M - len(t)) for t, _ in flat]),
                attention_mask=(pos < gpu([len(t) for t, _ in flat])[:, None]).long(),
                token_type_ids=(pos >= gpu([j for _, j in flat])[:, None]).long(),
                output_hidden_states=True,
            ).hidden_states
        st = bh.projection(
            sum(
                weight * t.float()
                for weight, t in zip(bh.layer_weights.softmax(0), hs[-4:])
            )
        )
        wi = (
            w.clamp_min(0)
            + (gpu(list(map(len, windows))).cumsum(0) - gpu(list(map(len, windows))))[
                :, None
            ]
        )
        pre = torch.cat([torch.zeros_like(st[:, :1]), st.cumsum(1)], 1)
        av = (pre[wi, e + 1] - pre[wi, s]) / (e - s + 1).unsqueeze(-1)
        cls = st[wi, 0]
        v = bh.vert_emb(gpu(verts))[:, None].expand(-1, k, -1)
        g = bh.span_proj(
            torch.cat(
                [st[wi, s], st[wi, e], av, cls, bh.width_emb((e - s).clamp(0, 23)), v],
                -1,
            )
        )
        bs = (
            bh.span_out(g) - bh.none_out(bh.none_proj(torch.cat([cls, v], -1)))
        ).squeeze(-1)
        valid = (
            torch.arange(k, device="cuda")[None, :]
            < gpu(list(map(len, spans)))[:, None]
        )

        def pack(score, ok=valid):
            return torch.cat([score.new_zeros(n, 1), score.masked_fill(~ok, -1e9)], 1)

        def combine(B, Q, U, V):
            ub, uq = fusion.b(B), fusion.q(Q)
            pair = torch.cat([ub, uq], -1)
            t = fusion.gate(pair).sigmoid()
            alpha = fusion.mix(pair).sigmoid().squeeze(-1)
            avg = alpha * U + (1 - alpha) * V
            gated = avg + fusion.score(t * ub + (1 - t) * uq).squeeze(-1)
            return pack(torch.where(w >= 0, gated, V)), alpha

        gated, cat = combine(g, z, bs, qs)
        result = dict(
            gate=gated,
            alpha=cat,
            bert=pack(bs, valid & (w >= 0)),
            qwen=pack(qs),
            avg=pack(torch.where(w >= 0, (bs + qs) * 0.5, qs)),
        )
        return result

    def groups(rows):
        order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
        i = 0
        while i < len(order):
            n = min(48, len(order) - i)
            while n > 1 and (
                n * len(rows[order[i + n - 1]][0]) > 8192
                or n * max(len(rows[j][1]) for j in order[i : i + n]) > 110000
            ):
                n = max(1, int(n * 0.8))
            yield order[i : i + n]
            i += n

    batches = list(groups(tr))
    rng.shuffle(batches)
    all_params = [p for group in opt.param_groups for p in group["params"]]
    history = []
    epochs = 2
    steps = len(batches) * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda i: min(
            (i + 1) / (0.08 * steps), max(0.05, (steps - i) / (0.92 * steps))
        ),
    )

    def save():
        torch.save(
            dict(
                bert=bert.state_dict(),
                bh=bh.state_dict(),
                head=head.state_dict(),
                fusion=fusion.state_dict(),
                lora=get_peft_model_state_dict(net),
            ),
            out / "joint.pt",
        )
        (out / "history.json").write_text(json.dumps(history))
        vol.commit()

    i = 0
    active_start = 32
    retries = 0
    skipped = 0
    for epoch in range(2):
        if epoch >= epochs:
            break
        if epoch:
            rng.shuffle(batches)
        pending = list(reversed(batches))
        while pending:
            ids = pending.pop()
            if elapsed() > 2860:
                break
            batch = [tr[j] for j in ids]
            opt.zero_grad(set_to_none=True)
            res = forward(batch)
            good = torch.zeros_like(res["gate"], dtype=torch.bool)
            pairs = [(j, g) for j, row in enumerate(batch) for g in row[2]]
            good[tuple(gpu(pairs).T.unbind())] = True

            def loss(key):
                v = res[key]
                return (v.logsumexp(1) - v.masked_fill(~good, -1e9).logsumexp(1)).mean()

            gate = res["gate"]
            gold = gate.masked_fill(~good, -1e9).logsumexp(1)
            penalty = torch.where(
                good[:, 0],
                0.5 * F.softplus(gate[:, 1:].amax(1)),
                0.25 * F.softplus(-gold),
            ).mean()
            rank = loss("gate")
            main = rank + penalty
            lb, lq = loss("bert"), loss("qwen")
            total = main + 0.15 * (lb + lq)
            if i == 0:
                probes = [
                    bert.encoder.layer[-1].attention.self.query.weight,
                    next(
                        p
                        for name, p in net.named_parameters()
                        if "layers.39." in name and "lora_B" in name
                    ),
                    fusion.gate.weight,
                ]
                grads = [
                    g.norm().item()
                    for g in torch.autograd.grad(main, probes, retain_graph=True)
                ]
                assert all(math.isfinite(g) and g > 0 for g in grads), grads
                print("main gradients", grads, flush=True)
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                all_params, 1.0, error_if_nonfinite=False
            )
            if not torch.isfinite(norm):
                print("retry", i, len(ids), total.item(), flush=True)
                retries += 1
                if len(ids) > 1:
                    mid = len(ids) // 2
                    pending.extend([ids[mid:], ids[:mid]])
                else:
                    skipped += 1
                if skipped > 50 or retries > 400:
                    raise RuntimeError("unstable gradients")
                continue
            opt.step()
            sched.step()
            i += 1
            history.append(
                dict(
                    probes=grads,
                    retries=retries,
                    skipped=skipped,
                    active_start=active_start,
                    epoch=epoch + 1,
                    step=i,
                    n=len(ids),
                    total=total.item(),
                    rank=rank.item(),
                    penalty=penalty.item(),
                    bert=lb.item(),
                    qwen=lq.item(),
                    grad=norm.item(),
                    sec=elapsed(),
                    peak=torch.cuda.max_memory_allocated() / 2**30,
                )
            )
            if i <= 3 or i % 25 == 0:
                print(history[-1], len(batches), flush=True)
            if i == 12:
                approx = (elapsed() - history[2]["sec"]) / 9
                if approx * steps > 2750 - elapsed():
                    epochs = 1
                    steps = len(batches)
                print("seconds per step", approx, "epochs", epochs, flush=True)
        save()
        if elapsed() > 2860:
            break
    opt.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    for m in [net, head, bh, bert, fusion]:
        m.eval()

    @torch.no_grad()
    def predict(rows, name):
        preds = [None] * len(rows)
        for j, ids in enumerate(groups(rows)):
            res = forward([rows[i] for i in ids])
            if not torch.isfinite(res["gate"]).all():
                for local, index in enumerate(ids):
                    if not torch.isfinite(res["gate"][local]).all():
                        print("retry prediction", name, index, flush=True)
                        single = forward([rows[index]])
                        if not torch.isfinite(single["gate"]).all():
                            raise RuntimeError("invalid prediction")
                        for key in ("gate", "bert", "qwen", "avg"):
                            res[key][local, : single[key].size(1)] = single[key][0]
            for i, vals in zip(
                ids,
                torch.stack(
                    [res[k].argmax(1) for k in ("gate", "bert", "qwen", "avg")], 1
                ).tolist(),
            ):
                preds[i] = vals
            if j % 30 == 0:
                print(name, j, elapsed(), flush=True)
        (out / (name + ".json")).write_text(json.dumps(preds))
        vol.commit()

    predict(va, "val")
    predict(read("test"), "test")
    print("done", elapsed(), flush=True)
