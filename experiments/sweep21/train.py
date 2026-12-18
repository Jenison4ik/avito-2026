import copy
import hashlib
import json
import math
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, get_cosine_schedule_with_warmup

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "ruBert-base"
SEED = 42
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 12
MAX_WINDOWS = 32

TOP_ENCODER_LR = 2.5e-5
LLRD_DECAY = 0.92
HEAD_LR = 1.5e-4
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.1

FOCAL_GAMMA = 1.0
RDROP_ALPHA = 0.5

VERTICALS = ("Goods", "Transport", "Realty", "Services")
VERTICAL_TO_ID = {v: i for i, v in enumerate(VERTICALS)}
HEAD_SIZE = 128
MAX_SPAN_TOKENS = 24

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BFLOAT16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
INPUT_KEYS = ("input_ids", "attention_mask", "token_type_ids")


def load_split(split):
    content = (DATA_DIR / f"{split}.jsonl").read_bytes()
    examples = [json.loads(line) for line in content.split(b"\n") if line]
    with np.load(DATA_DIR / f"{split}.npz", allow_pickle=False) as archive:
        windows = {
            key: archive[key] for key in (*INPUT_KEYS, "example_index", "cls_index")
        }
    with np.load(
        DATA_DIR / "span_ranking" / f"{split}.npz", allow_pickle=False
    ) as archive:
        spans = dict(archive)
    if (
        str(spans["examples_sha256"]) != hashlib.sha256(content).hexdigest()
        or int(spans["max_span_tokens"]) != MAX_SPAN_TOKENS
    ):
        raise ValueError(f"{split}: пересоберите кандидатов через ноутбук 05.")
    example_ids = windows["example_index"]
    assert np.all(example_ids[1:] >= example_ids[:-1])
    counts = np.bincount(example_ids, minlength=len(examples))
    assert counts.size == len(examples)
    if split != "train":
        assert np.all(counts > 0)
    boundaries = np.r_[0, counts.cumsum()]
    return examples, windows, spans, boundaries


def collate_dialogues(indices, dataset):
    examples, windows, spans, boundaries = dataset
    rows, occurrences, span_groups, gold_flags = [], [], [], []
    none_gold, dialogue_verts, window_verts = [], [], []
    windows_seen = 0
    spans_seen = 0
    for group, index in enumerate(indices):
        left, right = boundaries[index : index + 2]
        n_win = right - left
        v_id = VERTICAL_TO_ID[examples[index]["vertical"]]
        rows.extend(range(left, right))
        window_verts.extend([v_id] * n_win)
        dialogue_verts.append(v_id)
        occurrence_left, occurrence_right = spans["occurrence_offsets"][
            index : index + 2
        ]
        span_left, span_right = spans["span_offsets"][index : index + 2]
        occurrence = spans["occurrences"][occurrence_left:occurrence_right].copy()
        occurrence[:, 0] += windows_seen - left
        occurrence[:, 3] += spans_seen
        occurrences.append(occurrence)
        span_groups.append(np.full(span_right - span_left, group, dtype=np.int64))
        gold_flags.append(spans["gold"][span_left:span_right])
        none_gold.append(examples[index].get("target", "NONE") == "NONE")
        windows_seen += n_win
        spans_seen += span_right - span_left

    rows = np.asarray(rows)
    width = int(windows["attention_mask"][rows].sum(axis=1).max())
    inputs = {
        key: torch.as_tensor(windows[key][rows, :width], dtype=torch.long)
        for key in INPUT_KEYS
    }
    return (
        inputs,
        torch.as_tensor(windows["cls_index"][rows], dtype=torch.long),
        torch.as_tensor(window_verts, dtype=torch.long),
        torch.as_tensor(dialogue_verts, dtype=torch.long),
        torch.from_numpy(np.concatenate(occurrences).astype(np.int64)),
        torch.from_numpy(np.concatenate(span_groups)),
        torch.from_numpy(np.concatenate(gold_flags)),
        torch.tensor(none_gold),
        indices,
    )


class SpanRankerV2(nn.Module):
    def __init__(
        self,
        encoder,
        num_verticals=4,
        max_span_tokens=MAX_SPAN_TOKENS,
        head_size=HEAD_SIZE,
    ):
        super().__init__()
        self.encoder = encoder
        self.layer_weights = nn.Parameter(torch.zeros(4))
        self.projection = nn.Linear(encoder.config.hidden_size, head_size)
        self.width_emb = nn.Embedding(max_span_tokens, 16)
        self.vert_emb = nn.Embedding(num_verticals, 16)

        self.span_proj = nn.Sequential(
            nn.Linear(4 * head_size + 32, head_size),
            nn.LayerNorm(head_size),
            getattr(nn, cfg["activation"])(),
        )
        self.span_dropouts = nn.ModuleList(
            [nn.Dropout(p * cfg["drop"]) for p in (0.1, 0.2, 0.3, 0.4, 0.5)]
        )
        self.span_out = nn.Linear(head_size, 1)

        self.none_proj = nn.Sequential(
            nn.Linear(head_size + 16, head_size // 2),
            nn.LayerNorm(head_size // 2),
            getattr(nn, cfg["activation"])(),
        )
        self.none_dropouts = nn.ModuleList(
            [nn.Dropout(p * cfg["drop"]) for p in (0.1, 0.2, 0.3, 0.4, 0.5)]
        )
        self.none_out = nn.Linear(head_size // 2, 1)

    def forward(self, inputs, cls_positions, window_verts, occurrences, span_count):
        outputs = self.encoder(**inputs, output_hidden_states=True)
        last4 = torch.stack(outputs.hidden_states[-4:], dim=0)
        weights = torch.softmax(self.layer_weights, dim=0).view(4, 1, 1, 1)
        hidden = (last4 * weights).sum(dim=0)
        states = self.projection(hidden)

        if not span_count:
            return states.reshape(-1)[:0].float()

        window, start, end, unique_span = occurrences.unbind(dim=1)
        cls = states[torch.arange(states.shape[0], device=states.device), cls_positions]
        prefix = torch.cat(
            (
                states.new_zeros(states.shape[0], 1, states.shape[2]),
                states.float().cumsum(dim=1),
            ),
            dim=1,
        )
        lengths = end - start + 1
        average = (prefix[window, end + 1] - prefix[window, start]) / lengths.unsqueeze(
            1
        )

        w_emb = self.width_emb(
            (lengths - 1).clamp(0, self.width_emb.num_embeddings - 1)
        )
        v_emb_win = self.vert_emb(window_verts)
        v_emb_occ = v_emb_win[window]

        span_feat = torch.cat(
            (
                states[window, start],
                states[window, end],
                average.to(states.dtype),
                cls[window],
                w_emb,
                v_emb_occ,
            ),
            dim=1,
        )
        h_span = self.span_proj(span_feat)
        span_logits = (
            torch.stack([self.span_out(d(h_span)) for d in self.span_dropouts], dim=0)
            .mean(dim=0)
            .squeeze(1)
            .float()
        )

        h_none = self.none_proj(torch.cat((cls, v_emb_win), dim=1))
        none_logits = (
            torch.stack([self.none_out(d(h_none)) for d in self.none_dropouts], dim=0)
            .mean(dim=0)
            .squeeze(1)
            .float()
        )

        scores = span_logits - none_logits[window]
        return scores.new_full((span_count,), -torch.inf).scatter_reduce(
            0,
            unique_span,
            scores,
            reduce="amax",
            include_self=True,
        )


def grouped_logsumexp(scores, groups, count):
    maxima = scores.new_full((count,), -torch.inf).scatter_reduce(
        0,
        groups,
        scores.detach(),
        reduce="amax",
        include_self=True,
    )
    terms = (scores - maxima[groups]).exp()
    sums = scores.new_zeros(count).scatter_add(0, groups, terms)
    return maxima + sums.clamp_min(torch.finfo(sums.dtype).tiny).log()


def ranking_loss(
    scores, span_groups, gold_flags, none_gold, dialogue_verts=None, focal_gamma=0.0
):
    count = len(none_gold)
    dialogue_ids = torch.arange(count, device=scores.device)
    all_scores = torch.cat((scores, scores.new_zeros(count)))
    all_groups = torch.cat((span_groups, dialogue_ids))
    gold = torch.cat((gold_flags, none_gold))
    log_total = grouped_logsumexp(all_scores, all_groups, count)
    log_gold = grouped_logsumexp(all_scores[gold], all_groups[gold], count)
    valid = torch.isfinite(log_gold)
    nll = log_total[valid] - log_gold[valid]
    if focal_gamma > 0.0:
        p_gold = (-nll).exp().detach().clamp(0.0, 1.0)
        nll = ((1.0 - p_gold) ** focal_gamma) * nll
    if dialogue_verts is not None:
        # Scores are relative to NONE (logit zero).
        best = scores.new_full((count,), -40.0).scatter_reduce(
            0, span_groups, scores, reduce="amax"
        )
        penalty = torch.where(
            none_gold,
            cfg["fp"] * nn.functional.softplus(best),
            cfg["fn"] * nn.functional.softplus(-log_gold.masked_fill(~valid, 0)),
        )
        nll = (nll + penalty[valid]) * weights[dialogue_verts, (~none_gold).long()][
            valid
        ]
    return nll.sum(), valid.sum()


def rdrop_kl(scores1, scores2, span_groups, count):
    dialogue_ids = torch.arange(count, device=scores1.device)
    all_groups = torch.cat((span_groups, dialogue_ids))
    all1 = torch.cat((scores1, scores1.new_zeros(count)))
    all2 = torch.cat((scores2, scores2.new_zeros(count)))
    log_p1 = all1 - grouped_logsumexp(all1, all_groups, count)[all_groups]
    log_p2 = all2 - grouped_logsumexp(all2, all_groups, count)[all_groups]
    p1 = log_p1.exp()
    p2 = log_p2.exp()
    kl_elem = 0.5 * (p1 * (log_p1 - log_p2) + p2 * (log_p2 - log_p1))
    return kl_elem.sum()


def exact_price_f1(frame):
    predicted = frame["target_price"].ne("NONE")
    actual = frame["target"].ne("NONE")
    correct = predicted & actual & frame["target_price"].eq(frame["target"])
    counts = (
        frame.assign(C=correct, P=predicted, T=actual)
        .groupby("vertical")[["C", "P", "T"]]
        .sum()
    )
    counts = counts.reindex(VERTICALS, fill_value=0)
    denominator = counts["P"] + counts["T"]
    counts["F1"] = (2 * counts["C"] / denominator.where(denominator.gt(0))).fillna(0)
    return counts


def decode_batch(scores, indices, dataset):
    examples, _, spans, windows = dataset
    cursor = 0
    for index in indices:
        example = examples[index]
        left, right = spans["span_offsets"][index : index + 2]
        candidates = spans["char_positions"][left:right]
        local_scores = scores[cursor : cursor + len(candidates)]
        cursor += len(candidates)
        k = (
            int(local_scores.argmax())
            if len(local_scores) and local_scores.max() > 0
            else -1
        )
        a, b = map(int, candidates[k]) if k >= 0 else (-1, -1)
        pred = "NONE" if k < 0 else ("PRICE" if spans["gold"][left + k] else "WRONG")
        yield dict(
            chat_id=example["chat_id"],
            vertical=example["vertical"],
            target=example["target"],
            target_price=pred,
            start=a,
            end=b,
        )
    assert cursor == len(scores)


@torch.inference_mode()
def evaluate(model, loader, dataset, expected_idx):
    model.eval()
    total_loss = torch.zeros((), device=DEVICE)
    seen = torch.zeros((), dtype=torch.long, device=DEVICE)
    rows = []
    for batch in loader:
        inputs, cls, win_verts, dlg_verts, occ, groups, gold, none_gold, indices = batch
        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
        with torch.autocast(
            device_type=DEVICE.type, dtype=torch.bfloat16, enabled=USE_BFLOAT16
        ):
            scores = model(
                inputs,
                cls.to(DEVICE),
                win_verts.to(DEVICE),
                occ.to(DEVICE),
                len(groups),
            )
        loss, valid = ranking_loss(
            scores, groups.to(DEVICE), gold.to(DEVICE), none_gold.to(DEVICE)
        )
        total_loss += loss
        seen += valid
        rows.extend(decode_batch(scores.cpu().numpy(), indices, dataset))
    assert [row["chat_id"] for row in rows] == [
        dataset[0][i]["chat_id"] for i in expected_idx
    ]
    frame = pd.DataFrame(rows)
    return frame, exact_price_f1(frame), total_loss.item() / max(seen.item(), 1)


def build_optimizer(model):
    num_layers = model.encoder.config.num_hidden_layers
    param_groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_decay = (
            name.endswith(".bias") or "LayerNorm" in name or "layer_weights" in name
        )
        wd = 0.0 if no_decay else WEIGHT_DECAY
        if not name.startswith("encoder."):
            lr = HEAD_LR
        elif name.startswith("encoder.encoder.layer."):
            layer_idx = int(name.split(".")[3])
            lr = TOP_ENCODER_LR * (LLRD_DECAY ** (num_layers - 1 - layer_idx))
        else:
            lr = TOP_ENCODER_LR * (LLRD_DECAY**num_layers)
        key = (round(lr, 10), wd)
        param_groups.setdefault(key, []).append(param)
    groups = [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in sorted(param_groups.items())
    ]
    return torch.optim.AdamW(groups, fused=True)


def train_epoch():
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=DEVICE)
    total_valid = torch.zeros((), dtype=torch.long, device=DEVICE)
    accumulated = torch.zeros_like(total_valid)

    for step, batch in enumerate(train_loader, start=1):
        inputs, cls, win_verts, dlg_verts, occ, groups, gold, none_gold, _ = batch
        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
        cls = cls.to(DEVICE)
        win_verts = win_verts.to(DEVICE)
        dlg_verts = dlg_verts.to(DEVICE)
        occ = occ.to(DEVICE)
        groups = groups.to(DEVICE)
        gold = gold.to(DEVICE)
        none_gold = none_gold.to(DEVICE)

        with torch.autocast(
            device_type=DEVICE.type, dtype=torch.bfloat16, enabled=USE_BFLOAT16
        ):
            scores1 = model(inputs, cls, win_verts, occ, len(groups))
            if RDROP_ALPHA > 0.0:
                scores2 = model(inputs, cls, win_verts, occ, len(groups))

        loss1, valid = ranking_loss(
            scores1,
            groups,
            gold,
            none_gold,
            dialogue_verts=dlg_verts,
            focal_gamma=FOCAL_GAMMA,
        )
        if RDROP_ALPHA > 0.0:
            loss2, _ = ranking_loss(
                scores2,
                groups,
                gold,
                none_gold,
                dialogue_verts=dlg_verts,
                focal_gamma=FOCAL_GAMMA,
            )
            kl = rdrop_kl(scores1, scores2, groups, len(none_gold))
            loss = 0.5 * (loss1 + loss2) + RDROP_ALPHA * kl
        else:
            loss = loss1

        loss.backward()
        total += loss.detach()
        total_valid += valid
        accumulated += valid

        if step in update_steps:
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(accumulated.clamp_min(1))
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()

            optimizer.zero_grad(set_to_none=True)
            accumulated.zero_()

        if step % 250 == 0:
            print(
                f"  {step}/{len(train_loader)} батчей · train loss {total.item() / max(total_valid.item(), 1):.4f}",
                flush=True,
            )

    return total.item() / max(total_valid.item(), 1)


def grid():
    # Five loss variants, three head activations, two regularization levels.
    for mode, gamma, fp, fn in [
        ("base", 1.0, 0.0, 0.0),
        ("vertical", 1.0, 0.0, 0.0),
        ("joint", 1.0, 0.0, 0.0),
        ("vertical", 0.0, 0.5, 0.25),
        ("joint", 1.0, 0.25, 0.5),
    ]:
        for act in ["GELU", "SiLU", "Mish"]:
            for drop, wd in [(1.0, 0.01), (0.65, 0.05)]:
                yield dict(
                    mode=mode,
                    gamma=gamma,
                    fp=fp,
                    fn=fn,
                    activation=act,
                    drop=drop,
                    wd=wd,
                )


def fit(idx, learn, dev, dataset, epochs):
    global update_steps
    global \
        model, \
        optimizer, \
        scheduler, \
        weights, \
        cfg, \
        train_loader, \
        FOCAL_GAMMA, \
        WEIGHT_DECAY
    cfg = list(grid())[idx]
    FOCAL_GAMMA, WEIGHT_DECAY = cfg["gamma"], cfg["wd"]
    torch.manual_seed(SEED)
    counts = np.zeros((4, 2))
    for i in learn:
        r = train_data[0][i]
        counts[VERTICAL_TO_ID[r["vertical"]], int(r["target"] != "NONE")] += 1
    w = np.ones_like(counts)
    if cfg["mode"] == "base":
        w[3] = 1.5
    elif cfg["mode"] == "vertical":
        w *= np.sqrt(len(learn) / (4 * counts.sum(1, keepdims=True)))
    else:
        w = np.sqrt(len(learn) / (8 * counts.clip(1)))
    if cfg["mode"] != "base":
        w /= np.sum(counts * w) / len(learn)
    weights = torch.tensor(w, device=DEVICE, dtype=torch.float)
    model = SpanRankerV2(copy.deepcopy(base)).to(DEVICE)
    optimizer = build_optimizer(model)
    batches = lambda ids, data, bs: DataLoader(
        ids, batch_size=bs, collate_fn=partial(collate_dialogues, dataset=data)
    )
    val = batches(
        sorted(dev, key=lambda i: length(dataset, i)), dataset, EVAL_BATCH_SIZE
    )
    rng = np.random.default_rng(SEED)
    steps = math.ceil(len(learn) / BATCH_SIZE) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    for ep in range(epochs):
        order = sorted(rng.permutation(learn), key=lambda i: length(train_data, i))
        chunks = [order[i : i + BATCH_SIZE] for i in range(0, len(order), BATCH_SIZE)]
        rng.shuffle(chunks)
        # Keep optimizer steps at 32 dialogues even for multi-window examples.
        micro = []
        update_steps = set()
        for chunk in chunks:
            part = []
            count = 0
            for i in chunk:
                size = int(train_data[3][i + 1] - train_data[3][i])
                if part and count + size > MAX_WINDOWS:
                    micro.append(part)
                    part = []
                    count = 0
                part.append(i)
                count += size
            micro.append(part)
            update_steps.add(len(micro))
        train_loader = DataLoader(
            range(len(train_data[0])),
            batch_sampler=micro,
            collate_fn=partial(collate_dialogues, dataset=train_data),
        )
        loss = train_epoch()
        if not math.isfinite(loss):
            raise ArithmeticError("loss")
        frame, scores, nll = evaluate(model, val, dataset, list(val.dataset))
        row = dict(
            id=idx,
            n=len(learn),
            epoch=ep + 1,
            loss=loss,
            nll=nll,
            macro=float(scores.F1.mean()),
            **scores.F1.to_dict(),
            **cfg,
        )
        history.append(row)
        print(row, flush=True)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    if dataset is val_data:
        frame.to_csv(out / "pred.csv", index=False)
        torch.save(model.state_dict(), out / "best.pt")
    del model, optimizer, scheduler
    return row["macro"]


def length(data, i):
    l, r = data[3][i : i + 2]
    return int(data[1]["attention_mask"][l:r].sum())


def sweep(outdir, commit):
    global base, history, out, train_data, val_data, train_idx, val_idx
    assert DEVICE.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(SEED)
    train_data = load_split("train")
    val_data = load_split("val")
    train_idx = np.flatnonzero(np.diff(train_data[3]) > 0)
    val_idx = np.arange(len(val_data[0]))
    out = Path(outdir)
    out.mkdir(exist_ok=False, parents=True)
    history = []
    base = AutoModel.from_pretrained(
        MODEL_DIR, local_files_only=True, add_pooling_layer=False
    )
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    strata = {}
    for i in train_idx:
        r = train_data[0][i]
        strata.setdefault((r["vertical"], r["target"] == "NONE"), []).append(i)
    dev = []
    learn = []
    for group in strata.values():
        rng.shuffle(group)
        split = round(0.15 * len(group))
        dev.extend(group[:split])
        learn.extend(group[split:])
    rng.shuffle(learn)
    ids = list(range(30))
    start = perf_counter()
    for size, epochs, keep in [(4096, 1, 5), (len(learn), 2, 1)]:
        results = {}
        for idx in ids:
            results[idx] = fit(idx, learn[:size], dev, train_data, epochs)
            commit()
            print("elapsed", round(perf_counter() - start), flush=True)
        ids = sorted(ids, key=results.get, reverse=True)[:keep]
    fit(ids[0], train_idx, val_idx, val_data, 2)
    commit()


def load_winner(path, config_path, idx, device="cpu"):
    global cfg
    cfg = list(grid())[idx]
    config = AutoConfig.from_pretrained(config_path, local_files_only=True)
    net = SpanRankerV2(AutoModel.from_config(config, add_pooling_layer=False))
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
    return net.to(device).eval()
