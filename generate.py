"""Run the best local ensemble and write answer.csv."""

from __future__ import annotations

import argparse
import bisect
import gc
import gzip
import hashlib
import json
import math
import os
import sys
import re
import time
from contextlib import nullcontext
from pathlib import Path

# Reduce fragmentation across variable sequence lengths. Respect user settings.
if __name__ == "__main__" and sys.platform == "linux" and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import psutil
import torch
from rich.console import Console
from rich.live import Live
from rich.text import Text
from torch import nn
from transformers import AutoTokenizer
from catboost import CatBoostClassifier, CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parent
ANSWER = ROOT / "answer.csv"
CKPT = ROOT / "outputs" / "checkpoints"
STACK = ROOT / "outputs" / "stack32"
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


console = Console(highlight=False, force_terminal=False if not sys.stdout.isatty() else None)
INTERACTIVE = console.is_terminal and not console.is_dumb_terminal
GIB = 2**30


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return (f"{hours}:" if hours else "") + f"{minutes:02}:{seconds:02}"


def stage(name, title):
    if not INTERACTIVE:
        print(f"STAGE {name}", flush=True)
    console.print(title, style="bold cyan", markup=False)


def batch_progress(dev, total, position):
    """Report batch counts without synchronizing the GPU or changing batch sizes."""
    index, count = position
    process = psutil.Process()
    started = time.monotonic()
    last = -math.inf
    live = Live(console=console, transient=True, auto_refresh=False) if INTERACTIVE else None

    def update(done, size):
        nonlocal last
        now = time.monotonic()
        if done < total:
            if live and now - last < 0.25:
                return
            if not live and done != size and done // 500 == (done - size) // 500:
                return
        last = now
        elapsed = max(now - started, 0.001)
        rate = done / elapsed
        eta = duration((total - done) / rate)
        memory = f"RAM процесса {process.memory_info().rss / GIB:.2f} ГиБ"
        if dev.type == "cuda":
            memory += f"   VRAM PyTorch {torch.cuda.memory_allocated() / GIB:.2f} ГиБ"
        if not live:
            print(f"  {done}/{total} ({100 * done // total}%) | {rate:.1f} диал./с | "
                  f"осталось ~{eta} | {memory}", flush=True)
            return

        width = max(6, min(32, console.width - 35))
        panel = Text()
        for label, current, limit, counter, color in (
            ("Модель", done, total, f"{done}/{total}", "green"),
            ("Ансамбль", (index - 1) * total + done, count * total, f"{index}/{count}", "cyan"),
        ):
            filled = width * current // limit
            panel.append(f"  {label:<10}")
            panel.append("━" * filled, style=color)
            panel.append("─" * (width - filled), style="dim")
            panel.append(f" {100 * current // limit:3}%  ", style="bold")
            panel.append(counter + "\n")
        panel.append(f"  {rate:.1f} диал./с   Прошло {duration(elapsed)}   Осталось ~{eta}\n")
        panel.append("  " + memory, style="dim")
        live.update(panel, refresh=True)

    return live or nullcontext(), update


MULT_MLN = re.compile(r"(?:млн|миллион|мильон|милион|лям|лимон|\bмл\.?\b|\bм\b|(?<=\d)м\b)", re.I)
MULT_THS = re.compile(r"(?:тыс|тысяч|тыщ|т\.?\s*р|тр\b|(?<![^\W\d_])[кk]\b|\bт\.?\b|(?<=\d)т\b|штук|косар)", re.I)


def parse_price_rub(text: str) -> float:
    s = text.strip().lower()
    if not s:
        return math.nan
    # Отделяем группы по три цифры, сохраняя десятичные доли.
    s_norm = re.sub(r"(?<=\d)[\s.,](?=\d{3}(?!\d))", "", s)
    m = re.search(r"(\d+(?:[.,]\d+)?)", s_norm)
    if m:
        val = float(m.group(1).replace(",", "."))
        if MULT_MLN.search(s) and val < 1000:
            val *= 1_000_000.0
        elif MULT_THS.search(s) and val < 100_000:
            val *= 1_000.0
        return val
    if MULT_MLN.search(s):
        return 1_000_000.0
    if MULT_THS.search(s):
        return 1_000.0
    return math.nan


def prepare_dialogue(chat_id, vertical, payload, target=None):
    messages = json.loads(payload)
    parts = []
    buyer_turns = []
    gold_spans = []
    offset = 0
    pattern = None
    if target not in (None, "NONE"):
        left = r"(?<!\d)" if target[0].isdecimal() else ""
        right = r"(?!\d)" if target[-1].isdecimal() else ""
        pattern = re.compile(rf"(?={left}{re.escape(target)}{right})")
    for turn, message in enumerate(messages):
        seller = message["side"]
        text = message["text"]
        prefix = "Продавец: " if seller else "Покупатель: "
        start = offset + len(prefix)
        end = start + len(text)
        parts.append(prefix + text + "\n")
        offset = end + 1
        if not seller:
            buyer_turns.append((turn, start, end))
            if pattern is not None:
                gold_spans.extend(
                    (start + hit.start(), start + hit.start() + len(target))
                    for hit in pattern.finditer(text)
                )
    row = {
        "chat_id": chat_id,
        "vertical": vertical,
        "context": "".join(parts),
        "buyer_turns": buyer_turns,
        "gold_spans": gold_spans,
    }
    if target is not None:
        row["target"] = target
    return row


def prepare_split(split: str) -> Path:
    source = RAW / f"{split}.csv"
    if not source.is_file():
        raise SystemExit(f"Missing file: data/raw/{split}.csv")
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    rows = []
    for item in frame.itertuples(index=False):
        target = getattr(item, "target", None) if split != "test" else None
        rows.append(prepare_dialogue(item.chat_id, item.vertical, item.payload, target))
    PROCESSED.mkdir(parents=True, exist_ok=True)
    path = PROCESSED / f"{split}.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    console.print(f"  Прочитано диалогов · {len(rows)}")
    return path


VERTICALS = ("Goods", "Transport", "Realty", "Services")
VERTICAL_TO_ID = {v: i for i, v in enumerate(VERTICALS)}
HEAD_SIZE = 128
MAX_SPAN_TOKENS = 24
INPUT_KEYS = ("input_ids", "attention_mask", "token_type_ids")
RANK_DROP = 0.65
QWEN_INSTRUCTION = (
    "Верни дословно максимальную цену, которую покупатель предложил или считает приемлемой. "
    "Для диапазона бери верхнюю границу. Не учитывай скидку, доставку и доплату. "
    "Сохрани написание. Если цены нет, ответь NONE. Только ответ."
)


def prompt(tokenizer, row):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{QWEN_INSTRUCTION}\n{row['vertical']}\n{row['context']}"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def load_rank_split(split, data_dir):
    # The RoBERTa tables were hashed against anonymized rows at training time.
    examples = read_jsonl(split)
    content = "".join(
        json.dumps(dict(chat_id=str(i), vertical=row["vertical"],
                        target="NONE" if row.get("target", "NONE") == "NONE" else "PRICE")) + "\n"
        for i, row in enumerate(examples)
    ).encode()
    with np.load(data_dir / f"{split}.npz", allow_pickle=False) as archive:
        windows = {key: archive[key] for key in (*INPUT_KEYS, "example_index", "cls_index")}
    with np.load(data_dir / "span_ranking" / f"{split}.npz", allow_pickle=False) as archive:
        spans = dict(archive)
    if (
        str(spans["examples_sha256"]) != hashlib.sha256(content).hexdigest()
        or int(spans["max_span_tokens"]) != MAX_SPAN_TOKENS
    ):
        raise ValueError(f"{split}: ranking tables do not match {data_dir}")
    example_ids = windows["example_index"]
    counts = np.bincount(example_ids, minlength=len(examples))
    boundaries = np.r_[0, counts.cumsum()]
    return examples, windows, spans, boundaries


def collate_dialogues(indices, dataset):
    examples, windows, spans, boundaries = dataset
    occurrences, span_groups, window_verts = [], [], []
    windows_seen = 0
    spans_seen = 0
    rows = []
    for group, index in enumerate(indices):
        left, right = boundaries[index : index + 2]
        n_win = right - left
        v_id = VERTICAL_TO_ID[examples[index]["vertical"]]
        rows.extend(range(left, right))
        window_verts.extend([v_id] * n_win)
        occurrence_left, occurrence_right = spans["occurrence_offsets"][index : index + 2]
        span_left, span_right = spans["span_offsets"][index : index + 2]
        occurrence = spans["occurrences"][occurrence_left:occurrence_right].copy()
        occurrence[:, 0] += windows_seen - left
        occurrence[:, 3] += spans_seen
        occurrences.append(occurrence)
        span_groups.append(np.full(span_right - span_left, group, dtype=np.int64))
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
        None,
        torch.from_numpy(np.concatenate(occurrences).astype(np.int64)),
        torch.from_numpy(np.concatenate(span_groups)),
        None,
        None,
        indices,
    )


def rank_length(data, i):
    left, right = data[3][i : i + 2]
    return int(data[1]["attention_mask"][left:right].sum())


class SpanRankerV2(nn.Module):
    def __init__(self, encoder, num_verticals=4, max_span_tokens=MAX_SPAN_TOKENS, head_size=HEAD_SIZE):
        super().__init__()
        self.encoder = encoder
        self.layer_weights = nn.Parameter(torch.zeros(4))
        self.projection = nn.Linear(encoder.config.hidden_size, head_size)
        self.width_emb = nn.Embedding(max_span_tokens, 16)
        self.vert_emb = nn.Embedding(num_verticals, 16)
        self.span_proj = nn.Sequential(
            nn.Linear(4 * head_size + 32, head_size),
            nn.LayerNorm(head_size),
            nn.GELU(),
        )
        self.span_dropouts = nn.ModuleList([nn.Dropout(p * RANK_DROP) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.span_out = nn.Linear(head_size, 1)
        self.none_proj = nn.Sequential(
            nn.Linear(head_size + 16, head_size // 2),
            nn.LayerNorm(head_size // 2),
            nn.GELU(),
        )
        self.none_dropouts = nn.ModuleList([nn.Dropout(p * RANK_DROP) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.none_out = nn.Linear(head_size // 2, 1)

    def forward(self, inputs, cls_positions, window_verts, occurrences, span_count):
        outputs = self.encoder(**inputs, output_hidden_states=True)
        last4 = torch.stack(outputs.hidden_states[-4:], dim=0)
        del outputs
        weights = torch.softmax(self.layer_weights, dim=0).view(4, 1, 1, 1)
        hidden = (last4 * weights).sum(dim=0)
        states = self.projection(hidden)
        if not span_count:
            return states.reshape(-1)[:0].float()
        window, start, end, unique_span = occurrences.unbind(dim=1)
        cls = states[torch.arange(states.shape[0], device=states.device), cls_positions]
        prefix = torch.cat(
            (states.new_zeros(states.shape[0], 1, states.shape[2]), states.float().cumsum(dim=1)),
            dim=1,
        )
        lengths = end - start + 1
        average = (prefix[window, end + 1] - prefix[window, start]) / lengths.unsqueeze(1)
        w_emb = self.width_emb((lengths - 1).clamp(0, self.width_emb.num_embeddings - 1))
        v_emb_win = self.vert_emb(window_verts)
        span_feat = torch.cat(
            (
                states[window, start],
                states[window, end],
                average.to(states.dtype),
                cls[window],
                w_emb,
                v_emb_win[window],
            ),
            dim=1,
        )
        h_span = self.span_proj(span_feat)
        span_logits = (
            torch.stack([self.span_out(d(h_span)) for d in self.span_dropouts], dim=0).mean(dim=0).squeeze(1).float()
        )
        h_none = self.none_proj(torch.cat((cls, v_emb_win), dim=1))
        none_logits = (
            torch.stack([self.none_out(d(h_none)) for d in self.none_dropouts], dim=0).mean(dim=0).squeeze(1).float()
        )
        scores = span_logits - none_logits[window]
        return scores.new_full((span_count,), -torch.inf).scatter_reduce(
            0, unique_span, scores, reduce="amax", include_self=True
        )


def encode(tokenizer, row):
    text = row["context"]
    rendered = prompt(tokenizer, row)
    base = rendered.index(text.rstrip()) if text.strip() else 0
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    stops = [b - base for a, b in encoded.offset_mapping]
    spans = []
    for _, start, end in row["buyer_turns"]:
        words = list(re.finditer(r"\d+|[^\W\d]+|[^\s\w]", text[start:end]))
        for i, match in enumerate(words):
            if not match[0][0].isalnum():
                continue
            left_char = start + match.start()
            left = bisect.bisect_right(stops, left_char)
            for piece in words[i : i + 24]:
                right_char = start + piece.end()
                right = bisect.bisect_left(stops, right_char)
                if right - left >= 24:
                    break
                if piece[0][-1].isalnum() or piece[0] in "₽.$€":
                    spans.append(
                        [
                            left,
                            right,
                            left_char,
                            right_char,
                            left_char + base - encoded.offset_mapping[left][0],
                            stops[right] - right_char,
                        ]
                    )
    return encoded.input_ids, spans


def pack_split(split: str, windows_dir: Path, rank_dir: Path | None, out_dir: Path, tokenizer):
    rows = read_jsonl(split)
    windows = dict(np.load(windows_dir / f"{split}.npz"))
    ranking = dict(np.load(rank_dir / f"{split}.npz")) if rank_dir else None
    bounds = np.r_[0, np.bincount(windows["example_index"]).cumsum()]
    items = []
    lookup = []
    for index, row in enumerate(rows):
        ids, spans = encode(tokenizer, row)
        win = []
        mapping = {}
        first, last = bounds[index : index + 2]
        # RuBERT uses segment IDs and character offsets. RoBERTa was trained
        # with exact span matches from its own ranking tables.
        positions = {}
        for j in range(first, last):
            size = int(windows["attention_mask"][j].sum())
            boundary = size
            if ranking is None:
                boundary = int(windows["token_type_ids"][j, :size].argmax())
                for token, (a, b) in enumerate(windows["offset_mapping"][j, :size].tolist()):
                    if a >= 0:
                        for pos in range(a, b):
                            positions.setdefault(pos, []).append((len(win), token))
            win.append([windows["input_ids"][j, :size].tolist(), boundary])
        if ranking is not None:
            off = ranking["span_offsets"][index]
            a, b = ranking["occurrence_offsets"][index : index + 2]
            for w, i, j, k in ranking["occurrences"][a:b].tolist():
                mapping.setdefault(tuple(ranking["char_positions"][off + k]), (int(w - first), i, j))
        coords = []
        for left, right, u, v, x, y in spans:
            if ranking is None:
                match = next(
                    ((w, a, b) for w, a in positions.get(u, ())
                     for other, b in positions.get(v - 1, ()) if w == other),
                    (-1, 0, 0),
                )
            else:
                match = mapping.get((u, v), (-1, 0, 0))
            coords.append([left, right, x, y, *match])
        items.append(
            [
                ids,
                coords,
                [],
                win,
                ["Goods", "Transport", "Realty", "Services"].index(row["vertical"]),
            ]
        )
        lookup.append([row["chat_id"], [[u, v] for _, _, u, v, _, _ in spans]])
    (out_dir / "inputs").mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / "inputs" / f"{split}.gz", "wt", compresslevel=2) as handle:
        json.dump(items, handle)
    (out_dir / f"{split}_lookup.json").write_text(json.dumps(lookup))
    console.print(f"  Готово · {len(items)} диалогов", style="green")


def pack_all(splits) -> None:
    qwen = AutoTokenizer.from_pretrained(CKPT / "hybrid27" / "tokenizer", local_files_only=True)
    for split in splits:
        console.print("  Подготовка входов ruRoBERTa + Qwen…")
        pack_split(
            split,
            CKPT / "bert24" / "ro" / "data",
            CKPT / "bert24" / "ro" / "data" / "span_ranking",
            CKPT / "hybrid27",
            qwen,
        )
        console.print("  Подготовка входов ruBERT + Qwen…")
        pack_split(
            split,
            ROOT / "data" / "processed",
            None,
            CKPT / "fusion20",
            qwen,
        )


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def read_jsonl(split: str):
    path = ROOT / "data" / "processed" / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def load_gz(path: Path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def groups(rows, max_batch, limit=4096):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    i = 0
    while i < len(order):
        n = max(1, min(max_batch, limit // max(1, len(rows[order[i]][0]))))
        while n > 1 and (
            n * len(rows[order[min(i + n, len(order)) - 1]][0]) > limit
            or n * max(len(rows[j][1]) for j in order[i : i + n]) > 32000
        ):
            n = max(1, n // 2)
        yield order[i : i + n]
        i += n


def fusion_groups(rows, batch_size):
    # BF16 scores depend on batch shape. Preserve the training-time schedule
    # before splitting into smaller batches when a memory cap is requested.
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    i = 0
    while i < len(order):
        n = max(1, min(48, 12288 // max(1, len(rows[order[i]][0]))))
        block = order[i:i+n]
        for j in range(0, len(block), batch_size):
            yield block[j:j+batch_size]
        i += n


def qwen_base(dev):
    from transformers import Qwen3_5ForCausalLM

    path = ROOT / "models" / "Qwen3.5-4B"
    if not path.is_dir():
        raise SystemExit("Missing file: models/Qwen3.5-4B")
    return Qwen3_5ForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        use_kernels=False,
        device_map="cuda" if dev.type == "cuda" else None,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )


def apply_adapter(net, state):
    from peft import set_peft_model_state_dict

    set_peft_model_state_dict(net, state)


def hybrid_modules(weights, dev):
    from peft import PeftModel
    from transformers import RobertaConfig, RobertaModel

    base = qwen_base(dev)
    net = PeftModel.from_pretrained(base, CKPT / "init19", is_trainable=False)
    apply_adapter(net, weights["adapter"])
    hidden = base.config.hidden_size
    head = nn.ModuleDict(
        dict(
            proj=nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 384)),
            none=nn.Linear(128, 1),
            width=nn.Embedding(25, 128),
            left=nn.Embedding(16, 128),
            right=nn.Embedding(16, 128),
            score=nn.Sequential(
                nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1)
            ),
        )
    )
    head.load_state_dict(weights["head"])
    bert = RobertaModel(
        RobertaConfig.from_json_file(str(CKPT / "bert24" / "ro" / "config.json")),
        add_pooling_layer=False,
    )
    bert.embeddings.padding_idx = 0
    bert.embeddings.word_embeddings.padding_idx = 0
    current = bert.state_dict()
    current.update(weights["bert"])
    bert.load_state_dict(current)
    bh = nn.ModuleDict(
        dict(
            projection=nn.Linear(1024, 128),
            width_emb=nn.Embedding(24, 16),
            vert_emb=nn.Embedding(4, 16),
            span_proj=nn.Sequential(nn.Linear(544, 128), nn.LayerNorm(128), nn.GELU()),
            span_out=nn.Linear(128, 1),
            none_proj=nn.Sequential(nn.Linear(144, 64), nn.LayerNorm(64), nn.GELU()),
            none_out=nn.Linear(64, 1),
        )
    )
    bh.register_parameter("layer_weights", nn.Parameter(torch.zeros(4)))
    bh.load_state_dict(weights["bh"])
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
    )
    fusion.load_state_dict(weights["fusion"])
    for module in (net, head, bh, bert, fusion):
        module.to(dev).eval()
    return base, net, head, bert, bh, fusion


def fusion_modules(weights, dev):
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from transformers import BertConfig, BertModel

    base = qwen_base(dev)
    net = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=["out_proj", "in_proj_qkv", "q_proj", "v_proj"],
            layers_pattern="layers",
            layers_to_transform=list(range(24, 32)),
        ),
    )
    set_peft_model_state_dict(net, weights["adapter"])
    hidden = base.config.hidden_size
    head = nn.ModuleDict(
        dict(
            proj=nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 384)),
            none=nn.Linear(128, 1),
            width=nn.Embedding(25, 128),
            left=nn.Embedding(16, 128),
            right=nn.Embedding(16, 128),
            score=nn.Sequential(
                nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1)
            ),
        )
    )
    head.load_state_dict(weights["head"])
    bert = BertModel(
        BertConfig.from_json_file(str(ROOT / "models" / "ruBert-base" / "config.json")),
        add_pooling_layer=False,
    )
    raw = torch.load(ROOT / "models" / "ruBert-base" / "pytorch_model.bin", map_location="cpu", weights_only=True)
    bert.load_state_dict(
        {k[5:]: v for k, v in raw.items() if k.startswith("bert.") and not k.startswith("bert.pooler.")}
    )
    current = bert.state_dict()
    current.update(weights["bert"])
    bert.load_state_dict(current)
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
    bh.load_state_dict(weights["bh"])
    fusion = nn.ModuleDict(
        dict(
            b=nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 256)),
            q=nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 256)),
            gate=nn.Linear(512, 256),
            score=nn.Sequential(
                nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1)
            ),
            mix=nn.Linear(512, 1),
            cat=nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 1)),
        )
    )
    fusion.load_state_dict(weights["fusion"])
    for module in (net, head, bh, bert, fusion):
        module.to(dev).eval()
    return base, net, head, bert, bh, fusion


def score_joint(batch, models, dev, roberta: bool):
    base, net, head, bert, bh, fusion = models
    ids, spans, _, windows, verts = zip(*batch)
    n = len(batch)
    m = max(map(len, ids))
    k = max(1, max(map(len, spans)))
    tensor = lambda x: torch.tensor(x, device=dev, dtype=torch.long)
    lengths = tensor(list(map(len, ids)))
    ii = torch.arange(n, device=dev)
    idx = ii[:, None]
    mask = torch.arange(m, device=dev)[None, :] < lengths[:, None]
    hidden = base.model(
        input_ids=tensor([x + [0] * (m - len(x)) for x in ids]),
        attention_mask=mask.long(),
        use_cache=False,
    ).last_hidden_state
    left, right, query = head.proj(hidden.float()).chunk(3, -1)
    query = query[ii, lengths - 1]
    a, b, x, y, w, s, e = tensor([z + [[0] * 7] * (k - len(z)) for z in spans]).unbind(-1)
    z = (
        left[idx, a]
        + right[idx, b]
        + query[:, None]
        + 0.15 * (head.width(b - a) + head.left(x.clamp(0, 15)) + head.right(y.clamp(0, 15)))
    )
    qwen = head.score(z).squeeze(-1) - head.none(query)
    del hidden, left, right, query
    flat = [item for win in windows for item in win]
    width = max(len(t) for t, _ in flat)
    pos = torch.arange(width, device=dev)[None, :]
    token_ids = tensor([t + [0] * (width - len(t)) for t, _ in flat])
    attn = (pos < tensor([len(t) for t, _ in flat])[:, None]).long()
    kwargs = dict(input_ids=token_ids, attention_mask=attn, output_hidden_states=True)
    if not roberta:
        kwargs["token_type_ids"] = (pos >= tensor([j for _, j in flat])[:, None]).long()
    if dev.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            states = bert(**kwargs).hidden_states
    else:
        states = bert(**kwargs).hidden_states
    mixed = bh.projection(
        sum(weight * t.float() for weight, t in zip(bh.layer_weights.softmax(0), states[-4:]))
    )
    del states
    window_index = w.clamp_min(0) + (
        tensor(list(map(len, windows))).cumsum(0) - tensor(list(map(len, windows)))
    )[:, None]
    prefix = torch.cat([torch.zeros_like(mixed[:, :1]), mixed.cumsum(1)], 1)
    average = (prefix[window_index, e + 1] - prefix[window_index, s]) / (e - s + 1).unsqueeze(-1)
    cls = mixed[window_index, 0]
    vertical = bh.vert_emb(tensor(verts))[:, None].expand(-1, k, -1)
    packed = bh.span_proj(
        torch.cat(
            [mixed[window_index, s], mixed[window_index, e], average, cls, bh.width_emb((e - s).clamp(0, 23)), vertical],
            -1,
        )
    )
    bert_score = (bh.span_out(packed) - bh.none_out(bh.none_proj(torch.cat([cls, vertical], -1)))).squeeze(-1)
    valid = torch.arange(k, device=dev)[None, :] < tensor(list(map(len, spans)))[:, None]

    def pack(score, ok=valid):
        return torch.cat([score.new_zeros(n, 1), score.masked_fill(~ok, -1e9)], 1)

    ub, uq = fusion.b(packed), fusion.q(z)
    pair = torch.cat([ub, uq], -1)
    gate = fusion.gate(pair).sigmoid()
    alpha = fusion.mix(pair).sigmoid().squeeze(-1)
    avg = alpha * bert_score + (1 - alpha) * qwen
    combined = avg + fusion.score(gate * ub + (1 - gate) * uq).squeeze(-1)
    result = dict(
        gate=pack(torch.where(w >= 0, combined, qwen)),
        bert=pack(bert_score, valid & (w >= 0)),
        qwen=pack(qwen),
        alpha=alpha,
    )
    return result


def release_memory(dev):
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()


def run_batches(batches, predict, dev, total, position=(1, 1)):
    done = 0
    cap = total
    display, update = batch_progress(dev, total, position)
    with display:
        for indices in batches:
            while indices:
                chunk = indices[:cap]
                try:
                    predict(chunk)
                except RuntimeError as exc:
                    if len(chunk) == 1 or not (
                        isinstance(exc, torch.OutOfMemoryError)
                        or "out of memory" in str(exc).lower()
                    ):
                        raise
                else:
                    indices = indices[len(chunk):]
                    done += len(chunk)
                    update(done, len(chunk))
                    continue
                # The exception traceback must be released before clearing the cache.
                cap = len(chunk) // 2
                release_memory(dev)
                console.print(f"  Нехватка памяти (OOM) · повтор с батчем {cap}", style="yellow")


def run_joint(rows, models, dev, roberta: bool, batch_size, position):
    pred = [None] * len(rows)

    def predict(ids):
        result = score_joint([rows[i] for i in ids], models, dev, roberta)
        stacked = torch.stack(
            [result["gate"][:, 1:], result["bert"][:, 1:], result["qwen"][:, 1:], result["alpha"]],
            -1,
        ).float().cpu().numpy()
        for j, i in enumerate(ids):
            pred[i] = stacked[j, : len(rows[i][1])].copy()

    with torch.inference_mode():
        batches = groups(rows, batch_size) if roberta else fusion_groups(rows, batch_size)
        run_batches(batches, predict, dev, len(rows), position)
    return pred


def infer_hybrid(mode: str, split: str, dev, batch_size, position):
    weights = torch.load(CKPT / "hybrid27" / mode / "weights.pt", map_location="cpu", weights_only=True)
    models = hybrid_modules(weights, dev)
    del weights
    rows = load_gz(CKPT / "hybrid27" / "inputs" / f"{split}.gz")
    pred = run_joint(rows, models, dev, roberta=True, batch_size=batch_size, position=position)
    out = CKPT / "hybrid27" / mode / f"{split}.fresh.npz"
    np.savez_compressed(
        out,
        scores=np.concatenate(pred),
        sizes=[len(x) for x in pred],
        indices=np.arange(len(rows)),
    )
    return out


def infer_fusion(fold: int, split: str, dev, batch_size, position):
    weights = torch.load(CKPT / "fusion20" / f"fold{fold}" / "weights.pt", map_location="cpu", weights_only=True)
    models = fusion_modules(weights, dev)
    del weights
    rows = load_gz(CKPT / "fusion20" / "inputs" / f"{split}.gz")
    pred = run_joint(rows, models, dev, roberta=False, batch_size=batch_size, position=position)
    out = CKPT / "fusion20" / f"fold{fold}" / f"{split}.fresh.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        scores=np.concatenate(pred),
        sizes=[len(x) for x in pred],
        indices=np.arange(len(rows)),
    )
    return out


def infer_presence(split: str, dev, batch_size, position):
    from peft import LoraConfig, get_peft_model

    weights = torch.load(CKPT / "presence30" / "best.pt", map_location="cpu", weights_only=True)
    base = qwen_base(dev)
    net = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj", "in_proj_qkv", "out_proj"],
        ),
    )
    params = {k: p for k, p in net.named_parameters() if "lora_" in k}
    for key, param in params.items():
        param.data.copy_(weights["adapter"][key])
    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(2560, 1))
    head.load_state_dict(weights["head"])
    net.to(dev).eval()
    head.to(dev).eval()
    del weights
    rows = load_gz(CKPT / "presence30" / "data.gz")[split]
    logits = torch.zeros(len(rows))
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]), reverse=True)
    def batches():
        i = 0
        while i < len(order):
            n = max(1, min(batch_size, 3072 // max(1, len(rows[order[i]][0]))))
            yield order[i:i+n]
            i += n

    def predict(ix):
        xs = [rows[i][0] for i in ix]
        width = max(map(len, xs))
        lengths = torch.tensor(list(map(len, xs)), device=dev)
        mask = torch.arange(width, device=dev)[None, :] < lengths[:, None]
        ids = torch.tensor([x + [0] * (width - len(x)) for x in xs], device=dev)
        hidden = base.model(input_ids=ids, attention_mask=mask.long(), use_cache=False).last_hidden_state
        logits[ix] = head(hidden[torch.arange(len(ix), device=dev), lengths - 1].float()).flatten().cpu()

    with torch.inference_mode():
        run_batches(batches(), predict, dev, len(rows), position)
    out = CKPT / "presence30" / f"{split}.fresh.json"
    out.write_text(json.dumps(logits.tolist()))
    return out


def infer_roberta(fold: int, split: str, dev, batch_size, position):
    from transformers import AutoConfig, AutoModel

    data = load_rank_split(split, CKPT / "bert24" / "ro" / "data")
    net = SpanRankerV2(
        AutoModel.from_config(
            AutoConfig.from_pretrained(CKPT / "bert24" / "ro", local_files_only=True),
            add_pooling_layer=False,
        )
    )
    state = torch.load(CKPT / "ro25" / f"fold{fold}" / "epoch2.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    del state
    net.encoder.embeddings.padding_idx = 0
    net.encoder.embeddings.word_embeddings.padding_idx = 0
    net.to(dev).eval()
    order = sorted(range(len(data[0])), key=lambda i: rank_length(data, i))
    size = min(batch_size, 12 if dev.type == "cuda" else 4)
    batches = (order[i:i+size] for i in range(0, len(order), size))
    offsets = data[2]["span_offsets"]
    logits = np.full(offsets[-1], np.nan, dtype="f4")

    def predict(indices):
        batch = collate_dialogues(indices, data)
        inputs, cls, window_verts, _, occurrences, span_groups, _, _, _ = batch
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.autocast(dev.type, dtype=torch.bfloat16,
                            enabled=dev.type == "cuda" and torch.cuda.is_bf16_supported()):
            scores = net(
                inputs,
                cls.to(dev),
                window_verts.to(dev),
                occurrences.to(dev),
                len(span_groups),
            ).cpu().numpy()
        cur = 0
        for i in indices:
            a, b = offsets[i : i + 2]
            logits[a:b] = scores[cur : cur + b - a]
            cur += b - a

    with torch.inference_mode():
        run_batches(batches, predict, dev, len(order), position)
    if not np.isfinite(logits).all():
        raise ValueError(f"Invalid RoBERTa scores for {split}, fold {fold}")
    out = CKPT / "ro25" / f"fold{fold}" / f"{split}.fresh.npz"
    np.savez_compressed(out, ids=np.arange(len(data[0])), scores=logits)
    return out


def fold_scores(folder: Path, split: str):
    arrays = []
    sizes = None
    for fold in range(3):
        path = folder / f"fold{fold}" / f"{split}.fresh.npz"
        data = np.load(path)
        arrays.append(data)
        sizes = data["sizes"] if sizes is None else sizes
        if not np.array_equal(data["sizes"], sizes):
            raise SystemExit(f"Mismatched candidate counts in {path}")
    scores = None
    for data in arrays:
        part = data["scores"]
        part[:, 1] = np.maximum(part[:, 1], -50)
        scores = part / 3 if scores is None else scores + part / 3
        data.close()
    return scores, sizes


def build_fusion_json(split: str) -> list[dict]:
    rows = read_jsonl(split)
    scores, sizes = fold_scores(CKPT / "fusion20", split)
    lookup = json.loads((CKPT / "fusion20" / f"{split}_lookup.json").read_text())
    packed = []
    cursor = 0
    for row, (chat_id, bounds), n in zip(rows, lookup, sizes, strict=True):
        if chat_id != row["chat_id"] or len(bounds) != n:
            raise SystemExit(f"Fusion lookup mismatch for {chat_id}")
        block = scores[cursor : cursor + n]
        cursor += n
        options = ["NONE"]
        values = [[0.0, 0.0, 0.0]]
        for j in np.argsort(-block[:, 0], kind="stable")[:30]:
            text = row["context"][bounds[j][0] : bounds[j][1]]
            if text not in options:
                options.append(text)
                values.append(block[j, :3].tolist())
            if len(options) == 6:
                break
        packed.append({"v": VERTICALS.index(row["vertical"]), "s": values, "options": options})
    return packed


def roberta_candidates(split, rows):
    ranking = np.load(CKPT / "bert24" / "ro" / "data" / "span_ranking" / f"{split}.npz")
    offsets = ranking["span_offsets"]
    chars = ranking["char_positions"]
    scores = np.mean(
        [np.load(CKPT / "ro25" / f"fold{k}" / f"{split}.fresh.npz")["scores"] for k in range(3)],
        axis=0,
    )
    for i, row in enumerate(rows):
        a, b = offsets[i : i + 2]
        part = scores[a:b]
        candidates = {"NONE": 0.0}
        for j in np.argsort(-part, kind="stable")[:15]:
            left, right = chars[a + j]
            candidates.setdefault(row["context"][left:right], float(part[j]))
        yield candidates


def build_features(split: str):
    parse = parse_price_rub
    rows = read_jsonl(split)
    fusion = build_fusion_json(split)
    patterns = [
        re.compile(x, re.IGNORECASE)
        for x in [
            r"забер|возьм|куплю|беру|готов|предлож|отдади|отдадут|даю|дам\b",
            r"кредит|ипотек|взнос|одобри|банк|рассроч",
            r"достав|пересыл|скид|скин|доплат|обмен",
            r"бюджет|максим|предел|край|потолок|рассчитыв",
            r"продаю|выкуп|продам|сдаю|купите",
            r"дорог|наш[её]л|други[хе]|стоит|видел|бра[лт]|не\s+(?:дам|готов|возьму)",
            r"час|месяц|сутк|день|метр|штук|квадрат|за\s+\w+у\b",
        ]
    ]
    records, options = [], []
    for i, (row, item, ro) in enumerate(zip(rows, fusion, roberta_candidates(split, rows), strict=True)):
        opts = list(dict.fromkeys(item["options"] + list(ro)[:6]))
        options.append(opts)
        raw = np.array(item["s"])
        z = np.full((len(opts), 4), -30.0)
        z[: len(raw), :3] = raw
        z[:, 3] = [ro.get(t, -30) for t in opts]
        z = np.clip(z, -30, 30)
        gap = z - z.max(0)
        prob = np.exp(gap)
        prob /= prob.sum(0)
        vote = z.argmax(0)
        amounts = np.array([parse(t) for t in opts])
        buyers = [row["context"][a:b] for _, a, b in row["buyer_turns"]]
        for j, text in enumerate(opts):
            hits = [h for h, s in enumerate(buyers) if j and text in s]
            turn = buyers[hits[-1]] if hits else ""
            left = turn.rfind(text)
            window = turn[max(0, left - 40) : left + len(text) + 40]
            amount = amounts[j]
            records.append(
                [
                    i,
                    -1,
                    0,
                    item["v"],
                    j == 0,
                    *(vote == j),
                    sum(vote == j),
                    len(set(vote)),
                    *z[j],
                    *gap[j],
                    *prob[j],
                    *prob[0],
                    *z.max(0),
                    *(
                        np.sort(z, axis=0)[-1] - np.sort(z, axis=0)[-2]
                        if len(opts) > 1
                        else np.zeros(4)
                    ),
                    np.mean(prob[j]),
                    np.std(prob[j]),
                    len(opts),
                    len(row["context"]),
                    len(buyers),
                    len(hits),
                    (hits[-1] + 1) / len(buyers) if hits else 0,
                    len(turn),
                    len(text),
                    len(text.split()),
                    bool(re.search(r"\d", text)),
                    bool(re.search(r"[а-я₽$]", text, re.IGNORECASE)),
                    np.log1p(amount),
                    sum(amounts > amount),
                    sum(amounts == amount),
                    text in opts[vote[0]],
                    text in opts[vote[3]],
                    *(bool(p.search(window)) for p in patterns),
                    *(bool(p.search(row["context"])) for p in patterns),
                ]
            )
    return np.asarray(records, dtype="f4"), options


def load_model(blob: np.ndarray, ranker: bool):
    model = CatBoostRanker() if ranker else CatBoostClassifier()
    path = ROOT / "outputs" / "generate" / "tmp.cbm"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob.tobytes())
    model.load_model(str(path))
    return model


def score_stack(features: np.ndarray) -> np.ndarray:
    scores = []
    for mode, ranker in (("core", True), ("context", True), ("binary", False)):
        packed = np.load(STACK / f"{mode}.npz")
        pred = np.zeros(len(features))
        width = 37 if mode == "core" else None
        pool = Pool(
            features[:, 3:width],
            group_id=features[:, 0].astype(int) if ranker else None,
        )
        for fold in range(3):
            model = load_model(packed[f"model{fold}"], ranker)
            raw = (
                model.predict(pool)
                if ranker
                else model.predict(pool, prediction_type="RawFormulaVal")
            )
            pred += raw / 3
        scores.append(pred)
    stacked = np.mean(scores, axis=0)
    offsets_base = features[:, 0].astype(int)
    # subtract NONE score inside each dialogue, as in the original stack
    none = {}
    for i, group in enumerate(offsets_base):
        if features[i, 4] == 1:
            none[group] = stacked[i]
    return stacked - np.array([none[g] for g in offsets_base])


def presence_prob(split: str, chat_ids) -> np.ndarray:
    logits = np.array(json.loads((CKPT / "presence30" / f"{split}.fresh.json").read_text()))
    rows = read_jsonl(split)
    by_id = {row["chat_id"]: 1 / (1 + np.exp(-logit)) for row, logit in zip(rows, logits, strict=True)}
    return np.array([by_id[cid] for cid in chat_ids])


def mix_split(split: str) -> pd.DataFrame:
    raw = pd.read_csv(ROOT / "data" / "raw" / f"{split}.csv", dtype=str, keep_default_na=False)
    rows = read_jsonl(split)
    features, options = build_features(split)
    stack = score_stack(features)
    offsets = np.r_[0, np.cumsum(list(map(len, options)))]
    lookup = json.loads((CKPT / "hybrid27" / f"{split}_lookup.json").read_text())
    hybrids = [
        np.load(CKPT / "hybrid27" / name / f"{split}.fresh.npz")
        for name in ("warm", "seed28", "lr28")
    ]
    sizes = hybrids[0]["sizes"]
    if any(not np.array_equal(sizes, h["sizes"]) for h in hybrids[1:]):
        raise ValueError("Mismatched hybrid candidate counts")
    hybrid_scores = np.stack([h["scores"][:, 0] for h in hybrids], axis=1).astype(float)
    presence = presence_prob(split, raw.chat_id)
    pred = []
    cursor = 0
    for i, (row, (chat_id, bounds), n, opts) in enumerate(
        zip(rows, lookup, sizes, options, strict=True)
    ):
        if chat_id != raw.chat_id.iat[i]:
            raise SystemExit(f"Row order mismatch for {chat_id}")
        # Include the individual hybrid winners even if absent from the stack.
        block = hybrid_scores[cursor : cursor + n]
        if len(bounds) != n or len(block) != n:
            raise ValueError(f"Hybrid lookup mismatch for {chat_id}")
        pool = list(opts)
        for column in (2, 1, 0):
            if n and block[:, column].max() > 0:
                u, v = bounds[block[:, column].argmax()]
                text = row["context"][u:v]
                if text not in pool:
                    pool.append(text)
        hybrid = np.full((len(pool), 3), -np.inf)
        hybrid[0] = 0
        ids = {text: j for j, text in enumerate(pool)}
        for (u, v), values in zip(bounds, block, strict=True):
            text = row["context"][u:v]
            if text in ids:
                hybrid[ids[text]] = np.maximum(hybrid[ids[text]], values)
        cursor += n
        hybrid[~np.isfinite(hybrid)] = -12
        median = np.median(hybrid, axis=1)
        start, end = offsets[i : i + 2]
        stack_map = dict(zip(opts, stack[start:end]))
        values = []
        for text, med in zip(pool, median):
            values.append(med + stack_map.get(text, -10))
        if presence[i] < 0.05:
            pred.append("NONE")
            continue
        best = pool[int(np.argmax(values))]
        pred.append(best)
    raw["target_price"] = pred
    return raw


def macro_f1(frame: pd.DataFrame) -> float:
    scores = []
    for vertical in VERTICALS:
        part = frame[frame.vertical == vertical]
        predicted = part.target_price != "NONE"
        labeled = part.target != "NONE"
        correct = predicted & part.target.eq(part.target_price)
        denom = predicted.sum() + labeled.sum()
        scores.append(0.0 if denom == 0 else 2 * correct.sum() / denom)
    return float(np.mean(scores))


def require_weights() -> None:
    needed = [
        ROOT / "models" / "Qwen3.5-4B" / "config.json",
        ROOT / "models" / "ruBert-base" / "pytorch_model.bin",
        CKPT / "init19" / "adapter_config.json",
        CKPT / "bert24" / "ro" / "pytorch_model.bin",
        CKPT / "hybrid27" / "warm" / "weights.pt",
        CKPT / "hybrid27" / "seed28" / "weights.pt",
        CKPT / "hybrid27" / "lr28" / "weights.pt",
        CKPT / "presence30" / "best.pt",
        CKPT / "fusion20" / "fold0" / "weights.pt",
        CKPT / "ro25" / "fold0" / "epoch2.pt",
        STACK / "core.npz",
    ]
    missing = [str(path.relative_to(ROOT)) for path in needed if not path.exists()]
    if missing:
        raise SystemExit("Missing files: " + ", ".join(missing))


def rebuild_presence_data(splits) -> None:

    tokenizer = AutoTokenizer.from_pretrained(CKPT / "hybrid27" / "tokenizer", local_files_only=True)
    instruction = (
        "Назвал ли покупатель цену, которую готов заплатить за товар или услугу?\n"
        "Учитывай предложения, бюджет, диапазон и приемлемую сумму даже при отказе продавца.\n"
        "Исключи скидку, доставку, доплату, характеристики товара и суммы только продавца.\n"
        "Учитывай фактические роли сторон. Ответь 1 или 0."
    )
    data = {}
    for split in splits:
        path = PROCESSED / f"{split}.jsonl"
        if not path.is_file():
            continue
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        texts = [
            tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": f"{instruction}\n{row['vertical']}\n{row['context']}",
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for row in rows
        ]
        ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
        data[split] = [
            [x, int(row.get("target", "NONE") != "NONE") if split != "test" else -1, row["chat_id"]]
            for x, row in zip(ids, rows, strict=True)
        ]
    with gzip.GzipFile(CKPT / "presence30" / "data.gz", "wb", mtime=0) as handle:
        handle.write(json.dumps(data).encode())


def cache_key(split, dev, batch_size):
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(f"{dev}:{batch_size}:{torch.__version__}".encode())
    digest.update((RAW / f"{split}.csv").read_bytes())
    for root in (CKPT, ROOT / "models", PROCESSED, STACK):
        for path in sorted(root.rglob("*")):
            if not path.is_file() or ".fresh." in path.name or path.name.endswith("_lookup.json"):
                continue
            if path.suffix not in {".npz", ".bin", ".pt", ".safetensors", ".json", ".txt"}:
                continue
            stat = path.stat()
            digest.update(f"{path.relative_to(ROOT)}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def run_local(split, dev, batch_size, resume):
    steps = [(infer_hybrid, (mode,), f"Гибрид · {mode}") for mode in ("warm", "seed28", "lr28")]
    steps.append((infer_presence, (), "Qwen · наличие цены"))
    for fold in range(3):
        steps.append((infer_fusion, (fold,), f"ruBERT + Qwen · фолд {fold + 1}"))
        steps.append((infer_roberta, (fold,), f"ruRoBERTa · фолд {fold + 1}"))
    reused = 0
    key = cache_key(split, dev, batch_size)
    cache = ROOT / "outputs" / "generate" / split
    cache.mkdir(parents=True, exist_ok=True)
    for index, (fn, args, title) in enumerate(steps, 1):
        name = f"{fn.__name__}_{args[0]}" if args else fn.__name__
        marker = cache / f"{name}.json"
        stage(f"{split}/{name} {index}/{len(steps)}", f"[{index:02}/{len(steps)}] {title}")
        if resume and marker.exists():
            saved = json.loads(marker.read_text())
            path = CKPT / saved["path"]
            if saved["key"] == key and path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == saved["sha"]:
                reused += 1
                console.print("  Из кеша · контрольная сумма совпала", style="green")
                continue
        marker.unlink(missing_ok=True)
        start = time.monotonic()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        default_size = 48 if fn is infer_fusion and dev.type == "cuda" else 8
        console.print("  Загрузка модели…", style="dim")
        path = fn(*args, split, dev, batch_size or default_size, (index, len(steps)))
        memory = ""
        if dev.type == "cuda":
            memory = (f" · пик VRAM {torch.cuda.max_memory_allocated() / GIB:.2f} ГиБ"
                      f" · резерв {torch.cuda.max_memory_reserved() / GIB:.2f} ГиБ")
        release_memory(dev)
        temp = marker.with_suffix(".tmp")
        temp.write_text(json.dumps({"key": key, "path": str(path.relative_to(CKPT)),
                                    "sha": hashlib.sha256(path.read_bytes()).hexdigest()}))
        temp.replace(marker)
        console.print(f"  Готово · {duration(time.monotonic() - start)}{memory}", style="green")
    console.print(f"  Модели {len(steps)}/{len(steps)} · из кеша {reused}", style="bold")


def write_answer(frame: pd.DataFrame) -> None:
    answer = frame[["chat_id", "target_price"]]
    if len(answer) != 3349 or answer.chat_id.duplicated().any() or answer.target_price.eq("").any():
        raise SystemExit("Generated answer failed format checks")
    temp = ANSWER.with_suffix(".csv.tmp")
    temp.write_bytes(answer.to_csv(index=False, lineterminator="\n").encode())
    checked = pd.read_csv(temp, dtype=str, keep_default_na=False)
    if not checked.equals(answer.reset_index(drop=True)):
        raise SystemExit("answer.csv failed validation after writing")
    temp.replace(ANSWER)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Also compute validation Macro-F1")
    parser.add_argument("--resume", action="store_true", help="Reuse completed model predictions")
    parser.add_argument("--batch-size", type=int, help="Override the per-model batch size limit")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    start = time.monotonic()
    console.rule("[bold cyan]Avito 2026 · Извлечение цены")
    console.print("Проверка весов и конфигурации…")
    require_weights()
    dev = device()
    hardware = dev.type.upper()
    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(dev)
        hardware += f" · {props.name} · {props.total_memory / GIB:.1f} ГиБ VRAM"
    console.print(f"Устройство  {hardware} · RAM системы {psutil.virtual_memory().total / GIB:.1f} ГиБ")
    console.print(f"Батч        {args.batch_size or 'авто'} · "
                  f"{'продолжение из кеша' if args.resume else 'полный расчёт'}")
    for split in (("test", "val") if args.validate else ("test",)):
        console.rule(f"[bold]{split}.csv")
        stage(f"{split}/prepare", "Подготовка диалогов")
        prepare_split(split)
        pack_all([split])
        console.print("  Подготовка входов для определения цены…")
        rebuild_presence_data([split])
        run_local(split, dev, args.batch_size, args.resume)
        stage(f"{split}/stack", "CatBoost · объединение оценок и выбор цены")
        frame = mix_split(split)
        if split == "test":
            write_answer(frame)
            missing = int(frame.target_price.eq("NONE").sum())
            console.print(f"  answer.csv · {len(frame)} строк · с ценой {len(frame) - missing} · NONE {missing}",
                          style="bold green")
            console.print("  CSV проверен · дубликатов ID 0 · пустых ответов 0")
        else:
            console.print(f"  val Macro-F1: {macro_f1(frame):.5f}", style="bold green")
    console.rule(f"[bold green]Готово · {duration(time.monotonic() - start)}")


if __name__ == "__main__":
    main()
