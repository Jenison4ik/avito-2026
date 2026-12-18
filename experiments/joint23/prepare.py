import json, gzip, sys, re, bisect
from pathlib import Path
from transformers import AutoTokenizer

sys.path.insert(0, str(Path("experiments/qwen35").resolve()))
from prepare import prompt

tok = AutoTokenizer.from_pretrained(
    "outputs/checkpoints/qwen4/tokenizer", local_files_only=True
)


def encode(r):
    s = r["context"]
    t = prompt(tok, r)
    base = t.index(s.rstrip()) if s.strip() else 0
    z = tok(t, add_special_tokens=False, return_offsets_mapping=True)
    offsets = z.offset_mapping
    stops = [b - base for a, b in offsets]
    spans = []
    for _, a, b in r["buyer_turns"]:
        words = list(re.finditer(r"\d+|[^\W\d]+|[^\s\w]", s[a:b]))
        for i, m in enumerate(words):
            if not m[0][0].isalnum():
                continue
            u = a + m.start()
            l = bisect.bisect_right(stops, u)
            for n in words[i : i + 24]:
                v = a + n.end()
                h = bisect.bisect_left(stops, v)
                if h - l >= 24:
                    break
                if n[0][-1].isalnum() or n[0] in "₽.$€":
                    spans.append([l, h, u, v, u + base - offsets[l][0], stops[h] - v])
    return z.input_ids, spans


import numpy as np
from collections import defaultdict

for split in ("train", "val", "test"):
    items = []
    lookup = []
    miss = skip = 0
    f = np.load("data/processed/" + split + ".npz")
    windows = defaultdict(list)
    for i, idx in enumerate(f["example_index"]):
        windows[int(idx)].append(i)
    arr, types, offsets, mask = [
        f[k]
        for k in ("input_ids", "token_type_ids", "offset_mapping", "attention_mask")
    ]
    rows = list(map(json.loads, open("data/processed/" + split + ".jsonl")))
    folds = np.full(len(rows), -1)
    if split == "train":
        strata = {}
        for i, r in enumerate(rows):
            strata.setdefault((r["vertical"], r["target"] != "NONE"), []).append(i)
        rng = np.random.default_rng(42)
        for key, inds in sorted(strata.items()):
            rng.shuffle(inds)
            folds[inds] = np.arange(len(inds)) % 3
        assert len(set(r["chat_id"] for r in rows)) == len(rows)
        print(np.bincount(folds))
    for index, line in enumerate(open("data/processed/" + split + ".jsonl")):
        r = json.loads(line)
        ids, spans = encode(r)
        gold = (
            []
            if split == "test"
            else [
                i + 1
                for i, (_, _, u, v, _, _) in enumerate(spans)
                if r["context"][u:v] == r["target"]
            ]
            if r["target"] != "NONE"
            else [0]
        )
        if not gold:
            miss += 1
        if split == "train" and (not gold or len(ids) > 512):
            skip += 1
        win = []
        mapping = {}
        for j in windows[index]:
            size = int(mask[j].sum())
            for k, (a, b) in enumerate(offsets[j, :size].tolist()):
                if a >= 0:
                    for p in range(a, b):
                        mapping.setdefault(p, []).append((len(win), k))
            win.append([arr[j, :size].tolist(), int(types[j, :size].argmax())])
        coords = []
        for l, h, u, v, x, y in spans:
            match = next(
                (
                    (j, a, b)
                    for j, a in mapping.get(u, [])
                    for z, b in mapping.get(v - 1, [])
                    if j == z
                ),
                (-1, 0, 0),
            )
            coords.append([l, h, x, y, *match])
        items.append(
            [
                ids,
                coords,
                gold if split == "train" else [],
                win,
                ["Goods", "Transport", "Realty", "Services"].index(r["vertical"]),
            ]
        )
        lookup.append([r["chat_id"], [[u, v] for l, h, u, v, x, y in spans]])
    print(split, len(items), miss, skip, max(len(x[1]) for x in items), flush=True)
    with gzip.open(
        "outputs/checkpoints/joint23/inputs/" + split + ".gz", "wt", compresslevel=2
    ) as f:
        json.dump(items, f)
    json.dump(
        lookup, open("outputs/checkpoints/joint23/" + split + "_lookup.json", "w")
    )
    json.dump(
        folds.tolist(),
        open("outputs/checkpoints/joint23/inputs/" + split + "_folds.json", "w"),
    )
