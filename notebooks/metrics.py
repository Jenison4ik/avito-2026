"""Общие проверки и метрика для ноутбуков."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

VERTICALS = ("Goods", "Transport", "Realty", "Services")


def project_root() -> Path:
    root = Path.cwd()
    if root.name == "notebooks":
        root = root.parent
    return root


def read_split(root: Path, split: str) -> pd.DataFrame:
    path = root / "data" / "raw" / f"{split}.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    expected = {"chat_id", "vertical", "payload"}
    if split != "test":
        expected.add("target")
    missing = expected - set(frame.columns)
    if missing:
        raise FileNotFoundError(f"{path} is missing columns: {sorted(missing)}")
    return frame


def parse_messages(payload: str) -> list[dict]:
    messages = json.loads(payload)
    if not isinstance(messages, list):
        raise ValueError("payload must be a JSON list")
    return messages


def buyer_texts(payload: str) -> list[str]:
    return [message["text"] for message in parse_messages(payload) if not message["side"]]


def attach_predictions(frame: pd.DataFrame, predictions: pd.DataFrame, column: str) -> pd.DataFrame:
    pred = predictions[["chat_id", column]].copy()
    pred["chat_id"] = pred["chat_id"].astype(str)
    merged = frame.merge(pred, on="chat_id", how="left", validate="one_to_one")
    if merged[column].isna().any() or merged[column].eq("").any():
        raise ValueError(f"Missing predictions in column {column}")
    return merged


def score_table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = []
    for vertical in VERTICALS:
        part = frame[frame.vertical == vertical]
        predicted = part[column].ne("NONE")
        labeled = part["target"].ne("NONE")
        correct = predicted & labeled & part[column].eq(part["target"])
        precision_n = int(predicted.sum())
        target_n = int(labeled.sum())
        hit_n = int(correct.sum())
        denom = precision_n + target_n
        f1 = 0.0 if denom == 0 else 2 * hit_n / denom
        rows.append(
            {
                "vertical": vertical,
                "F1": f1,
                "C": hit_n,
                "P": precision_n,
                "T": target_n,
                "extra": int((predicted & ~labeled).sum()),
                "miss": int((~predicted & labeled).sum()),
                "wrong": int((predicted & labeled & part[column].ne(part["target"])).sum()),
            }
        )
    table = pd.DataFrame(rows).set_index("vertical")
    table.loc["Macro-F1"] = {
        "F1": float(table["F1"].mean()),
        "C": int(table["C"].sum()),
        "P": int(table["P"].sum()),
        "T": int(table["T"].sum()),
        "extra": int(table["extra"].sum()),
        "miss": int(table["miss"].sum()),
        "wrong": int(table["wrong"].sum()),
    }
    return table


def macro_f1(frame: pd.DataFrame, column: str) -> float:
    return float(score_table(frame, column).loc["Macro-F1", "F1"])
