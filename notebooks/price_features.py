"""Признаки кандидатов для CatBoost в ноутбуках 14 и 15."""

import math
import re

import pandas as pd

MULT_MLN = re.compile(r"(?:млн|миллион|мильон|милион|лям|лимон|\bмл\.?\b|\bм\b|(?<=\d)м\b)", re.I)
MULT_THS = re.compile(r"(?:тыс|тысяч|тыщ|т\.?\s*р|тр\b|(?<![^\W\d_])[кk]\b|\bт\.?\b|(?<=\d)т\b|штук|косар)", re.I)
CURRENCY_RE = re.compile(r"(?:руб|р\.?\b|₽|тыс|т\.?\s*р|млн|лям|(?<![^\W\d_])[кk]\b)", re.I)
OFFER_RE = re.compile(r"(?:заберу|готов|предлож|дам\b|максимум|край|отдадите|отдайте|за\s+$)", re.I)
SELL_RE = re.compile(r"(?:продам|продаю|выкуп|конкурент|фирма|услуг|массаж|ремонт|прайс)", re.I)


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


def build_feature_table(records, ctx_map, is_test=False):
    rows = []
    for group_id, rec in enumerate(records):
        chat_id = rec["chat_id"]
        vertical = rec["vertical"]
        target = rec.get("target", "")
        context = ctx_map.get(chat_id, "")
        ctx_len = max(len(context), 1)
        buyer_turns = [m.start() for m in re.finditer(r"Покупатель: ", context)]
        num_buyer_turns = max(len(buyer_turns), 1)

        top_k = rec["top_k"]
        none_prob = float(rec["none_prob"])

        # Базовые статистики по кандидатам диалога
        scores = [float(c["score"]) for c in top_k]
        probs = [float(c["prob"]) for c in top_k]
        max_score = scores[0] if scores else -10.0
        second_score = scores[1] if len(scores) > 1 else -10.0
        third_score = scores[2] if len(scores) > 2 else -10.0
        num_pos0 = sum(s > 0.0 for s in scores)
        num_neg1 = sum(s > -1.0 for s in scores)
        num_neg2 = sum(s > -2.0 for s in scores)
        all_p = probs + [none_prob]
        entropy = -sum(p * math.log(max(p, 1e-12)) for p in all_p)

        amounts = [parse_price_rub(c["text"]) for c in top_k]
        valid_all = [a for a in amounts if not math.isnan(a)]
        valid_pos0 = [a for a, s in zip(amounts, scores) if not math.isnan(a) and s > 0.0]
        valid_neg1 = [a for a, s in zip(amounts, scores) if not math.isnan(a) and s > -1.0]
        valid_neg2 = [a for a, s in zip(amounts, scores) if not math.isnan(a) and s > -2.0]

        max_amt_all = max(valid_all) if valid_all else math.nan
        max_amt_pos0 = max(valid_pos0) if valid_pos0 else math.nan
        max_amt_neg1 = max(valid_neg1) if valid_neg1 else math.nan
        max_amt_neg2 = max(valid_neg2) if valid_neg2 else math.nan
        top1_amt = amounts[0] if amounts else math.nan
        top1_text = top_k[0]["text"] if top_k else ""

        # Уникальные суммы среди кандидатов со скором > -1
        sorted_neg1 = sorted(set(valid_neg1), reverse=True)

        # 1) Строка-кандидат для NONE
        rows.append({
            "group_id": group_id,
            "chat_id": chat_id,
            "vertical": vertical,
            "fold": rec.get("fold", -1),
            "cand_text": "NONE",
            "target": target,
            "label": 0 if is_test else int(target == "NONE"),
            "is_none": 1,
            "bert_score": 0.0,
            "bert_prob": none_prob,
            "bert_rank": -1,
            "gap_to_best": 0.0 - max_score,
            "gap_to_second": 0.0 - second_score,
            "gap_to_third": 0.0 - third_score,
            "max_span_score": max_score,
            "second_span_score": second_score,
            "top1_minus_top2": max_score - second_score,
            "num_pos0": num_pos0,
            "num_neg1": num_neg1,
            "num_neg2": num_neg2,
            "entropy": entropy,
            "none_prob": none_prob,
            "has_amount": 0,
            "log_amount": -1.0,
            "is_max_amt_all": 0,
            "is_max_amt_pos0": 0,
            "is_max_amt_neg1": 0,
            "is_max_amt_neg2": 0,
            "amt_rank_neg1": -1,
            "ratio_to_top1_amt": -1.0,
            "ratio_to_max_neg1": -1.0,
            "diff_log_to_top1": 0.0,
            "rel_char_pos": -1.0,
            "rel_turn_pos": -1.0,
            "is_last_buyer_turn": 0,
            "num_buyer_turns": num_buyer_turns,
            "ctx_len": ctx_len,
            "span_len": 0,
            "span_words": 0,
            "has_digit": 0,
            "ends_with_punct": 0,
            "has_currency": 0,
            "is_sub_of_top1": 0,
            "contains_top1": 0,
            "prev_has_offer": 0,
            "prev_has_sell": 0,
            "ctx_has_sell": int(bool(SELL_RE.search(context))),
        })

        # 2) Строки-кандидаты для top-15 спанов
        for rank, c in enumerate(top_k):
            text = c["text"]
            score = float(c["score"])
            prob = float(c["prob"])
            start, end = int(c["start"]), int(c["end"])
            amt = amounts[rank]
            has_amt = int(not math.isnan(amt))

            # Номер реплики покупателя
            turn_idx = sum(1 for pos in buyer_turns if pos <= start) - 1
            turn_idx = max(turn_idx, 0)
            rel_turn = turn_idx / max(num_buyer_turns - 1, 1) if num_buyer_turns > 1 else 1.0
            is_last_turn = int(turn_idx == num_buyer_turns - 1)

            prev_ctx = context[max(0, start - 60):start]
            if has_amt and not math.isnan(top1_amt) and top1_amt > 0:
                ratio_top1 = min(amt / top1_amt, 100.0)
                diff_log_top1 = math.log1p(amt) - math.log1p(top1_amt)
            else:
                ratio_top1 = -1.0
                diff_log_top1 = 0.0

            ratio_max_neg1 = min(amt / max_amt_neg1, 100.0) if (has_amt and not math.isnan(max_amt_neg1) and max_amt_neg1 > 0) else -1.0
            amt_rank = sorted_neg1.index(amt) if (has_amt and amt in sorted_neg1) else -1

            rows.append({
                "group_id": group_id,
                "chat_id": chat_id,
                "vertical": vertical,
                "fold": rec.get("fold", -1),
                "cand_text": text,
                "target": target,
                "label": 0 if is_test else int(target != "NONE" and text == target),
                "is_none": 0,
                "bert_score": score,
                "bert_prob": prob,
                "bert_rank": rank,
                "gap_to_best": score - max_score,
                "gap_to_second": score - second_score,
                "gap_to_third": score - third_score,
                "max_span_score": max_score,
                "second_span_score": second_score,
                "top1_minus_top2": max_score - second_score,
                "num_pos0": num_pos0,
                "num_neg1": num_neg1,
                "num_neg2": num_neg2,
                "entropy": entropy,
                "none_prob": none_prob,
                "has_amount": has_amt,
                "log_amount": math.log1p(amt) if has_amt else -1.0,
                "is_max_amt_all": int(has_amt and not math.isnan(max_amt_all) and amt == max_amt_all),
                "is_max_amt_pos0": int(has_amt and not math.isnan(max_amt_pos0) and amt == max_amt_pos0),
                "is_max_amt_neg1": int(has_amt and not math.isnan(max_amt_neg1) and amt == max_amt_neg1),
                "is_max_amt_neg2": int(has_amt and not math.isnan(max_amt_neg2) and amt == max_amt_neg2),
                "amt_rank_neg1": amt_rank,
                "ratio_to_top1_amt": ratio_top1,
                "ratio_to_max_neg1": ratio_max_neg1,
                "diff_log_to_top1": diff_log_top1,
                "rel_char_pos": start / ctx_len,
                "rel_turn_pos": rel_turn,
                "is_last_buyer_turn": is_last_turn,
                "num_buyer_turns": num_buyer_turns,
                "ctx_len": ctx_len,
                "span_len": len(text),
                "span_words": len(text.split()),
                "has_digit": int(any(ch.isdigit() for ch in text)),
                "ends_with_punct": int(text[-1] in ".,!?;:)" if text else False),
                "has_currency": int(bool(CURRENCY_RE.search(text))),
                "is_sub_of_top1": int(rank > 0 and text in top1_text and text != top1_text),
                "contains_top1": int(rank > 0 and top1_text in text and text != top1_text),
                "prev_has_offer": int(bool(OFFER_RE.search(prev_ctx))),
                "prev_has_sell": int(bool(SELL_RE.search(prev_ctx))),
                "ctx_has_sell": int(bool(SELL_RE.search(context))),
            })
    return pd.DataFrame(rows)
