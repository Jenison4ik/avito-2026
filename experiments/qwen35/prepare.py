"""Подготовка train из ноутбука 02. Запуск из корня проекта."""
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

MODEL = Path("models/Qwen3.5-4B")
CACHE = Path("data/processed/qwen35_train.json")
LIMIT = 512
INSTRUCTION = (
    "Верни дословно максимальную цену, которую покупатель предложил или считает приемлемой. "
    "Для диапазона бери верхнюю границу. Не учитывай скидку, доставку и доплату. "
    "Сохрани написание. Если цены нет, ответь NONE. Только ответ."
)


def prompt(tokenizer, row):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{INSTRUCTION}\n{row['vertical']}\n{row['context']}"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    source = CACHE.with_name("train.jsonl").read_bytes()
    rows = [json.loads(line) for line in source.splitlines()]
    samples = []
    skipped = 0
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        prompts = tok([prompt(tok, r) for r in batch], add_special_tokens=False)["input_ids"]
        targets = tok([r["target"] for r in batch], add_special_tokens=False)["input_ids"]
        for row, x, y in zip(batch, prompts, targets, strict=True):
            assert tok.decode(y) == row["target"]
            # Без обрезки: цена может быть в любой части чата.
            if len(x) + len(y) > LIMIT:
                skipped += 1
                continue
            samples.append([x + y, len(y) + 1])
    lengths = sorted(len(x) for x, _ in samples)
    print(dict(train=len(rows), used=len(samples), skipped=skipped, median=lengths[len(lengths)//2],
               longest=lengths[-1], answer_max=max(y for _, y in samples)))
    payload = dict(source=hashlib.sha256(source).hexdigest(), samples=samples,
                   pad=tok.pad_token_id, eos=tok.eos_token_id)
    temp = CACHE.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    temp.replace(CACHE)


if __name__ == "__main__":
    main()
