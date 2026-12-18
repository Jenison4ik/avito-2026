"""Поиск весов и метрик одного запуска. Пути AVITO_* задаются от корня проекта."""

import json
import os
from pathlib import Path


# У 06 и 09 общая папка, но разные настройки learning_rate.
MODELS = {
    "03": ("rubert_qa", "AVITO_QA_CHECKPOINT"),
    "04": ("rubert_qa_asymmetric", "AVITO_ASYMMETRIC_CHECKPOINT"),
    "06": ("span_ranking", "AVITO_SPAN_CHECKPOINT"),
    "09": ("span_ranking", "AVITO_LAYERWISE_CHECKPOINT"),
    "10": ("span_ranking_v2", "AVITO_V2_BASE_CHECKPOINT"),
    "11": ("rubert_large_v2", "AVITO_V2_LARGE_CHECKPOINT"),
}


def checkpoint(root, model, *, predictions=False, optional=False):
    """Явный путь имеет приоритет. Иначе выбираем лучший полный запуск по val."""
    folder, variable = MODELS[model]
    qa = model in {"03", "04"}

    def complete(path):
        weights = ((path / "config.json").is_file() and
                   (any(path.glob("*.safetensors")) or (path / "pytorch_model.bin").is_file())
                   if qa else path.is_file())
        return weights and (not predictions or (path.parent / "val_predictions.csv").is_file())

    override = os.getenv(variable)
    if override:
        path = root / Path(override).expanduser()
        if not complete(path):
            raise FileNotFoundError(f"Проверьте {variable} и файлы запуска: {path}")
        return path

    candidates = []
    directory = root / "outputs" / "checkpoints" / folder / "full"
    for metadata in directory.glob("*/best_epoch.json"):
        run = metadata.parent
        path = run / ("best" if qa else "best.pt")
        if not complete(path):
            continue
        try:
            settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
            score = float(json.loads(metadata.read_text(encoding="utf-8"))["macro_f1"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if not 0 <= score <= 1 or settings.get("smoke_run"):
            continue
        lr = settings.get("learning_rate")
        if model == "06" and lr != 2e-5:
            continue
        if model == "09" and not isinstance(lr, dict):
            continue
        candidates.append((score, path))

    if candidates:
        return max(candidates)[1]
    if optional:
        return None
    required = " и val_predictions.csv" if predictions else ""
    raise FileNotFoundError(
        f"Нужны веса{required} из ноутбука {model}. Запустите его или задайте {variable}."
    )
