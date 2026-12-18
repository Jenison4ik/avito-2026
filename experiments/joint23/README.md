# Совместный ранжировщик №23

Запускайте из корня проекта. Для просмотра метрик и графиков достаточно ноутбука, исходных данных после №02 и ноутбука №20. Предсказания сохранены как пары координат в метаданных. Для проверки весов положите joint.pt в outputs/checkpoints/joint23. Файл содержит RuBERT, LoRA и головы. Для запуска самой модели потребуются базовые веса Qwen4 из ревизии, указанной в cloud.py.

## Повторное обучение

Нужны uv, окружение проекта, Modal 1.7.1, токенизатор Qwen4 из tokenizer-compat той же ревизии в outputs/checkpoints/qwen4/tokenizer, файлы №02 и models/ruBert-base/config.json. Для нового запуска укажите новое имя тома в cloud.py и подставьте его в команды ниже. Предыдущий том используется только для чтения bert.bin, в другом аккаунте замените его томом с оригинальным pytorch_model.bin под именем bert.bin. Входы содержат обратимые токены и не предназначены для публикации. Облако платное.

    mkdir -p outputs/checkpoints/joint23/inputs
    cp models/ruBert-base/config.json outputs/checkpoints/joint23/inputs/
    uv run python experiments/joint23/prepare.py
    modal run experiments/joint23/cloud.py::fetch
    modal volume put "$VOLUME" outputs/checkpoints/joint23/inputs /inputs
    modal run --detach experiments/joint23/cloud.py::train

После завершения скачайте из /run файлы joint.pt, history.json, val.json и test.json в отдельную папку. Для нового результата используйте соответствующие lookup-файлы из prepare.py. Нулевой индекс означает NONE, для положительного индекса j берите границы lookup[i][1][j-1] и срез context[start:end]. Порядок веток — совместная, RuBERT, Qwen4, среднее. При повторном обучении обновите снимок в метаданных ноутбука перед пересчётом метрик. При удалении временного тома убедитесь, что скачали все результаты. Старый том RuBERT оставьте без изменений.
