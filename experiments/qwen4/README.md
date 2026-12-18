# Эксперимент 22

Ноутбук читает локальные данные в outputs/checkpoints/qwen4. Для просмотра достаточно его сохранённых выводов. Веса четырёх голов, история потерь и выбор индексов находятся в results.json. Исходные чаты, токены и промежуточные кандидаты в Git не добавляются.

Для повторения используйте корень проекта, окружение uv из проекта, Modal 1.7.1 и артефакты №20. В outputs/checkpoints/qwen4 поместите каталоги fold0, fold1, fold2 со scores в oof.npz, val.npz, test.npz из №20. В tok35old нужны файлы config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja из исходной base №20. В tokenizer поместите tokenizer.json, tokenizer_config.json, chat_template.jinja из tokenizer-compat модели Qwen/Qwen4-35B-A3B на ревизии c93e56b88723044caa5fb44d752795e41f7a0cc8.

Запуск облачных команд платный. Используйте отдельный чистый том. Для новых входов нельзя использовать старый votes.json. Входы содержат обратимые токены, оценки и индексы правильных ответов только на train. Не публикуйте их.

    uv run python experiments/qwen4/prepare22.py
    modal run experiments/qwen4/cloud.py::fetch
    modal volume put avito22-q4-c93e56b outputs/checkpoints/qwen4/inputs.json /inputs.json
    modal run --detach experiments/qwen4/cloud.py::experiment
    modal volume get avito22-q4-c93e56b /results.json outputs/checkpoints/qwen4/results.json

Дождитесь окончания каждого шага. После проверки снимка на диске удалите только свой временный том с весами Qwen4, чтобы не оплачивать длительное хранение. Модель из №20, её тома и корневой answer.csv не изменяются.
