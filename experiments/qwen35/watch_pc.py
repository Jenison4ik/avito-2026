"""Read-only training dashboard. Closing this window does not stop training."""
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

log = Path(__file__).with_name("training.log")
checkpoint = Path("outputs/checkpoints/qwen35/train-8/resume.pt")
pattern = re.compile(r"^(\d+)/(\d+) (.+?) ([\d.]+)s/step", re.M)
os.system("title Avito - Qwen3.5-4B - LoRA")
while True:
    data = log.read_text(encoding="utf-8", errors="replace").split("START ")[-1] if log.exists() else ""
    steps = pattern.findall(data)
    end = re.search(r"^END (\d+)", data, re.M)
    now = datetime.now()
    os.system("cls")
    print("  AVITO    /    Qwen3.5-4B    /    LoRA                     ", now.strftime("%H:%M:%S"))
    print("  " + "=" * 70)
    if steps:
        i, n, info, dt = steps[-1]
        i, n, dt = int(i), int(n), float(dt)
        filled = int(50*i/n)
        print(f"\n  Эпоха 1/1     Шаг {i:,} из {n:,}     {100*i/n:.2f}%")
        print("  [" + "#"*filled + "-"*(50-filled) + "]")
        last = datetime.fromtimestamp(log.stat().st_mtime)
        eta = last + timedelta(seconds=(n-i)*dt)
        print(f"\n  Темп {dt:.2f} с/шаг    {60/dt:.1f} шагов/мин")
        if not end:
            if (now-last).total_seconds() > 90:
                print("  Нет новых данных более 90 секунд. Проверьте журнал.")
            else:
                print(f"  Осталось примерно {max(0,round((eta-now).total_seconds()/60))} мин    Финиш около {eta:%H:%M:%S}")
        print("\n  " + info.replace(" free=", "\n  free="))
        print("\n  Последние замеры     Шаг       Loss       Секунд/шаг")
        for step, _, line, speed in steps[-5:]:
            loss = line.split("loss=")[1].split()[0]
            print(f"                       {step:>4}     {loss:>7}       {speed}")
    elif not end:
        print("  Загрузка модели и подготовка первого шага...")
    if checkpoint.exists():
        print(f"\n  Чекпойнт на диске от {datetime.fromtimestamp(checkpoint.stat().st_mtime):%H:%M:%S}")
    if end:
        print("  Обучение завершено. Адаптер сохранён." if end[1]=="0" else "  Ошибка обучения.\n"+data[-600:])
        input("  Enter для выхода")
        break
    print("  Это окно можно закрыть. Обучение продолжится.")
    time.sleep(3)
