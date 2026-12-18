"""Run from the project root using pythonw.exe under Windows Task Scheduler."""
import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

here = Path(__file__).resolve().parent
output = Path("outputs/checkpoints/qwen35/train-8")
log = here / "training.log"
if (output / "adapter/adapter_model.safetensors").exists():
    sys.exit("Adapter already exists")
with log.open("a", encoding="utf-8", buffering=1) as stream:
    print("START", datetime.now().isoformat(timespec="seconds"), file=stream)
    try:
        cmd = [str(Path(sys.executable).with_name("python.exe")), "-u", str(here / "train.py"),
               "--train", "--micro", "8"]
        if (output / "resume.pt").exists():
            cmd.append("--resume")
        result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
                                env=dict(os.environ, PYTHONUTF8="1", HF_HUB_OFFLINE="1",
                                         HF_HUB_DISABLE_PROGRESS_BARS="1"))
        code = result.returncode
    except Exception:
        traceback.print_exc(file=stream)
        code = 1
    print("END", code, datetime.now().isoformat(timespec="seconds"), file=stream)
sys.exit(code)
