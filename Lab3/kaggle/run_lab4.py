"""Kaggle entry point (started by kernels/*/kernel.py): downloads the data, then runs Lab 4.

Lab4/data         the handout's Google Drive folder
Lab4/checkpoints  linked to /kaggle/working/checkpoints, so what you save there is kept
Resume: checkpoints of a kernel listed in "kernel_sources" are copied in before the run.
"""
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODE = os.environ["LAB4_MODE"]  # "smoke", or a module to run: "transformer.train", "lstm.train", etc.
LAB = Path(__file__).resolve().parent.parent
OUT = Path("/kaggle/working/checkpoints")


def run(*cmd):
    print("+", *cmd, flush=True)
    subprocess.run(cmd, check=True)


os.chdir(LAB)
run("nvidia-smi")
run(sys.executable, "-m", "pip", "install", "-q", "gdown")
run(sys.executable, "-m", "shared.download_data")

OUT.mkdir(parents=True, exist_ok=True)
for previous in glob.glob("/kaggle/input/**/checkpoints", recursive=True):
    shutil.copytree(previous, OUT, dirs_exist_ok=True)
    print("resumed from", previous, flush=True)
os.symlink(OUT, LAB / "checkpoints")

print("data files:")
for f in sorted(p for p in (LAB / "data").rglob("*") if p.is_file()):
    print(f"  {f.relative_to(LAB).as_posix()}  {f.stat().st_size:,} bytes")

if MODE == "smoke":
    run(sys.executable, "-c",
        "import torch, transformers, shared.data, transformer.decode, transformer.config, transformer.train, transformer.model.model, lstm.decode, lstm.config, lstm.train, lstm.model.model;"
        "x = torch.ones(2, 2, device='cuda');"
        "print('torch', torch.__version__, '| transformers', transformers.__version__,"
        " '|', torch.cuda.get_device_name(0), '| gpu sum', (x @ x).sum().item());"
        "print('SMOKE OK')")
else:
    run(sys.executable, "-u", "-m", MODE)
