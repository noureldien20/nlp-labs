"""Send the current Lab 4 code to Kaggle and start a run.

    python Lab4/kaggle/push.py smoke    # short check: GPU, data download, imports
    python Lab4/kaggle/push.py train    # runs train.py
    python Lab4/kaggle/push.py experiments    # runs experiments.py

The GitHub repo is private, so Kaggle cannot clone it. The .py files are zipped into the
kernel instead. It sends the files on disk, committed or not.
"""
import argparse
import base64
import io
import shutil
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent


def bundle():
    files = [
        *LAB.glob("shared/**/*.py"),
        *LAB.glob("transformer/**/*.py"),
        *LAB.glob("lstm/**/*.py"),
        HERE / "run_lab4.py",
    ]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            z.write(f, f.relative_to(LAB).as_posix())
            print("  +", f.relative_to(LAB).as_posix())
    return base64.b64encode(buffer.getvalue()).decode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kernel", choices=sorted(p.name for p in (HERE / "kernels").iterdir()))
    parser.add_argument("--dry-run", action="store_true", help="build the kernel without sending it")
    args = parser.parse_args()

    source, build = HERE / "kernels" / args.kernel, HERE / "build" / args.kernel
    build.mkdir(parents=True, exist_ok=True)
    shutil.copy(source / "kernel-metadata.json", build)
    stub = (source / "kernel.py").read_text(encoding="utf-8")
    (build / "kernel.py").write_text(stub.replace("@@CODE@@", bundle()), encoding="utf-8")
    if not args.dry_run:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(build)], check=True)


if __name__ == "__main__":
    main()
