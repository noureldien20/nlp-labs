# Kaggle kernel stub: unpack the Lab 4 code (filled in by push.py) and run it in "lstm.experiments" mode.
import base64
import io
import os
import subprocess
import sys
import zipfile

CODE = "@@CODE@@"

os.environ["LAB4_MODE"] = "lstm.experiments"
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall("/tmp/Lab4")
subprocess.run([sys.executable, "/tmp/Lab4/kaggle/run_lab4.py"], check=True)
