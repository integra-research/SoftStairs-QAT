'''Run from the repository root with .venv/bin/python experiments/EXP-DSQ/reg1.py.'''
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
os.chdir(root)
artifacts = Path("experiments/EXP-DSQ/artifacts")
artifacts.mkdir(exist_ok=True)
lock = (artifacts / "reg1.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
alphas = ["0", "0.0625", "0.125", "0.25", "0.5", "1"]
common = "--regularized --deit-food101 --seed 0 --split-seed 0 --device cuda --workers 4 --batch-size 64 --epochs 15 --lr 0.0001".split()
failed = []
for bits in ("2", "4"):
    for alpha in [None, *alphas]:
        folder = Path("experiments/BL" if alpha is None else "experiments/EXP-DSQ")
        variant = "exp-baseline" if alpha is None else "dsq-temp-alpha-" + alpha
        pattern = f"deit-s16-food101-reg1-{variant}-b{bits}-seed0-*/run.json"
        if any(json.loads(p.read_text())["status"] == "completed"
               for p in (folder / "artifacts").glob(pattern)):
            continue
        extra = ["--mode", "softstairs"] if alpha is None else ["--alpha", alpha]
        cmd = [sys.executable, "-u", str(folder / "run.py"), *extra, *common, "--bits", bits]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    plot = [sys.executable, str(artifacts.parent / "plot_deit_food101_b4.py"), "--reg1", bits]
    if subprocess.run(plot, env=dict(os.environ, MPLBACKEND="Agg")).returncode:
        failed.append(bits)
if failed:
    raise RuntimeError(f"Plot failed for {failed}")
print("reg1 completed")
