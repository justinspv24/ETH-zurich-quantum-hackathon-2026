"""
Re-run the three base models (C_PINN, Q_PINN, Matched MLP) with EPOCHS=5000,
N_SEEDS=5 — matching Q_PINN_2's setup — without disturbing the existing
qpinn_2 entry already in artifacts/results.json.

Usage:
    ETH/bin/python experiments/run_base_5000_5seeds.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

# stash qpinn_2 entry before the runner overwrites results
ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
RJ = ARTIFACTS / "results.json"
RJS = ARTIFACTS / "results.js"

stashed_qpinn2 = None
if RJ.exists():
    data = json.load(open(RJ))
    if isinstance(data, dict):
        stashed_qpinn2 = data.get("qpinn_2")
    elif isinstance(data, list):
        stashed_qpinn2 = next((m for m in data if m.get("id") == "qpinn_2"), None)
print(f"[wrapper] stashed Q_PINN_2 entry: {stashed_qpinn2 is not None}")

# import the runner module and override its config constants
sys.path.insert(0, str(ROOT))
from experiments import run_ablation as runner  # noqa: E402

runner.N_SEEDS = 5
runner.EPOCHS = 5000
print(f"[wrapper] running with N_SEEDS={runner.N_SEEDS}, EPOCHS={runner.EPOCHS}")

runner.main()

# merge qpinn_2 back into both files
if stashed_qpinn2 is not None:
    print("[wrapper] merging Q_PINN_2 back into results.json / results.js …")
    data = json.load(open(RJ))
    if isinstance(data, dict):
        data["qpinn_2"] = stashed_qpinn2
        out_arr = list(data.values())
    else:
        # ensure no duplicate id then append
        data = [m for m in data if m.get("id") != "qpinn_2"] + [stashed_qpinn2]
        out_arr = data

    with open(RJ, "w") as f:
        json.dump(data, f, indent=2)
    with open(RJS, "w") as f:
        f.write("// Auto-generated — do not edit by hand.\n")
        f.write(f"window.RESULTS = {json.dumps(out_arr, indent=2)};\n")
    print("[wrapper] done.")
else:
    print("[wrapper] no Q_PINN_2 to merge — proceeding with whatever the runner wrote")
