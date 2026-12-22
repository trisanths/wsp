"""Read the final cross-family runs and compare the same seed in each arm."""

import json
from pathlib import Path
from statistics import mean, stdev

ROWS = Path(__file__).resolve().parents[1] / "results" / "wi_xfam" / "rows"
ARMS = ("identity_l", "scrambled_l", "fullft", "graft_lora")
SEEDS = (1, 2, 3)


def load(arm, seed):
    path = ROWS / f"{arm}_{seed}_final.json"
    r = json.loads(path.read_text())
    if (r["name"], r["seed"], r["config"]["tag"]) != (arm, seed, "_final"):
        raise ValueError(f"row does not match filename: {path.name}")
    if not 0 <= r["scores"]["mmlu_held"] <= 1:
        raise ValueError(f"bad accuracy in {path.name}")
    if r["train_steps"] != (4000 if arm == "graft_lora" else 4600):
        raise ValueError(f"unexpected task step count: {path.name}")
    return r


def main():
    runs = {a: [load(a, s) for s in SEEDS] for a in ARMS}
    if len({(r["pool"], r["params_base"]) for arm in runs.values() for r in arm}) != 1:
        raise ValueError("training pool size or base parameter count changed")
    scores = {}
    print("Held-out MMLU (%)          seed 1  seed 2  seed 3     mean     sd    params/token")
    for arm, rows in runs.items():
        values = [100 * r["scores"]["mmlu_held"] for r in rows]
        scores[arm] = values
        size = rows[0]["params_per_token"]
        if any(r["params_per_token"] != size for r in rows):
            raise ValueError(f"inconsistent model size for {arm}")
        cells = " ".join(f"{v:7.2f}" for v in values)
        print(f"{arm:<25} {cells}  {mean(values):7.2f}  {stdev(values):5.2f}    {size/1e9:.2f}B")
    for arm in ("graft_lora", "fullft"):
        rates = [r["decode_tps"] for r in runs[arm]]
        print(f"{arm} decode: {min(rates):.2f} to {max(rates):.2f} tokens/s")
    for arm in ("fullft", "scrambled_l"):
        gains = [g - b for g, b in zip(scores["graft_lora"], scores[arm])]
        print(f"Graft minus {arm}: {mean(gains):+.2f} points (paired range {min(gains):+.2f} to {max(gains):+.2f})")
    off = [100 * r["scores_graft_off"]["mmlu_held"] for r in runs["graft_lora"]]
    print(f"Same checkpoints with the branch off at evaluation: {mean(off):.2f}%")


if __name__ == "__main__":
    main()
