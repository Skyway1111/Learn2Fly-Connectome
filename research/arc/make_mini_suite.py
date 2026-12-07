"""Build a clean, deterministic 20-task Mini-ARC-1 PoC suite (10 train + 5 dev + 5 eval)
directly from the pinned `arc-data-squeeze` ARC-1 files for sub-minute iteration on RTX 5080.
"""
import json
from pathlib import Path

SRC_DIR = Path("data/arc/mdlARC/assets")
OUT_DIR = Path("data/arc/mini20")


def grid_max_dim(task):
    m = 0
    for p in task["train"] + task.get("test", []):
        m = max(m, len(p["input"]), len(p["input"][0]))
        if "output" in p:
            m = max(m, len(p["output"]), len(p["output"][0]))
    return m


def main():
    challenges = json.load(open(SRC_DIR / "challenges.json"))
    solutions = json.load(open(SRC_DIR / "solutions.json"))

    # Pick 10 clean, fast-to-run train-only tasks (<=12x12, 3-5 demos, mix of same-size & resized)
    train_only = sorted(k for k in challenges if k not in solutions)
    same_size_train, resized_train = [], []
    for k in train_only:
        t = challenges[k]
        if 3 <= len(t["train"]) <= 5 and grid_max_dim(t) <= 12:
            same = all(
                len(p["input"]) == len(p["output"]) and len(p["input"][0]) == len(p["output"][0])
                for p in t["train"]
            )
            (same_size_train if same else resized_train).append(k)
    selected_train = same_size_train[:7] + resized_train[:3]

    # Pick 5 dev tasks + 5 held-out eval tasks from eval split (<=12x12, 1 test pair, incl. 0692e18c & 626c0bcc)
    eval_cands = [
        k for k in sorted(solutions)
        if len(challenges[k].get("test", [])) == 1
        and 3 <= len(challenges[k]["train"]) <= 5
        and grid_max_dim(challenges[k]) <= 12
        and max(len(solutions[k][0]), len(solutions[k][0][0])) <= 12
        and k not in ("0692e18c", "626c0bcc")
    ]
    selected_dev = eval_cands[:5]
    selected_eval = ["0692e18c", "626c0bcc"] + eval_cands[5:8]

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Full 20-task combined challenges (10 train-only + 5 dev + 5 eval, with demos visible and 10 test outputs withheld)
    mini_challenges = {}
    for k in selected_train:
        mini_challenges[k] = challenges[k]
    for k in selected_dev + selected_eval:
        mini_challenges[k] = challenges[k]

    dev_solutions = {k: solutions[k] for k in selected_dev}
    eval_solutions = {k: solutions[k] for k in selected_eval}
    all_solutions = {**dev_solutions, **eval_solutions}

    json.dump(mini_challenges, open(OUT_DIR / "challenges.json", "w"))
    json.dump(all_solutions, open(OUT_DIR / "solutions.json", "w"))
    json.dump(dev_solutions, open(OUT_DIR / "dev_solutions.json", "w"))
    json.dump(eval_solutions, open(OUT_DIR / "eval_solutions.json", "w"))
    json.dump(
        {"train": selected_train, "dev": selected_dev, "eval": selected_eval},
        open(OUT_DIR / "split.json", "w"),
        indent=2,
    )
    print(f"Created {OUT_DIR}:")
    print(f"  10 train tasks: {selected_train}")
    print(f"   5 dev tasks:   {selected_dev}")
    print(f"   5 eval tasks:  {selected_eval}")
    total_pairs = sum(len(mini_challenges[k]["train"]) for k in mini_challenges)
    print(f"  Total train pairs (demos): {total_pairs}, withheld test outputs: {len(all_solutions)}")


if __name__ == "__main__":
    main()
