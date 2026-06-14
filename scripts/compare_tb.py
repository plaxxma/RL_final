"""Compare TB scalars: orient run (15-57-29) vs baseline (02-55-02)."""
import os, glob, sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUNS = {
    "base_02-55-02": r"logs\rl_games\shadow_hand_train\2026-06-10_02-55-02\summaries",
    "orient_15-57-29": r"logs\rl_games\shadow_hand_train\2026-06-10_15-57-29\summaries",
}
TAGS = [
    "episode_lengths/step",
    "Episode/reward/hand",
    "Episode/reward/obj_pos",
    "Episode/reward/obj_rot",
    "Episode/reward/contact",
    "Episode/reward/contact_graph",
    "Episode/reward/orient",
    "rewards/step",
]

def load(run_dir):
    acc = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    acc.Reload()
    out = {}
    avail = acc.Tags()["scalars"]
    for t in TAGS:
        if t in avail:
            ev = acc.Scalars(t)
            out[t] = (np.array([e.step for e in ev]), np.array([e.value for e in ev]))
    return out, avail

for name, d in RUNS.items():
    if not os.path.isdir(d):
        print(f"{name}: MISSING {d}")
        continue
    data, avail = load(d)
    print(f"\n==== {name} ====")
    for t in TAGS:
        if t not in data:
            continue
        steps, vals = data[t]
        # sample at deciles of available steps
        idxs = np.linspace(0, len(vals) - 1, 11).astype(int)
        samp = ", ".join(f"{steps[i]//1000}k:{vals[i]:.2f}" for i in idxs)
        print(f"{t}\n   {samp}")
