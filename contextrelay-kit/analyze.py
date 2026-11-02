"""Turn results into the evidence table and charts.

  python analyze.py --price-in 0.90 --price-cached 0.45 --price-out 0.90     # $ per 1M tokens, look up on the day
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results")
ap.add_argument("--price-in", type=float, required=True)
ap.add_argument("--price-cached", type=float, required=True)
ap.add_argument("--price-out", type=float, required=True)
ap.add_argument("--ours", default="relay_append")
args = ap.parse_args()

results = [json.loads(l) for l in open(f"{args.dir}/results.jsonl")]
turns = [json.loads(l) for l in open(f"{args.dir}/turns.jsonl")]
policies = list(dict.fromkeys(r["policy"] for r in results))

def n(x):
    return x or 0

table = []
for p in policies:
    R = [r for r in results if r["policy"] == p]
    T = [t for t in turns if t["policy"] == p]
    prompt = sum(n(t["prompt_tokens"]) for t in T)
    cached = sum(n(t["cached_tokens"]) for t in T)
    out = sum(n(t["completion_tokens"]) for t in T)
    cost = ((prompt - cached) * args.price_in + cached * args.price_cached + out * args.price_out) / 1e6
    ttft = [t["ttft"] for t in T if t["ttft"] is not None]
    table.append({
        "policy": p, "tasks": len(R),
        "pass_rate": np.mean([r["passed"] for r in R]),
        "input_tokens_per_task": prompt / len(R),
        "cached_share": cached / prompt if prompt else 0.0,
        "ttft_p50_s": float(np.percentile(ttft, 50)) if ttft else None,
        "ttft_p95_s": float(np.percentile(ttft, 95)) if ttft else None,
        "turns_per_task": np.mean([r["turns"] for r in R]),
        "expands_per_task": np.mean([r["expands"] for r in R]),
        "errors": sum("error" in r for r in R),
        "cost_per_1000_tasks_usd": cost / len(R) * 1000,
    })

cols = list(table[0])
print(" | ".join(cols))
for row in table:
    print(" | ".join(f"{row[c]:.3f}" if isinstance(row[c], float) else str(row[c]) for c in cols))
if not any(n(t["cached_tokens"]) for t in turns):
    print("\nNOTE: the server reported no cached tokens. Compare TTFT instead, or self-host with vLLM (see the guide).")

# paired comparison on the same tasks (and repeats)
key = lambda r: (r["task"], r.get("repeat", 0))
ours = {key(r): r["passed"] for r in results if r["policy"] == args.ours}
print()
for p in policies:
    if p == args.ours:
        continue
    other = {key(r): r["passed"] for r in results if r["policy"] == p}
    ks = sorted(set(ours) & set(other))
    only_ours = sum(ours[k] and not other[k] for k in ks)
    only_other = sum(other[k] and not ours[k] for k in ks)
    pval = binomtest(only_ours, only_ours + only_other, 0.5).pvalue if only_ours + only_other else 1.0
    print(f"{args.ours} vs {p}: only ours passed {only_ours}, only {p} passed {only_other}, McNemar p = {pval:.3f}")

# charts
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

by = defaultdict(lambda: defaultdict(list))
for t in turns:
    by[t["policy"]][t["turn"]].append(t)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for p in policies:
    xs = sorted(by[p])
    ax[0].plot(xs, [np.mean([n(t["prompt_tokens"]) for t in by[p][x]]) for x in xs], "o-", label=p)
    ax[1].plot(xs, [np.mean([n(t["prompt_tokens"]) - n(t["cached_tokens"]) for t in by[p][x]]) for x in xs], "o-", label=p)
    ax[2].plot(xs, [np.mean([t["ttft"] for t in by[p][x] if t["ttft"] is not None] or [np.nan]) for x in xs], "o-", label=p)
ax[0].set(title="Input tokens sent, by turn", xlabel="turn", ylabel="tokens")
ax[1].set(title="Input tokens NOT served from cache, by turn", xlabel="turn", ylabel="tokens")
ax[2].set(title="Time to first token, by turn", xlabel="turn", ylabel="seconds")
ax[0].legend()
fig.savefig(f"{args.dir}/charts.png", dpi=150, bbox_inches="tight")
print(f"\nsaved {args.dir}/charts.png")
