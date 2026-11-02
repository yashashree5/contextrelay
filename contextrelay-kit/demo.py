"""Terminal demo: one task under several policies, per-call tokens sent / cached / TTFT side by side.

  python demo.py --model accounts/fireworks/models/<id> --task cheaper_in_category-0
  python demo.py --model mock --base-url http://127.0.0.1:8765/v1 --api-key-env NONE      # offline check
"""
import argparse
import json
import os
import uuid

from openai import OpenAI

from agent import run_task
from policies import POLICIES
from tools import Shop

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--base-url", default="https://api.fireworks.ai/inference/v1")
ap.add_argument("--api-key-env", default="FIREWORKS_API_KEY")
ap.add_argument("--task", default="cheaper_in_category-0")
ap.add_argument("--tasks", default="tasks.json")
ap.add_argument("--policies", nargs="+", default=["full", "truncate", "relay_append"])
ap.add_argument("--compat", action="store_true")
args = ap.parse_args()

tasks = {t["id"]: t for t in json.load(open(args.tasks))}
task = tasks[args.task]
client = OpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env, "EMPTY"), max_retries=6, timeout=180)
shop = Shop()
NAMES = {"full": "Full history", "truncate": "Truncate", "relay_rewrite": "Relay-rewrite", "relay_append": "ContextRelay"}

print(f"\nTask {task['id']}: {task['question']}\nCorrect answer: {task['answer']}\n")
runs = {}
for p in args.policies:
    res, turns = run_task(client, args.model, task, POLICIES[p](), shop, f"demo-{p}-{uuid.uuid4().hex[:6]}", compat=args.compat)
    runs[p] = (res, turns)
    print(f"  ran {NAMES[p]:<13} {len(turns)} calls")

width = max(len(t) for _, t in runs.values())
head = "call  " + "".join(f"{NAMES[p] + ' sent / not cached / ttft':<44}" for p in runs)
print("\n" + head + "\n" + "-" * len(head))
for i in range(width):
    row = f"{i + 1:<6}"
    for p, (_, turns) in runs.items():
        if i < len(turns):
            t = turns[i]
            sent, cached = t["prompt_tokens"] or 0, t["cached_tokens"]
            unc = "n/a" if cached is None else f"{sent - cached:,}"
            ttft = "n/a" if t["ttft"] is None else f"{t['ttft']:.2f}s"
            row += f"{f'{sent:,} / {unc} / {ttft}':<44}"
        else:
            row += " " * 44
    print(row)
print("-" * len(head))
row = "total "
for p, (_, turns) in runs.items():
    sent = sum(t["prompt_tokens"] or 0 for t in turns)
    unc = sum((t["prompt_tokens"] or 0) - (t["cached_tokens"] or 0) for t in turns)
    row += f"{f'{sent:,} / {unc:,}':<44}"
print(row + "\n")
for p, (res, _) in runs.items():
    mark = "correct" if res["passed"] else "wrong"
    print(f"  {NAMES[p]:<13} answer: {res['answer']!r:<30} {mark}   expand calls: {res['expands']}")
print()
