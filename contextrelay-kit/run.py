"""Run every task under each policy and save results.

  # open model on Fireworks, all four policies
  python run.py --model accounts/fireworks/models/<model-id>

  # frontier baseline (required by the event rules): full history, logged as its own row "frontier"
  python run.py --model <frontier-model> --base-url <frontier-endpoint> --api-key-env FRONTIER_API_KEY \
                --policies full --label frontier --compat
"""
import argparse
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from agent import run_task
from policies import CORE_POLICIES, POLICIES
from tools import Shop

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--base-url", default="https://api.fireworks.ai/inference/v1")
ap.add_argument("--api-key-env", default="FIREWORKS_API_KEY")
ap.add_argument("--policies", nargs="+", default=CORE_POLICIES,
                help=f"any of {list(POLICIES)}; fork_join / fork_join_sim are the fork-join extension")
ap.add_argument("--tasks", default="tasks.json", help="tasks.json = held-out test set; tasks_dev.json = tuning only")
ap.add_argument("--limit", type=int, default=None, help="run only the first N tasks (smoke tests)")
ap.add_argument("--concurrency", type=int, default=4)
ap.add_argument("--repeat", type=int, default=1)
ap.add_argument("--out", default="results")
ap.add_argument("--label", default=None,
                help="log rows under this name instead of the policy name (one policy only), e.g. frontier")
ap.add_argument("--compat", action="store_true",
                help="frontier reasoning models: no temperature, max_completion_tokens instead of max_tokens")
args = ap.parse_args()
if args.label and len(args.policies) != 1:
    ap.error("--label needs exactly one --policies value")

client = OpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env, "EMPTY"),
                max_retries=6, timeout=180)
tasks = json.load(open(args.tasks))[:args.limit]
shop = Shop()
os.makedirs(args.out, exist_ok=True)

for rep in range(args.repeat):
    for name in args.policies:
        row_name = args.label or name
        tag = f"{row_name}-{uuid.uuid4().hex[:8]}"      # fresh cache namespace per policy pass

        def one(task):
            try:
                return run_task(client, args.model, task, POLICIES[name](), shop, tag, compat=args.compat)
            except Exception as e:                       # one broken run must not kill the pass
                return ({"task": task["id"], "policy": name, "passed": False, "answer": None,
                         "gold": task["answer"], "turns": 0, "expands": 0, "error": repr(e)[:300]}, [])

        with ThreadPoolExecutor(args.concurrency) as pool:
            outs = list(pool.map(one, tasks))
        with open(f"{args.out}/results.jsonl", "a") as fr, open(f"{args.out}/turns.jsonl", "a") as ft, \
                open(f"{args.out}/transcripts.jsonl", "a") as fx:
            for res, turns in outs:
                tr = res.pop("transcript", None)
                res = {**res, "policy": row_name, "policy_impl": name, "repeat": rep, "model": args.model}
                fr.write(json.dumps(res) + "\n")
                for t in turns:
                    ft.write(json.dumps({**t, "policy": row_name, "repeat": rep, "model": args.model}) + "\n")
                if tr:
                    fx.write(json.dumps({"task": res["task"], "policy": row_name, "repeat": rep, **tr}) + "\n")
        passed = sum(r["passed"] for r, _ in outs)
        errors = sum("error" in r for r, _ in outs)
        print(f"repeat {rep} {row_name} ({args.model}): {passed}/{len(outs)} passed, {errors} errors")
