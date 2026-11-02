"""Benchmark over the held-out test set, for the Architecture page.

compute(dir)  : read results/*.jsonl (from run.py or from a UI run) and return every metric per policy,
                paired tests against the baseline, per task-type accuracy and per-task outcomes.
Runner        : run N held-out test tasks under several policies in the background (used by the UI button).

Metrics are computed only from logged runs; nothing is typed in by hand.
"""
import json
import os
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import binomtest

from agent import run_task
from policies import POLICIES

LABEL = {"frontier": "Frontier", "full": "Full history (baseline)", "truncate": "Truncate", "relay_rewrite": "Relay-rewrite",
         "relay_append": "ContextRelay (ours)", "fork_join": "ContextRelay + fork-join", "fork_join_sim": "Fork-join (simultaneous)"}
ORDER = ["frontier", "full", "truncate", "relay_rewrite", "relay_append", "fork_join", "fork_join_sim"]


def _load(d, name):
    p = os.path.join(d, name)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


def _ci(xs, b=3000, seed=0):
    xs = np.asarray(xs, float)
    if not len(xs):
        return [None, None]
    m = np.random.default_rng(seed).choice(xs, size=(b, len(xs)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def _pct(v, q):
    return float(np.percentile(v, q)) if v else None


def load_model_prices(path):
    """Optional per-model prices ($ per 1M tokens), e.g. {"accounts/fireworks/models/kimi-k3": {"in": 1, "cached": 0.5, "out": 3}}."""
    try:
        return {k: v for k, v in json.load(open(path, encoding="utf-8")).items() if isinstance(v, dict) and v.get("in") is not None}
    except (OSError, ValueError):
        return {}


NAMES = {"kimi-k3": "Kimi K3", "glm-5p3": "GLM-5.3", "nemotron-3-ultra-nvfp4": "NVIDIA Nemotron 3 Ultra"}


def _label(p, mdl, pols):
    short = NAMES.get((mdl or "").split("/")[-1], (mdl or "").split("/")[-1])
    if p == "frontier":
        return f"{short} · full history (frontier baseline)"
    if p == "relay_append" and "frontier" in pols and "full" not in pols:
        return f"{short} + ContextRelay (ours)"
    return LABEL.get(p, p)


def compute(d, prices, baseline="full", ours="relay_append", model_prices=None):
    results, turns = _load(d, "results.jsonl"), _load(d, "turns.jsonl")
    if not results:
        return {"ok": False, "message": "No benchmark results yet. Run the benchmark below, or run.py from the command line."}
    n = lambda x: x or 0
    present = list(dict.fromkeys(r["policy"] for r in results))
    pols = [p for p in ORDER if p in present] + [p for p in present if p not in ORDER]
    if baseline not in pols:
        baseline = pols[0]
    if ours not in pols:
        ours = next((p for p in ("relay_append", "fork_join") if p in pols), pols[-1])
    model_prices = model_prices or {}
    out = {}
    for p in pols:
        R = [r for r in results if r["policy"] == p]
        mdl = R[0].get("model") if R else None
        pr = model_prices.get(mdl, prices)
        pin, pc, po = pr["in"], pr["cached"], pr["out"]
        T = [t for t in turns if t["policy"] == p]
        trunk = [t for t in T if "branch" not in t]
        prompt, cached, comp = sum(n(t["prompt_tokens"]) for t in T), sum(n(t["cached_tokens"]) for t in T), sum(n(t["completion_tokens"]) for t in T)
        cost = ((prompt - cached) * pin + cached * pc + comp * po) / 1e6
        passed = [bool(r["passed"]) for r in R]
        answered = [r for r in R if r.get("answer") not in (None, "")]
        acc = float(np.mean(passed)) if R else 0.0
        peaks = defaultdict(int)
        for t in trunk:
            k = (t["task"], t.get("repeat", 0)); peaks[k] = max(peaks[k], n(t["prompt_tokens"]))
        by_tmpl = defaultdict(list)
        for r in R:
            by_tmpl[r["task"].rsplit("-", 1)[0]].append(bool(r["passed"]))
        ttft = [t["ttft"] for t in trunk if t["ttft"] is not None]
        walls = [r["wall"] for r in R if r.get("wall") is not None]
        out[p] = {
            "label": _label(p, mdl, pols), "model": mdl, "prices": {"in": pin, "cached": pc, "out": po}, "price_source": "model_prices.json" if mdl in model_prices else "Settings",
            "runs": len(R), "correct": int(sum(passed)),
            "accuracy": acc, "accuracy_ci": _ci(passed), "n": len(passed),
            "precision": (sum(bool(r["passed"]) for r in answered) / len(answered)) if answered else None,
            "answer_rate": len(answered) / len(R) if R else 0.0,
            "by_type": {k: {"n": len(v), "accuracy": float(np.mean(v))} for k, v in sorted(by_tmpl.items())},
            "tokens_per_task": prompt / max(1, len(R)), "fresh_per_task": (prompt - cached) / max(1, len(R)),
            "cached_share": cached / prompt if prompt else 0.0, "peak_prompt": float(np.mean(list(peaks.values()))) if peaks else 0.0,
            "ttft_p50": _pct(ttft, 50), "ttft_p95": _pct(ttft, 95), "wall_p50": _pct(walls, 50),
            "calls_per_task": len(trunk) / max(1, len(R)),
            "input_per_call": prompt / max(1, len(T)), "total_tokens_per_task": (prompt + comp) / max(1, len(R)),
            "extractor_tokens": 0, "branch_calls_per_task": (len(T) - len(trunk)) / max(1, len(R)),
            "expands_per_task": float(np.mean([r.get("expands", 0) for r in R])) if R else 0.0,
            "errors": sum("error" in r for r in R),
            "cost_per_1000": cost / max(1, len(R)) * 1000, "cost_per_1000_correct": (cost / max(1, len(R)) * 1000 / acc) if acc > 0 else None,
        }
    key = lambda r: (r["task"], r.get("repeat", 0))
    base = {key(r): bool(r["passed"]) for r in results if r["policy"] == baseline}
    paired = []
    for p in pols:
        if p == baseline:
            continue
        other = {key(r): bool(r["passed"]) for r in results if r["policy"] == p}
        ks = sorted(set(base) & set(other))
        a = sum(other[k] and not base[k] for k in ks); b = sum(base[k] and not other[k] for k in ks)
        both = sum(other[k] and base[k] for k in ks); neither = len(ks) - a - b - both
        paired.append({"policy": p, "pairs": len(ks), "only_this": a, "only_baseline": b, "both": both, "neither": neither,
                       "p": float(binomtest(a, a + b, 0.5).pvalue) if a + b else 1.0})
    # every head-to-head that involves ours (ours vs baseline, ours vs truncation, ...)
    passed_by = {p: {key(r): bool(r["passed"]) for r in results if r["policy"] == p} for p in pols}
    pairs = []
    for p in pols:
        if p == ours:
            continue
        A, Bp = passed_by[ours], passed_by[p]; ks = sorted(set(A) & set(Bp))
        a = sum(A[k] and not Bp[k] for k in ks); b = sum(Bp[k] and not A[k] for k in ks)
        pairs.append({"ours": ours, "vs": p, "pairs": len(ks), "only_ours": a, "only_other": b,
                      "p": float(binomtest(a, a + b, 0.5).pvalue) if a + b else 1.0})
    # heavy vs light: split tasks by how many tokens the baseline had to carry (total input over the task)
    bt = defaultdict(int)
    for t in turns:
        if t["policy"] == baseline:
            bt[(t["task"], t.get("repeat", 0))] += n(t["prompt_tokens"])
    thr = float(np.median(list(bt.values()))) if bt else 0.0
    split = {"threshold": thr, "heavy": {}, "light": {}}
    for p in pols:
        for grp, cond in (("heavy", lambda v: v > thr), ("light", lambda v: v <= thr)):
            xs = [v for k, v in passed_by[p].items() if k in bt and cond(bt[k])]
            split[grp][p] = {"n": len(xs), "accuracy": float(np.mean(xs)) if xs else None, "ci": _ci(xs)}
    ob = {key(r): bool(r["passed"]) for r in results if r["policy"] == ours}
    grid = [{"task": k[0], "repeat": k[1], "baseline": base[k], "ours": ob[k]} for k in sorted(set(base) & set(ob))]
    return {"ok": True, "policies": pols, "baseline": baseline, "ours": ours, "summary": out, "paired": paired, "grid": grid,
            "pairs": pairs, "split": split,
            "models": sorted({r.get("model", "?") for r in results}), "tasks": len({r["task"] for r in results}),
            "repeats": len({r.get("repeat", 0) for r in results}), "prices": prices,
            "mock": sorted({r.get("model") for r in results}) == ["mock"],
            "cached_reported": any(n(t["cached_tokens"]) for t in turns),
            "updated": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(os.path.join(d, "results.jsonl"))))}


def pick_tasks(tasks, n):
    """Spread N tasks evenly over the task types (round-robin), so every type is represented."""
    groups = defaultdict(list)
    for t in tasks:
        groups[t["id"].rsplit("-", 1)[0]].append(t)
    out, i = [], 0
    while len(out) < min(n, len(tasks)):
        for g in groups.values():
            if i < len(g) and len(out) < n:
                out.append(g[i])
        i += 1
    return out


class Runner:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"running": False}

    def status(self):
        with self.lock:
            return dict(self.state)

    def stop(self):
        with self.lock:
            self.state["cancel"] = True

    def start(self, out_dir, tasks, policies, client, model, shop, compat=False, concurrency=4):
        with self.lock:
            if self.state.get("running"):
                return False
            self.state = {"running": True, "cancel": False, "done": 0, "total": len(tasks) * len(policies), "errors": 0,
                          "policy": None, "policies": policies, "tasks": len(tasks), "model": model, "started": time.time()}
        os.makedirs(out_dir, exist_ok=True)
        for f in ("results.jsonl", "turns.jsonl"):
            p = os.path.join(out_dir, f)
            if os.path.exists(p):
                os.remove(p)
        threading.Thread(target=self._run, args=(out_dir, tasks, policies, client, model, shop, compat, concurrency), daemon=True).start()
        return True

    def _run(self, out_dir, tasks, policies, client, model, shop, compat, concurrency):
        wlock = threading.Lock()
        try:
            for p in policies:
                with self.lock:
                    if self.state["cancel"]:
                        break
                    self.state["policy"] = p
                tag = f"bench-{p}-{uuid.uuid4().hex[:8]}"

                def one(task):
                    if self.state.get("cancel"):
                        return
                    try:
                        res, trs = run_task(client, model, task, POLICIES[p](), shop, tag, compat=compat)
                        res.pop("transcript", None)
                    except Exception as e:
                        res, trs = ({"task": task["id"], "policy": p, "passed": False, "answer": None, "gold": task["answer"],
                                     "turns": 0, "expands": 0, "error": f"{type(e).__name__}: {str(e)[:200]}"}, [])
                    with wlock:
                        with open(os.path.join(out_dir, "results.jsonl"), "a", encoding="utf-8") as fr:
                            fr.write(json.dumps({**res, "policy": p, "repeat": 0, "model": model}) + "\n")
                        with open(os.path.join(out_dir, "turns.jsonl"), "a", encoding="utf-8") as ft:
                            for t in trs:
                                ft.write(json.dumps({**t, "policy": p, "repeat": 0, "model": model}) + "\n")
                    with self.lock:
                        self.state["done"] += 1
                        self.state["errors"] += "error" in res

                with ThreadPoolExecutor(concurrency) as pool:
                    list(pool.map(one, tasks))
        finally:
            with self.lock:
                self.state["running"] = False
                self.state["finished"] = time.time()
