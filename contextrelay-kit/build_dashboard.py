"""Bake results/*.jsonl into one self-contained dashboard page (results/dashboard.html).

  python build_dashboard.py --price-in <$> --price-cached <$> --price-out <$>      # $ per 1M tokens

Every number on the page is computed here from the logged runs. Nothing is typed in by hand.
If the runs came from the mock server, the page says so on every panel.
"""
import argparse
import datetime
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results")
ap.add_argument("--price-in", type=float, required=True)
ap.add_argument("--price-cached", type=float, required=True)
ap.add_argument("--price-out", type=float, required=True)
ap.add_argument("--ours", default="relay_append")
ap.add_argument("--baseline", default="full")
ap.add_argument("--template", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_template.html"))
ap.add_argument("--out", default=None)
ap.add_argument("--mock", action="store_true", help="force the mock banner (auto when model == 'mock')")
ap.add_argument("--prices", nargs="*", default=[], metavar="ROW=IN,CACHED,OUT",
                help="per-row prices, e.g. frontier=5,0.5,30 (rows not listed use --price-in/--price-cached/--price-out)")
ap.add_argument("--frontier", default="frontier", help="row name of the frontier-model baseline")
args = ap.parse_args()

# Pre-registered pass bars. Agree on these as a team BEFORE the real run; never change them after.
PASS_BARS = {
    "token_cut_x": 3.0,          # relay_append uses at least 3x fewer input tokens per task than full history
    "accuracy_alpha": 0.05,      # no significant drop: McNemar p >= 0.05, or relay_append higher
    "cache_gap_pts": 10.0,       # "clearly higher" cached share = at least 10 points above relay_rewrite
    "ttft_from_turn": 3,         # relay_append has the lowest median TTFT on every turn from turn 3 on
    "ttft_min_samples": 3,       # ...counting only turns where every policy has at least this many calls
    "frontier_gap_pts": 5.0,     # ContextRelay pass rate within 5 points of the frontier baseline
    "frontier_cost_share": 0.30, # ContextRelay cost per correct answer at most 30% of the frontier's
}

ORDER = ["frontier", "full", "truncate", "relay_rewrite", "relay_append"]
LABEL = {"frontier": "Frontier", "full": "Full history", "truncate": "Truncate", "relay_rewrite": "Relay-rewrite",
         "relay_append": "ContextRelay"}
ROLE = {"frontier": "Frontier baseline", "full": "Open baseline", "truncate": "Obvious fix", "relay_rewrite": "Control",
        "relay_append": "Ours"}
EDITS = {"frontier": False, "full": False, "truncate": True, "relay_rewrite": True, "relay_append": False}


def load(name):
    p = f"{args.dir}/{name}"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


results, turns, transcripts = load("results.jsonl"), load("turns.jsonl"), load("transcripts.jsonl")
if not results:
    raise SystemExit(f"no results in {args.dir}/results.jsonl; run run.py first")
n = lambda x: x or 0
present = list(dict.fromkeys(r["policy"] for r in results))
policies = [p for p in ORDER if p in present] + [p for p in present if p not in ORDER]
models = sorted({r.get("model", "unknown") for r in results})
mock = args.mock or models == ["mock"]
rng = np.random.default_rng(0)


DEFAULT_PRICE = (args.price_in, args.price_cached, args.price_out)
ROW_PRICE = {}
for spec in args.prices:
    row, vals = spec.split("=")
    ROW_PRICE[row] = tuple(float(v) for v in vals.split(","))


def price(p):
    return ROW_PRICE.get(p, DEFAULT_PRICE)


def cost(prompt, cached, out, p):
    pin, pc, po = price(p)
    return ((prompt - cached) * pin + cached * pc + out * po) / 1e6


def boot_ci(xs, b=4000):
    xs = np.asarray(xs, float)
    if len(xs) == 0:
        return [None, None]
    m = rng.choice(xs, size=(b, len(xs)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def pct(v, q):
    return float(np.percentile(v, q)) if v else None


summary, per_turn = {}, {}
for p in policies:
    R = [r for r in results if r["policy"] == p]
    T = [t for t in turns if t["policy"] == p]
    prompt = sum(n(t["prompt_tokens"]) for t in T)
    cached = sum(n(t["cached_tokens"]) for t in T)
    out = sum(n(t["completion_tokens"]) for t in T)
    c = cost(prompt, cached, out, p)
    passed = [bool(r["passed"]) for r in R]
    pr = float(np.mean(passed))
    ttft = [t["ttft"] for t in T if t["ttft"] is not None]
    summary[p] = {
        "label": LABEL.get(p, p), "role": ROLE.get(p, ""), "edits_history": EDITS.get(p),
        "models": sorted({r.get("model", "unknown") for r in R}),
        "prices": dict(zip(("in", "cached", "out"), price(p))),
        "runs": len(R), "passed": int(sum(passed)), "pass_rate": pr, "pass_ci": boot_ci(passed),
        "input_tokens_per_task": prompt / len(R), "cached_tokens_per_task": cached / len(R),
        "uncached_tokens_per_task": (prompt - cached) / len(R), "output_tokens_per_task": out / len(R),
        "cached_share": cached / prompt if prompt else 0.0,
        "ttft_p50": pct(ttft, 50), "ttft_p95": pct(ttft, 95),
        "turns_per_task": float(np.mean([r["turns"] for r in R])),
        "expands_per_task": float(np.mean([r["expands"] for r in R])),
        "errors": sum("error" in r for r in R),
        "cost_per_1000_tasks": c / len(R) * 1000,
        "cost_per_1000_correct": (c / len(R) * 1000 / pr) if pr > 0 else None,
    }
    by = defaultdict(list)
    for t in T:
        by[t["turn"]].append(t)
    per_turn[p] = [{
        "turn": k + 1, "calls": len(v),
        "prompt": float(np.mean([n(t["prompt_tokens"]) for t in v])),
        "cached": float(np.mean([n(t["cached_tokens"]) for t in v])),
        "uncached": float(np.mean([n(t["prompt_tokens"]) - n(t["cached_tokens"]) for t in v])),
        "ttft_p50": pct([t["ttft"] for t in v if t["ttft"] is not None], 50),
    } for k, v in sorted(by.items())]

# paired exact McNemar (two-sided binomial on disagreements), ours vs every other policy
key = lambda r: (r["task"], r.get("repeat", 0))
ours = {key(r): r["passed"] for r in results if r["policy"] == args.ours}
paired = []
for p in policies:
    if p == args.ours:
        continue
    other = {key(r): r["passed"] for r in results if r["policy"] == p}
    ks = sorted(set(ours) & set(other))
    a = sum(ours[k] and not other[k] for k in ks)
    b = sum(other[k] and not ours[k] for k in ks)
    paired.append({"vs": p, "pairs": len(ks), "only_ours": a, "only_other": b,
                   "p": float(binomtest(a, a + b, 0.5).pvalue) if a + b else 1.0})

# claims from the build guide, each checked against its pre-registered bar
S, O, B = summary, args.ours, args.baseline
pv = {x["vs"]: x for x in paired}
claims = []


def claim(cid, title, comparison, bar, measured, ok, values=None):
    claims.append({"id": cid, "title": title, "comparison": comparison, "bar": bar, "measured": measured,
                   "status": "mock" if mock else ("pass" if ok else "fail") if ok is not None else "missing",
                   "values": values or []})


def have(*ps):
    return all(p in S for p in ps)


F = args.frontier
if have(O, F):
    gap = (S[O]["pass_rate"] - S[F]["pass_rate"]) * 100
    t = pv.get(F, {"p": 1.0})
    claim("frontier_quality", "Matches the frontier model", f"{LABEL[O]} vs {LABEL.get(F, F)}: pass rate, paired test",
          f"Within {PASS_BARS['frontier_gap_pts']:.0f} points of the frontier",
          f"{S[O]['pass_rate']*100:.0f}% vs {S[F]['pass_rate']*100:.0f}% ({gap:+.0f} pts), p = {t['p']:.3f}",
          gap >= -PASS_BARS["frontier_gap_pts"], [[F, S[F]["pass_rate"]], [O, S[O]["pass_rate"]]])
    a, b = S[O]["cost_per_1000_correct"], S[F]["cost_per_1000_correct"]
    share = (a / b) if a is not None and b else None
    claim("frontier_cost", "Costs a fraction of the frontier", "Cost per 1,000 correct answers",
          f"At most {PASS_BARS['frontier_cost_share']*100:.0f}% of the frontier's",
          f"{share*100:.0f}% of the frontier" if share is not None else "no correct answers yet",
          (share <= PASS_BARS["frontier_cost_share"]) if share is not None else None,
          [[F, b or 0], [O, a or 0]])
if have(O, B):
    x = S[B]["input_tokens_per_task"] / max(S[O]["input_tokens_per_task"], 1)
    claim("tokens", "Summaries cut tokens", f"{LABEL[O]} vs {LABEL[B]}: input tokens per task",
          f"At least {PASS_BARS['token_cut_x']:.0f}x fewer", f"{x:.1f}x fewer", x >= PASS_BARS["token_cut_x"],
          [[B, S[B]["input_tokens_per_task"]], [O, S[O]["input_tokens_per_task"]]])
    t = pv.get(B, {"p": 1.0, "only_ours": 0, "only_other": 0})
    ok = t["p"] >= PASS_BARS["accuracy_alpha"] or S[O]["pass_rate"] >= S[B]["pass_rate"]
    claim("accuracy", "Summaries keep accuracy", f"{LABEL[O]} vs {LABEL[B]}: pass rate, paired test",
          f"No significant drop (McNemar p >= {PASS_BARS['accuracy_alpha']}, or ours higher)",
          f"{S[O]['pass_rate']*100:.0f}% vs {S[B]['pass_rate']*100:.0f}%, p = {t['p']:.3f}", ok,
          [[B, S[B]["pass_rate"]], [O, S[O]["pass_rate"]]])
if have(O, "relay_rewrite"):
    gap = (S[O]["cached_share"] - S["relay_rewrite"]["cached_share"]) * 100
    claim("cache", "Editing history breaks the cache", f"{LABEL[O]} vs Relay-rewrite: cached share",
          f"Ours at least {PASS_BARS['cache_gap_pts']:.0f} points higher", f"{gap:+.0f} points",
          gap >= PASS_BARS["cache_gap_pts"],
          [["relay_rewrite", S["relay_rewrite"]["cached_share"]], [O, S[O]["cached_share"]]])
if have(O, "truncate"):
    ok = (S[O]["uncached_tokens_per_task"] < S["truncate"]["uncached_tokens_per_task"]
          and S[O]["cost_per_1000_tasks"] < S["truncate"]["cost_per_1000_tasks"])
    claim("truncate", "Truncation's savings are partly illusory",
          "Truncate vs Relay-append: uncached tokens and cost per 1,000 tasks", "Ours lower on both",
          f"uncached {S[O]['uncached_tokens_per_task']:,.0f} vs {S['truncate']['uncached_tokens_per_task']:,.0f}; "
          f"cost ${S[O]['cost_per_1000_tasks']:.2f} vs ${S['truncate']['cost_per_1000_tasks']:.2f}", ok,
          [["truncate", S["truncate"]["cost_per_1000_tasks"]], [O, S[O]["cost_per_1000_tasks"]]])
if have(O):
    k0, ms = PASS_BARS["ttft_from_turn"], PASS_BARS["ttft_min_samples"]
    turns_ok, checked = [], 0
    for k in sorted({row["turn"] for row in per_turn[O]}):
        if k < k0:
            continue
        rows = {p: next((r for r in per_turn[p] if r["turn"] == k), None) for p in policies}
        if any(r is None or r["calls"] < ms or r["ttft_p50"] is None for r in rows.values()):
            continue
        checked += 1
        turns_ok.append(min(rows, key=lambda p: rows[p]["ttft_p50"]) == O)
    claim("ttft", "The cache gain is real speed", f"Median time to first token by turn, turn {k0} on",
          f"{LABEL[O]} lowest on every turn from turn {k0}",
          f"lowest on {sum(turns_ok)} of {checked} turns" if checked else "not enough turns",
          (all(turns_ok) if checked else None))


def clip(s, k=900):
    s = "" if s is None else str(s)
    return s if len(s) <= k else s[:k]


# proof examples: what the model actually saw, per task and policy (first repeat only)
res_by = {(r["task"], r["policy"], r.get("repeat", 0)): r for r in results}
turns_by = defaultdict(list)
for t in turns:
    turns_by[(t["task"], t["policy"], t.get("repeat", 0))].append(t)
examples = defaultdict(dict)
questions = {}
for tr in transcripts:
    if tr.get("repeat", 0) != 0:
        continue
    k = (tr["task"], tr["policy"], 0)
    r = res_by.get(k, {})
    questions[tr["task"]] = tr["question"]
    msgs, names = [], {}
    for m in tr["messages"]:
        if m["role"] == "assistant" and m.get("tool_calls"):
            for c in m["tool_calls"]:
                names[c["id"]] = c["function"]["name"]
                msgs.append({"kind": "call", "name": c["function"]["name"], "args": clip(c["function"]["arguments"], 300)})
        elif m["role"] == "assistant":
            msgs.append({"kind": "text", "text": clip(m.get("content"), 600)})
        elif m["role"] == "tool":
            content = m.get("content") or ""
            msgs.append({"kind": "tool", "name": names.get(m["tool_call_id"], "tool"), "chars": len(content),
                         "raw_chars": tr["raw_chars"].get(m["tool_call_id"]), "text": clip(content)})
    examples[tr["task"]][tr["policy"]] = {
        "passed": bool(r.get("passed")), "answer": r.get("answer"), "gold": r.get("gold"),
        "expands": r.get("expands", 0), "error": r.get("error"), "messages": msgs,
        "turns": [{"turn": t["turn"] + 1, "prompt": n(t["prompt_tokens"]), "cached": n(t["cached_tokens"]),
                   "ttft": t["ttft"]} for t in sorted(turns_by[k], key=lambda t: t["turn"])],
    }

data = {
    "meta": {"models": models, "mock": mock, "ours": O, "baseline": B,
             "tasks": len({r["task"] for r in results}), "repeats": len({r.get("repeat", 0) for r in results}),
             "runs": len(results), "model_calls": len(turns),
             "prices": {"in": args.price_in, "cached": args.price_cached, "out": args.price_out},
             "cached_reported": any(n(t["cached_tokens"]) for t in turns),
             "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "pass_bars": PASS_BARS},
    "policies": policies, "summary": summary, "per_turn": per_turn, "paired": paired, "claims": claims,
    "examples": examples, "questions": questions,
}
# proof-by-example ESTIMATES (from the Proof by Example doc), shown apart from measured runs
est_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proof_examples.json")
data["estimates"] = json.load(open(est_path, encoding="utf-8"))["examples"] if os.path.exists(est_path) else []
data["policy_info"] = {p: {"label": LABEL[p], "role": ROLE[p], "edits_history": EDITS[p]} for p in ORDER}
data["meta"]["frontier"] = F if F in S else None
html = open(args.template, encoding="utf-8").read()
blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
html = html.replace("/*__CONTEXTRELAY_DATA__*/null", blob)
out = args.out or f"{args.dir}/dashboard.html"
open(out, "w", encoding="utf-8").write(html)
print(f"wrote {out} ({len(html)/1e6:.2f} MB){' [MOCK DATA]' if mock else ''}")
