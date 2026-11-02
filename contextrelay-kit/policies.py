"""Four context policies. Each decides what a tool result looks like in the prompt,
and whether earlier turns get edited (which breaks prompt caching)."""
import json
from collections import Counter

from tools import EXPAND_TOOL, FORK_TOOL

KEY_FIELDS = ["id", "name", "email", "city", "customer_id", "date", "status", "total", "category", "price"]
ITEM_FIELDS = ["name", "category", "qty", "unit_price"]
MAX_ROWS = 10        # rows shown with key fields
ITEM_ROWS = 2        # rows that also show their line items
OMITTED = "[output omitted to save space]"


def compact_json(x):
    return json.dumps(x, separators=(",", ":"))


def summarize(raw, ref):
    """Generic, rule-based summary of any tool result (no model needed)."""
    if isinstance(raw, dict) and "error" in raw:
        return compact_json(raw)
    rows = raw if isinstance(raw, list) else [raw]
    out = [f"[ContextRelay {ref}] {len(rows)} row(s)."]
    if len(rows) > 1:
        for f in ("status", "category", "city"):
            vals = [r[f] for r in rows if f in r]
            if vals:
                out.append(f"{f}: " + ", ".join(f"{k} {v}" for k, v in Counter(vals).most_common()) + ".")
        for f in ("total", "price"):
            vals = [r[f] for r in rows if isinstance(r.get(f), (int, float))]
            if vals:
                out.append(f"{f}: sum {sum(vals):.2f}, min {min(vals):.2f}, max {max(vals):.2f}.")
    shown = []
    for i, r in enumerate(rows[:MAX_ROWS]):
        c = {k: r[k] for k in KEY_FIELDS if k in r}
        if "items" in r and i < ITEM_ROWS:
            c["items"] = [{k: it[k] for k in ITEM_FIELDS if k in it} for it in r["items"]]
        shown.append(c)
    out.append(compact_json(shown))
    if len(rows) > MAX_ROWS and "name" in rows[0]:
        out.append("All rows (id:name): " + "; ".join(f"{r['id']}:{r['name']}" for r in rows) + ".")
    if len(rows) > MAX_ROWS or any("items" in r for r in rows[ITEM_ROWS:MAX_ROWS]):
        out.append(f"More detail: expand(ref_id='{ref}', fields=[...], contains='...').")
    return " ".join(out)


class Policy:
    name = "base"
    edits_history = False
    extra_tools = []
    system_extra = ""

    def __init__(self, prefix="ref"):
        self.refs, self.summaries, self.n, self.prefix = {}, {}, 0, prefix

    def _store(self, raw, call_id):
        self.n += 1
        ref = f"{self.prefix}_{self.n}"
        self.refs[ref] = raw
        self.summaries[call_id] = summarize(raw, ref)
        return ref

    def tool_content(self, raw, call_id):
        return compact_json(raw)

    def before_call(self, history):
        """Called before every model request. Policies that edit history do it here."""

    def expand(self, ref_id, fields=None, contains=None, limit=20):
        raw = self.refs.get(ref_id)
        if raw is None:
            return {"error": f"unknown ref {ref_id}"}
        rows = raw if isinstance(raw, list) else [raw]
        if contains:
            rows = [r for r in rows if str(contains).lower() in json.dumps(r).lower()]
        if fields:
            rows = [{k: r[k] for k in fields if k in r} for r in rows]
        limit = max(1, min(int(limit or 20), 100))
        return {"ref_id": ref_id, "matched": len(rows), "rows": rows[:limit]}


class FullHistory(Policy):
    name = "full"


class Truncate(Policy):
    name = "truncate"
    edits_history = True
    keep = 2

    def before_call(self, history):
        tool_msgs = [m for m in history if m["role"] == "tool"]
        for m in tool_msgs[:-self.keep]:
            m["content"] = OMITTED


class RelayRewrite(Policy):
    """Control: same summaries as relay-append, but swapped in after the fact (edits history)."""
    name = "relay_rewrite"
    edits_history = True
    extra_tools = [EXPAND_TOOL]

    def tool_content(self, raw, call_id):
        self._store(raw, call_id)
        return compact_json(raw)

    def before_call(self, history):
        tool_msgs = [m for m in history if m["role"] == "tool"]
        for m in tool_msgs[:-1]:
            if m["tool_call_id"] in self.summaries:
                m["content"] = self.summaries[m["tool_call_id"]]


class RelayAppend(Policy):
    """Ours: the summary goes in once, at the moment the result arrives. History is never edited."""
    name = "relay_append"
    extra_tools = [EXPAND_TOOL]

    def tool_content(self, raw, call_id):
        self._store(raw, call_id)
        return self.summaries[call_id]


class ForkJoin(RelayAppend):
    """Extension: a cache-warm trunk with fork-join branches.
    The trunk is ContextRelay (append-only summaries). For independent sub-questions the model calls fork(questions);
    each branch starts from the trunk's exact prompt (a cache hit), reads the data with ContextRelay summaries inside
    the branch, answers in one line and is thrown away. The trunk only ever receives the one-line answers.
    fanout = "warm": run branch 1 until its first token, then the rest in parallel (they reuse its cache entry).
    fanout = "simultaneous": start every branch at once (the control for the cache experiment)."""
    name = "fork_join"
    extra_tools = [EXPAND_TOOL, FORK_TOOL]
    fanout = "warm"
    max_branches = 8
    system_extra = (" When you need the same lookup for several entities (for example each customer's delivered spend "
                    "or order count), call fork once with one self-contained sub-question per entity, including the "
                    "customer id and any status or month filter. Do not fork steps that depend on each other.")


class ForkJoinSim(ForkJoin):
    name = "fork_join_sim"
    fanout = "simultaneous"


POLICIES = {p.name: p for p in (FullHistory, Truncate, RelayRewrite, RelayAppend, ForkJoin, ForkJoinSim)}
CORE_POLICIES = ["full", "truncate", "relay_rewrite", "relay_append"]       # the guide's four; run.py default
