"""One agent run: stream each model call (to time the first token), run tools, apply the policy.

on_event(kind, **data) is optional. The live UI uses it to animate a run as it happens;
batch runs (run.py) leave it out and nothing changes.
"""
import copy
import json
import time

from tasks import check
from tools import SHOP_TOOLS

SYSTEM = ("You are a careful shop assistant agent. Use the tools to look up facts; never guess. "
          "Call one tool at a time. When you know the answer, call submit_answer with only the value asked for.")


def _get(obj, *path):
    for p in path:
        obj = getattr(obj, p, None) if not isinstance(obj, dict) else obj.get(p)
        if obj is None:
            return None
    return obj


def call_model(client, model, messages, tools, max_tokens=512, compat=False, on_first=None):
    """compat=True is for frontier reasoning models (e.g. GPT-5.x) that reject temperature
    and max_tokens. It sends max_completion_tokens instead and leaves temperature at default."""
    t0 = time.perf_counter()
    ttft, text, calls, usage = None, [], {}, None
    kw = dict(model=model, messages=messages, tools=tools, stream=True, stream_options={"include_usage": True})
    if compat:
        kw["max_completion_tokens"] = max(max_tokens, 4096)
    else:
        kw.update(temperature=0, max_tokens=max_tokens)
    stream = client.chat.completions.create(**kw)
    for chunk in stream:
        if getattr(chunk, "usage", None):
            usage = chunk.usage
        if not chunk.choices:
            continue
        d = chunk.choices[0].delta
        if ttft is None and (d.content or d.tool_calls):
            ttft = time.perf_counter() - t0
            if on_first:
                on_first(ttft)
        if d.content:
            text.append(d.content)
        for tc in d.tool_calls or []:
            slot = calls.setdefault(tc.index, {"id": None, "name": "", "arguments": ""})
            if tc.id:
                slot["id"] = tc.id
            if tc.function and tc.function.name:
                slot["name"] += tc.function.name
            if tc.function and tc.function.arguments:
                slot["arguments"] += tc.function.arguments
    return {"text": "".join(text), "calls": [calls[i] for i in sorted(calls)], "usage": usage,
            "ttft": ttft, "latency": time.perf_counter() - t0}


def run_task(client, model, task, policy, shop, run_tag, max_turns=15, compat=False, on_event=None):
    ev = on_event or (lambda kind, **data: None)
    tools = SHOP_TOOLS + policy.extra_tools
    # run_tag at the very start keeps different policy passes from sharing cache entries
    history = [{"role": "system", "content": f"Run {run_tag}. {SYSTEM}"},
               {"role": "user", "content": task["question"]}]
    turns, answer, expands, raw_chars = [], None, 0, {}
    for turn in range(max_turns):
        before = [m.get("content") for m in history]
        policy.before_call(history)
        edited = sum(1 for m, b in zip(history, before) if m.get("content") != b)
        if edited:
            ev("edit", turn=turn + 1, messages=edited)       # history rewritten: the cache stops matching here
        sent = copy.deepcopy(history)
        ev("call_start", turn=turn + 1, prompt_chars=len(json.dumps(sent)))
        r = call_model(client, model, sent, tools, compat=compat,
                       on_first=lambda t, k=turn: ev("first_token", turn=k + 1, ttft=t))
        u = r["usage"]
        row = {"task": task["id"], "policy": policy.name, "turn": turn,
               "prompt_tokens": _get(u, "prompt_tokens"),
               "cached_tokens": _get(u, "prompt_tokens_details", "cached_tokens"),
               "completion_tokens": _get(u, "completion_tokens"),
               "ttft": r["ttft"], "latency": r["latency"],
               "prompt_chars": len(json.dumps(sent))}
        turns.append(row)
        ev("call_end", turn=turn + 1, prompt_tokens=row["prompt_tokens"], cached_tokens=row["cached_tokens"],
           completion_tokens=row["completion_tokens"], ttft=r["ttft"], latency=r["latency"])
        if not r["calls"]:                       # answered in plain text: take it as final
            answer = r["text"]
            history.append({"role": "assistant", "content": answer})
            break
        msg = {"role": "assistant", "content": r["text"] or None, "tool_calls": []}
        for i, c in enumerate(r["calls"]):
            c["id"] = c["id"] or f"call_{turn}_{i}"
            msg["tool_calls"].append({"id": c["id"], "type": "function",
                                      "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}})
        history.append(msg)
        done = False
        for c in r["calls"]:
            ev("tool_call", turn=turn + 1, name=c["name"], args=c["arguments"] or "{}")
            try:
                args = json.loads(c["arguments"] or "{}")
            except json.JSONDecodeError:
                args, raw = None, {"error": "arguments were not valid JSON"}
            if c["name"] == "submit_answer" and args is not None:
                answer, done = str(args.get("answer", "")), True
                content = "Answer received."
            elif args is None:
                content = json.dumps(raw)
            elif c["name"] == "expand":
                expands += 1
                try:
                    content = json.dumps(policy.expand(**args), separators=(",", ":"))
                except TypeError as e:           # bad expand arguments: a failed step, not a crashed task
                    content = json.dumps({"error": f"bad expand arguments: {e}"})
                ev("expand", turn=turn + 1, ref_id=args.get("ref_id"), chars=len(content), content=content[:1500])
            else:
                raw_out = shop.call(c["name"], args)
                raw_chars[c["id"]] = len(json.dumps(raw_out, separators=(",", ":")))
                content = policy.tool_content(raw_out, c["id"])
                ref = f"ref_{policy.n}" if c["id"] in policy.summaries else None
                ev("tool_result", turn=turn + 1, name=c["name"], raw_chars=raw_chars[c["id"]],
                   chars=len(content), ref=ref, appended_summary=content.startswith("[ContextRelay"),
                   summary_chars=len(policy.summaries.get(c["id"], "")) or None, content=content[:1500])
            history.append({"role": "tool", "tool_call_id": c["id"], "content": content})
        if done:
            break
    gold = task.get("answer")
    passed = (answer is not None and check(task, answer)) if gold is not None else None
    ev("answer", answer=answer, gold=gold, passed=passed, expands=expands, calls=len(turns))
    result = {"task": task["id"], "policy": policy.name, "passed": bool(passed),
              "answer": answer, "gold": gold, "turns": len(turns), "expands": expands}
    # what the model actually saw at the end (after any history edits), for proof examples
    result["transcript"] = {"question": task["question"], "raw_chars": raw_chars,
                            "messages": [m for m in history if m["role"] != "system"]}
    return result, turns
