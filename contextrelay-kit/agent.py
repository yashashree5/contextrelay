"""The agent loop: stream each model call (to time the first token), run tools, apply the context policy.

run_task  : one task = a fresh conversation with one user question (batch evaluation, run.py).
run_turn  : one more user message in an existing conversation (live UI chat mode). History, the policy
            (with its ref store) and the run tag are kept by the caller, so earlier turns stay in context
            and stay cached.
on_event(kind, **data) is optional; the live UI uses it to animate a run as it happens.

Fork-join (policies fork_join / fork_join_sim): when the model calls fork(questions), each sub-question runs in a
short branch that starts from the trunk's exact prompt (same messages, same tools, so the trunk part is a cache hit),
reads the data with ContextRelay summaries, and returns one line. Only those lines enter the trunk.
"""
import copy
import json
import threading
import time

from tasks import check
from tools import SHOP_TOOLS

SYSTEM = ("You are a careful shop assistant agent. Use the tools to look up facts; never guess. "
          "Call one tool at a time. When you know the answer, call submit_answer with only the value asked for.")
BRANCH_PROMPT = ("You are a helper branch. Ignore the original question. Answer only this sub-question with the tools, "
                 "then call submit_answer with one short line that includes the exact number or name. "
                 "Do not call fork. Sub-question: {q}")
BRANCH_MAX_TURNS = 4


def _get(obj, *path):
    for p in path:
        obj = getattr(obj, p, None) if not isinstance(obj, dict) else obj.get(p)
        if obj is None:
            return None
    return obj


def call_model(client, model, messages, tools, max_tokens=4096, compat=False, on_first=None):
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


def new_history(policy, run_tag):
    # run_tag at the very start keeps different policy passes from sharing cache entries
    return [{"role": "system", "content": f"Run {run_tag}. {SYSTEM}{policy.system_extra}"}]


def run_task(client, model, task, policy, shop, run_tag, max_turns=15, compat=False, on_event=None):
    history = new_history(policy, run_tag)
    return run_turn(client, model, history, task, policy, shop, max_turns=max_turns, compat=compat, on_event=on_event)


def _usage_row(task, policy, turn, r, sent, **extra):
    u = r["usage"]
    return {"task": task["id"], "policy": policy.name, "turn": turn,
            "prompt_tokens": _get(u, "prompt_tokens"), "cached_tokens": _get(u, "prompt_tokens_details", "cached_tokens"),
            "completion_tokens": _get(u, "completion_tokens"), "ttft": r["ttft"], "latency": r["latency"],
            "prompt_chars": len(json.dumps(sent)), **extra}


def _assistant_msg(r, tag):
    msg = {"role": "assistant", "content": r["text"] or None, "tool_calls": []}
    for i, c in enumerate(r["calls"]):
        c["id"] = c["id"] or f"call_{tag}_{i}"
        msg["tool_calls"].append({"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}})
    return msg


def run_turn(client, model, history, task, policy, shop, max_turns=15, compat=False, on_event=None):
    ev = on_event or (lambda kind, **data: None)
    tools = SHOP_TOOLS + policy.extra_tools
    history.append({"role": "user", "content": task["question"]})
    t_start = time.perf_counter()
    turns, answer, expands, raw_chars, forks, branches = [], None, 0, {}, 0, 0
    lock = threading.Lock()

    def run_branch(i, q, prefix, trunk_turn, on_first):
        """One helper branch: trunk prefix + sub-question, ContextRelay summaries inside, one-line answer out."""
        bpol = type(policy)(prefix=f"ref_b{trunk_turn}_{i + 1}")
        bpol.refs.update(policy.refs)                      # branches can expand trunk refs too
        hist = copy.deepcopy(prefix) + [{"role": "user", "content": BRANCH_PROMPT.format(q=q)}]
        ans, n_calls = None, 0
        ev("branch_start", turn=trunk_turn, branch=i + 1, question=q)
        for bt in range(BRANCH_MAX_TURNS):
            sent = copy.deepcopy(hist)
            first = (lambda t, k=bt: (on_first() if on_first and k == 0 else None, ev("branch_first_token", turn=trunk_turn, branch=i + 1, ttft=t)))
            r = call_model(client, model, sent, tools, compat=compat, on_first=first)
            n_calls += 1
            row = _usage_row(task, policy, trunk_turn - 1, r, sent, branch=i + 1, branch_turn=bt)
            with lock:
                turns.append(row)
            ev("branch_call_end", turn=trunk_turn, branch=i + 1, prompt_tokens=row["prompt_tokens"],
               cached_tokens=row["cached_tokens"], completion_tokens=row["completion_tokens"], ttft=r["ttft"], latency=r["latency"])
            if not r["calls"]:
                ans = r["text"]
                break
            hist.append(_assistant_msg(r, f"b{i}_{bt}"))
            for c in r["calls"]:
                try:
                    a = json.loads(c["arguments"] or "{}")
                except json.JSONDecodeError:
                    a = None
                if c["name"] == "submit_answer" and a is not None:
                    ans, content = str(a.get("answer", "")), "Answer received."
                elif a is None:
                    content = json.dumps({"error": "arguments were not valid JSON"})
                elif c["name"] == "fork":
                    content = json.dumps({"error": "branches cannot fork; answer with the other tools"})
                elif c["name"] == "expand":
                    try:
                        content = json.dumps(bpol.expand(**a), separators=(",", ":"))
                    except TypeError as e:
                        content = json.dumps({"error": f"bad expand arguments: {e}"})
                else:
                    raw_out = shop.call(c["name"], a)
                    rc = len(json.dumps(raw_out, separators=(",", ":")))
                    content = bpol.tool_content(raw_out, c["id"])
                    ev("branch_tool", turn=trunk_turn, branch=i + 1, name=c["name"], args=c["arguments"] or "{}",
                       raw_chars=rc, chars=len(content))
                hist.append({"role": "tool", "tool_call_id": c["id"], "content": content})
            if ans is not None:
                break
        with lock:
            policy.refs.update({k: v for k, v in bpol.refs.items() if k.startswith(bpol.prefix)})
        ev("branch_answer", turn=trunk_turn, branch=i + 1, question=q, answer=ans, calls=n_calls)
        return {"q": q, "answer": ans}

    def run_fork(questions, prefix, trunk_turn):
        qs = [str(q) for q in questions][:policy.max_branches] if isinstance(questions, list) else []
        if not qs:
            return json.dumps({"error": "fork needs a non-empty list of sub-questions"})
        ev("fork", turn=trunk_turn, questions=qs, mode=policy.fanout)
        out, warmed = [None] * len(qs), threading.Event()

        def go(i):
            try:
                out[i] = run_branch(i, qs[i], prefix, trunk_turn, warmed.set if i == 0 else None)
            except Exception as e:                         # a broken branch returns an error line, not a crash
                out[i] = {"q": qs[i], "answer": None, "error": f"{type(e).__name__}: {str(e)[:160]}"}
                ev("branch_answer", turn=trunk_turn, branch=i + 1, question=qs[i], answer=None, error=out[i]["error"], calls=0)
            finally:
                if i == 0:
                    warmed.set()
        t0 = time.perf_counter()
        threads = [threading.Thread(target=go, args=(i,), daemon=True) for i in range(len(qs))]
        if policy.fanout == "warm":                        # warm the shared prefix first, then fan out
            threads[0].start(); warmed.wait(timeout=120)
            for th in threads[1:]:
                th.start()
        else:
            for th in threads:
                th.start()
        for th in threads:
            th.join()
        content = json.dumps(out, separators=(",", ":"))
        ev("join", turn=trunk_turn, branches=len(qs), chars=len(content), seconds=time.perf_counter() - t0, content=content[:1500])
        return content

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
        row = _usage_row(task, policy, turn, r, sent)
        turns.append(row)
        ev("call_end", turn=turn + 1, prompt_tokens=row["prompt_tokens"], cached_tokens=row["cached_tokens"],
           completion_tokens=row["completion_tokens"], ttft=r["ttft"], latency=r["latency"])
        if not r["calls"]:                       # answered in plain text: take it as final
            answer = r["text"]
            history.append({"role": "assistant", "content": answer})
            break
        history.append(_assistant_msg(r, turn))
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
            elif c["name"] == "fork":
                forks += 1
                content = run_fork(args.get("questions"), sent, turn + 1)
                branches += len(json.loads(content)) if content.startswith("[") else 0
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
                ref = f"{policy.prefix}_{policy.n}" if c["id"] in policy.summaries else None
                ev("tool_result", turn=turn + 1, name=c["name"], raw_chars=raw_chars[c["id"]],
                   chars=len(content), ref=ref, appended_summary=content.startswith("[ContextRelay"),
                   summary_chars=len(policy.summaries.get(c["id"], "")) or None, content=content[:1500])
            history.append({"role": "tool", "tool_call_id": c["id"], "content": content})
        if done:
            break
    gold = task.get("answer")
    passed = (answer is not None and check(task, answer)) if gold is not None else None
    wall = time.perf_counter() - t_start
    trunk_calls = sum(1 for t in turns if "branch" not in t)
    ev("answer", answer=answer, gold=gold, passed=passed, expands=expands, calls=trunk_calls, wall=wall,
       forks=forks, branches=branches)
    result = {"task": task["id"], "policy": policy.name, "passed": bool(passed),
              "answer": answer, "gold": gold, "turns": trunk_calls, "expands": expands,
              "wall": wall, "forks": forks, "branches": branches,
              "branch_calls": sum(1 for t in turns if "branch" in t)}
    # what the model actually saw at the end (after any history edits), for proof examples
    result["transcript"] = {"question": task["question"], "raw_chars": raw_chars,
                            "messages": [m for m in history if m["role"] != "system"]}
    return result, turns
