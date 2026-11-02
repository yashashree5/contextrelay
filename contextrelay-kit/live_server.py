"""ContextRelay Live: type a prompt, watch baseline (left) and ContextRelay (right) run it side by side.

  python live_server.py                 # then open http://127.0.0.1:8800 and paste your Fireworks key + model in Settings
  python live_server.py --mock          # start on the offline mock model (numbers are NOT results)

Optional: put the frontier model on the left lane (it keeps its own key and is not changed by Settings):
  python live_server.py --left-model <frontier-model> --left-base-url <endpoint> --left-key-env FRONTIER_API_KEY \
      --left-compat --left-label Frontier --left-prices 5,0.5,30

The key you paste stays in this process. It is never sent back to the browser (only a masked form like fw_...a1b2),
never logged, and only written to disk if you tick "Remember", into contextrelay-kit/.env (git-ignored).
The server listens on 127.0.0.1 only and rejects requests from other websites.
"""
import argparse
import json
import os
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from openai import OpenAI

from agent import new_history, run_turn
from policies import POLICIES
from tools import Shop
import bench

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(HERE, ".env")
FIREWORKS_URL = "https://api.fireworks.ai/inference/v1"

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=None, help="Fireworks model id (can also be set in the UI)")
ap.add_argument("--prices", default="0.9,0.45,0.9", help="$ per 1M tokens: input,cached,output (can also be set in the UI)")
ap.add_argument("--left-model"); ap.add_argument("--left-base-url"); ap.add_argument("--left-key-env")
ap.add_argument("--left-prices"); ap.add_argument("--left-label", default=None)
ap.add_argument("--left-compat", action="store_true", help="frontier reasoning model on the left")
ap.add_argument("--left-policy", default="full"); ap.add_argument("--right-policy", default="relay_append")
ap.add_argument("--mock", action="store_true", help="start on the bundled mock model")
ap.add_argument("--mock-delay", type=float, default=1.0, help="mock prefill delay factor, for a watchable pace")
ap.add_argument("--port", type=int, default=8800)
args = ap.parse_args()


def parse_prices(spec):
    a, b, c = (float(x) for x in str(spec).split(","))
    return {"in": a, "cached": b, "out": c}


def mask(key):
    if not key:
        return None
    return f"{key[:3]}…{key[-4:]}" if len(key) > 10 else "…" + key[-2:]


def read_env():
    out = {}
    if os.path.exists(ENV_FILE):
        for line in open(ENV_FILE, encoding="utf-8"):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                out[k.strip()] = v.strip().strip('"')
    return out


def write_env(values):
    cur = read_env()
    cur.update({k: v for k, v in values.items() if v is not None})
    for k in [k for k, v in values.items() if v is None]:
        cur.pop(k, None)
    with open(ENV_FILE, "w", encoding="utf-8") as f:
        f.write("# written by live_server.py; git-ignored. Delete this file to forget the key.\n")
        for k, v in cur.items():
            f.write(f"{k}={v}\n")


# ---------- settings: one Fireworks key + model shared by every lane that runs on Fireworks ----------
env = read_env()
LOCK = threading.Lock()
SETTINGS = {
    "key": os.environ.get("FIREWORKS_API_KEY") or env.get("FIREWORKS_API_KEY"),
    "model": args.model or env.get("CR_MODEL"),
    "prices": parse_prices(env.get("CR_PRICES") or args.prices),
    "remembered": bool(env.get("FIREWORKS_API_KEY")),
    "mode": "mock" if args.mock else "fireworks",
    "tested": None,                        # result of the last key/model test
}
MOCK = {"url": None}


def mock_url():
    if MOCK["url"] is None:
        import mock_server
        mock_server.DELAY = args.mock_delay
        srv = ThreadingHTTPServer(("127.0.0.1", 0), mock_server.H)   # port 0: a free port, never a stale mock's
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        MOCK["url"] = f"http://127.0.0.1:{srv.server_port}/v1"
    return MOCK["url"]


LEFT_CLI = None
if args.left_model:
    LEFT_CLI = {"model": args.left_model, "base_url": args.left_base_url or FIREWORKS_URL,
                "key": os.environ.get(args.left_key_env or "", ""), "compat": args.left_compat,
                "prices": parse_prices(args.left_prices or args.prices), "label": args.left_label or "Baseline",
                "source": "cli"}


def lane_cfg(lane):
    """Current config for a lane, resolved from SETTINGS (or the fixed CLI frontier config on the left)."""
    if lane == "left" and LEFT_CLI and SETTINGS["mode"] != "mock":
        return dict(LEFT_CLI)
    label = "Baseline" if lane == "left" else "ContextRelay"
    if SETTINGS["mode"] == "mock":
        return {"model": "mock", "base_url": mock_url(), "key": "NONE", "compat": False,
                "prices": SETTINGS["prices"], "label": label, "source": "mock"}
    return {"model": SETTINGS["model"], "base_url": FIREWORKS_URL, "key": SETTINGS["key"], "compat": False,
            "prices": SETTINGS["prices"], "label": label, "source": "fireworks"}


def ready(cfg):
    if cfg["source"] == "mock":
        return None
    if not cfg["key"]:
        return "No API key set. Open Settings and paste your Fireworks key."
    if not cfg["model"]:
        return "No model set. Open Settings and enter a Fireworks model id (accounts/fireworks/models/...)."
    return None


def public_config():
    with LOCK:
        lanes = {}
        for lane in ("left", "right"):
            c = lane_cfg(lane)
            lanes[lane] = {"model": c["model"], "label": c["label"], "prices": c["prices"], "compat": c["compat"],
                           "source": c["source"], "key_masked": mask(c["key"]) if c["source"] != "mock" else None,
                           "policy": args.left_policy if lane == "left" else args.right_policy, "ready": ready(c) is None}
        return {"mock": SETTINGS["mode"] == "mock", "policies": list(POLICIES), "lanes": lanes,
                "settings": {"mode": SETTINGS["mode"], "has_key": bool(SETTINGS["key"]), "key_masked": mask(SETTINGS["key"]),
                             "model": SETTINGS["model"], "prices": SETTINGS["prices"], "remembered": SETTINGS["remembered"],
                             "tested": SETTINGS["tested"], "left_fixed": bool(LEFT_CLI)},
                "samples": [{"id": t["id"], "question": t["question"], "answer": t["answer"], "split": t["split"]} for t in TASKS]}


def test_connection(key, model):
    """One tiny request (1 output token) to prove the key and model work."""
    try:
        c = OpenAI(base_url=FIREWORKS_URL, api_key=key, max_retries=0, timeout=40)
        c.chat.completions.create(model=model, messages=[{"role": "user", "content": "Say ok."}], max_tokens=1, temperature=0)
        return {"ok": True, "message": f"Key and model work ({model}).", "at": time.strftime("%H:%M:%S")}
    except Exception as e:
        msg = str(e)
        if key and key in msg:
            msg = msg.replace(key, mask(key))
        hint = ""
        if "401" in msg or "403" in msg or "nauthor" in msg:
            hint = " The key was rejected: check you copied the whole key from Fireworks."
        elif "404" in msg or "not found" in msg.lower():
            hint = " Model not found: use the full id, e.g. accounts/fireworks/models/<name>."
        return {"ok": False, "message": f"{type(e).__name__}: {msg[:300]}{hint}", "at": time.strftime("%H:%M:%S")}


def list_models(key):
    """Serverless Fireworks models that accept tools, from the public model list (needs a valid key)."""
    import urllib.error, urllib.parse, urllib.request
    out, token = [], ""
    try:
        for _ in range(10):
            url = "https://api.fireworks.ai/v1/accounts/fireworks/models?pageSize=200" + (f"&pageToken={urllib.parse.quote(token)}" if token else "")
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                j = json.load(r)
            for m in j.get("models", []):
                if m.get("supportsTools") and m.get("supportsServerless") and m.get("state", "READY") == "READY":
                    out.append({"id": m["name"], "name": m.get("displayName") or m["name"].rsplit("/", 1)[-1],
                                "context": m.get("contextLength")})
            token = j.get("nextPageToken")
            if not token:
                break
    except urllib.error.HTTPError as e:
        hint = " The key was rejected; check you copied the whole key." if e.code in (401, 403) else ""
        return {"ok": False, "message": f"Fireworks returned HTTP {e.code} for the model list.{hint}"}
    except Exception as e:
        return {"ok": False, "message": f"Could not load the model list: {type(e).__name__}"}
    return {"ok": True, "models": sorted(out, key=lambda m: m["id"])}


# ---------- data ----------
if not os.path.exists(os.path.join(HERE, "shop.db")) or not os.path.exists(os.path.join(HERE, "tasks.json")):
    import subprocess, sys                         # first start: build the seeded shop and the task sets
    subprocess.run([sys.executable, "shop.py"], cwd=HERE, check=True)
    subprocess.run([sys.executable, "tasks.py"], cwd=HERE, check=True)
SHOP = Shop(os.path.join(HERE, "shop.db"))
TASKS = []
for f, split in (("tasks.json", "test"), ("tasks_dev.json", "dev")):
    p = os.path.join(HERE, f)
    if os.path.exists(p):
        TASKS += [dict(t, split=split) for t in json.load(open(p))]
BY_ID = {t["id"]: t for t in TASKS}
BENCH = bench.Runner()


def dataset_facts():
    """Counts and real tool-output sizes, measured on demand (nothing hand-typed)."""
    with SHOP.lock:
        q = lambda sql: SHOP.con.execute(sql).fetchone()[0]
        counts = {"customers": q("SELECT COUNT(*) FROM customers"), "products": q("SELECT COUNT(*) FROM products"),
                  "orders": q("SELECT COUNT(*) FROM orders"), "line_items": q("SELECT COUNT(*) FROM order_items"),
                  "cities": q("SELECT COUNT(DISTINCT city) FROM customers"), "shared_first_names": q(
                      "SELECT COUNT(*) FROM (SELECT substr(name,1,instr(name,' ')-1) f FROM customers GROUP BY f HAVING COUNT(*)>1)")}
    sizes = {}
    for name, a in (("find_customers", {"city": "Austin"}), ("list_orders", {"customer_id": 8}),
                    ("get_order", {"order_id": 1}), ("search_products", {"category": "kitchen"})):
        out = SHOP.call(name, a)
        sizes[name] = {"args": a, "rows": len(out) if isinstance(out, list) else 1, "tokens": round(len(json.dumps(out, separators=(",", ":"))) / 4)}
    types = {}
    for t in TASKS:
        k = t["id"].replace("dev-", "").rsplit("-", 1)[0]
        d = types.setdefault(k, {"test": 0, "dev": 0, "example": None, "answer": None, "kind": t.get("kind")})
        d[t["split"]] += 1
        if t["split"] == "test" and d["example"] is None:
            d["example"], d["answer"] = t["question"], t["answer"]
    return {"counts": counts, "tool_tokens": sizes, "types": types,
            "test": sum(1 for t in TASKS if t["split"] == "test"), "dev": sum(1 for t in TASKS if t["split"] == "dev")}
BY_Q = {t["question"].strip(): t for t in TASKS}


# ---------- conversations: each side keeps its history, policy (ref store) and run tag across user messages ----------
SESSIONS = {}          # sid -> {"lanes": {lane: {...}}, "turns": int, "lock": Lock, "used": time}


def get_session(sid, pol, cfgs):
    """Reuse the conversation if the policies and models are unchanged; otherwise start a new one."""
    with LOCK:
        s = SESSIONS.get(sid)
        sig = {lane: (pol[lane], cfgs[lane]["model"], cfgs[lane]["base_url"]) for lane in ("left", "right")}
        if s is None or s["sig"] != sig:
            sid = sid if s is None and sid else uuid.uuid4().hex[:12]
            lanes = {}
            for lane in ("left", "right"):
                p = POLICIES[pol[lane]]()
                tag = f"live-{lane}-{uuid.uuid4().hex[:8]}"   # fixed for the whole conversation, so earlier turns stay cached
                lanes[lane] = {"policy": p, "history": new_history(p, tag)}
            s = SESSIONS[sid] = {"sid": sid, "sig": sig, "lanes": lanes, "turns": 0, "lock": threading.Lock()}
            for old in sorted(SESSIONS, key=lambda k: SESSIONS[k].get("used", 0))[:-20]:
                SESSIONS.pop(old, None)                      # keep the 20 most recent conversations
        s["used"] = time.time()
        return s


def run_lane(lane, cfg, task, sess, q, t0):
    pin, pc, po = cfg["prices"]["in"], cfg["prices"]["cached"], cfg["prices"]["out"]
    st = sess["lanes"][lane]

    def emit(kind, **d):
        if kind in ("call_end", "branch_call_end"):
            p, c, o = d.get("prompt_tokens") or 0, d.get("cached_tokens") or 0, d.get("completion_tokens") or 0
            d["cost"] = ((p - c) * pin + c * pc + o * po) / 1e6
        q.put({"lane": lane, "kind": kind, "t": time.perf_counter() - t0, **d})

    try:
        client = OpenAI(base_url=cfg["base_url"], api_key=cfg["key"] or "EMPTY", max_retries=3, timeout=180)
        run_turn(client, cfg["model"], st["history"], task, st["policy"], SHOP, compat=cfg["compat"], on_event=emit)
    except Exception as e:
        msg = str(e)
        if cfg["key"] and cfg["key"] in msg:
            msg = msg.replace(cfg["key"], mask(cfg["key"]))
        q.put({"lane": lane, "kind": "error", "message": f"{type(e).__name__}: {msg[:400]}"})
    q.put({"lane": lane, "kind": "done"})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass                                       # no request logging: URLs carry prompts, never keys, but keep it quiet

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _same_origin(self):
        """Block other websites from driving this server (and spending credits) through your browser."""
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            return False
        origin = self.headers.get("Origin")
        return origin in (None, "null", f"http://127.0.0.1:{args.port}", f"http://localhost:{args.port}")

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._send(200, open(os.path.join(HERE, "live.html"), "rb").read(), "text/html; charset=utf-8")
        if u.path in ("/architecture", "/architecture.html"):
            return self._send(200, open(os.path.join(HERE, "architecture.html"), "rb").read(), "text/html; charset=utf-8")
        if u.path in ("/architecture-3d", "/architecture_3d.html"):   # the earlier scripted 3D view, kept as a backup
            return self._send(200, open(os.path.join(HERE, "architecture_3d.html"), "rb").read(), "text/html; charset=utf-8")
        if u.path in ("/eval", "/eval.html"):           # judges' checklist + benchmark on the held-out test set
            return self._send(200, open(os.path.join(HERE, "eval.html"), "rb").read(), "text/html; charset=utf-8")
        if u.path in ("/chat", "/chat.html"):           # conversation mode: follow-ups continue the same conversation
            return self._send(200, open(os.path.join(HERE, "chat.html"), "rb").read(), "text/html; charset=utf-8")
        if not self._same_origin():
            return self._send(403, {"error": "cross-site request refused"})
        if u.path == "/api/config":
            return self._send(200, public_config())
        if u.path == "/api/run":
            return self.run(parse_qs(u.query))
        if u.path == "/api/reset":
            sid = parse_qs(u.query).get("sid", [""])[0]
            with LOCK:
                SESSIONS.pop(sid, None)
            return self._send(200, {"ok": True})
        if u.path in ("/api/contamination", "/api/forktrace"):   # measured evidence files for the Evaluation page
            p = os.path.join(HERE, "results_contam", "summary.json") if u.path == "/api/contamination" else os.path.join(HERE, "docs", "fork_trace_kimi.json")
            if not os.path.exists(p):
                return self._send(200, {"ok": False})
            d = json.load(open(p, encoding="utf-8")); d["ok"] = True
            return self._send(200, d)
        if u.path in ("/video", "/video.html"):         # the timed presentation video (record with Win+Alt+R)
            return self._send(200, open(os.path.join(HERE, "video.html"), "rb").read(), "text/html; charset=utf-8")
        if u.path in ("/eval-full", "/eval_full.html"):
            return self._send(200, open(os.path.join(HERE, "eval_full.html"), "rb").read(), "text/html; charset=utf-8")
        if u.path == "/api/dataset":                    # facts about the benchmark data, measured from shop.db and the task files
            return self._send(200, dataset_facts())
        if u.path == "/api/benchmark":                  # metrics over the held-out test set (Architecture page)
            src = parse_qs(u.query).get("source", ["auto"])[0]
            ui, cli, kimi = os.path.join(HERE, "results_ui"), os.path.join(HERE, "results"), os.path.join(HERE, "results_kimi")
            have = lambda d: os.path.exists(os.path.join(d, "results.jsonl"))
            if src == "auto":                           # the headline: Kimi K3 vs Kimi K3 + ContextRelay, once it exists
                cands = [d for d in (ui, cli) if have(d)]
                d = kimi if have(kimi) else max(cands, key=lambda d: os.path.getmtime(os.path.join(d, "results.jsonl"))) if cands else ui
            else:
                d = {"cli": cli, "kimi": kimi, "nemotron": os.path.join(HERE, "results_nemotron"), "glm": ui}.get(src, ui)
            data = bench.compute(d, SETTINGS["prices"], model_prices=bench.load_model_prices(os.path.join(HERE, "model_prices.json")))
            data.update(source=os.path.basename(d), status=BENCH.status(),
                        test_tasks=len([t for t in TASKS if t["split"] == "test"]))
            return self._send(200, data)
        self._send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        if not self._same_origin() or "application/json" not in (self.headers.get("Content-Type") or ""):
            return self._send(403, {"error": "refused"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "bad JSON"})
        if u.path == "/api/settings":
            return self.settings(body)
        if u.path == "/api/models":
            key = (body.get("key") or "").strip() or SETTINGS["key"]
            if not key:
                return self._send(400, {"error": "Paste your API key first."})
            return self._send(200, list_models(key))
        if u.path == "/api/benchmark/run":
            if body.get("stop"):
                BENCH.stop(); return self._send(200, {"ok": True, "status": BENCH.status()})
            pols = [p for p in body.get("policies", []) if p in POLICIES]
            if not pols:
                return self._send(400, {"error": "Pick at least one policy."})
            with LOCK:
                cfg = lane_cfg("right")
            problem = ready(cfg)
            if problem:
                return self._send(400, {"error": problem})
            n = max(1, min(int(body.get("n") or 20), 100))
            tasks = bench.pick_tasks([t for t in TASKS if t["split"] == "test"], n)
            client = OpenAI(base_url=cfg["base_url"], api_key=cfg["key"] or "EMPTY", max_retries=4, timeout=180)
            ok = BENCH.start(os.path.join(HERE, "results_ui"), tasks, pols, client, cfg["model"], SHOP,
                             concurrency=max(1, min(int(body.get("concurrency") or 4), 8)))
            return self._send(200 if ok else 409, {"ok": ok, "status": BENCH.status(), "error": None if ok else "A benchmark is already running."})
        self._send(404, {"error": "not found"})

    def settings(self, body):
        action = body.get("action", "save")
        with LOCK:
            if action == "mock":
                SETTINGS["mode"] = "mock"
            elif action == "forget":
                SETTINGS.update(key=None, tested=None, remembered=False)
                if os.path.exists(ENV_FILE):
                    write_env({"FIREWORKS_API_KEY": None})
                if SETTINGS["mode"] == "fireworks":
                    pass
            elif action == "save":
                key = (body.get("key") or "").strip()
                if key:
                    SETTINGS["key"] = key
                if body.get("model") is not None:
                    SETTINGS["model"] = body["model"].strip() or None
                if body.get("prices"):
                    try:
                        SETTINGS["prices"] = parse_prices(",".join(str(float(x)) for x in body["prices"]))
                    except (ValueError, TypeError):
                        return self._send(400, {"error": "prices must be three numbers ($ per 1M tokens)"})
                SETTINGS["mode"] = "fireworks"
                SETTINGS["remembered"] = bool(body.get("remember"))
                if SETTINGS["remembered"]:
                    write_env({"FIREWORKS_API_KEY": SETTINGS["key"], "CR_MODEL": SETTINGS["model"],
                               "CR_PRICES": ",".join(str(SETTINGS["prices"][k]) for k in ("in", "cached", "out"))})
                elif os.path.exists(ENV_FILE):
                    write_env({"FIREWORKS_API_KEY": None})
            key, model = SETTINGS["key"], SETTINGS["model"]
        if action == "save" and key and model and body.get("test", True):
            res = test_connection(key, model)
            with LOCK:
                SETTINGS["tested"] = res
        return self._send(200, public_config())

    def run(self, qs):
        text = (qs.get("q", [""])[0]).strip()
        task = BY_ID.get(qs.get("task", [""])[0]) or BY_Q.get(text)
        if task is None:
            if not text:
                return self._send(400, {"error": "empty prompt"})
            task = {"id": "live", "question": text, "answer": None, "kind": "text", "candidates": []}
        with LOCK:
            cfgs = {lane: lane_cfg(lane) for lane in ("left", "right")}
        pol = {"left": qs.get("left", [args.left_policy])[0], "right": qs.get("right", [args.right_policy])[0]}
        if any(p not in POLICIES for p in pol.values()):
            return self._send(400, {"error": "unknown policy"})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        sess = get_session(qs.get("sid", [""])[0], pol, cfgs)
        if not sess["lock"].acquire(blocking=False):
            self.wfile.write(b'data: {"kind": "busy"}\n\n'); return
        sess["turns"] += 1
        start = {"kind": "start", "sid": sess["sid"], "user_turn": sess["turns"], "task": task["id"], "question": task["question"],
                 "gold": task.get("answer"), "policies": pol}
        self.wfile.write(f"data: {json.dumps(start)}\n\n".encode())
        q, t0 = queue.Queue(), time.perf_counter()
        workers = []
        for lane in ("left", "right"):
            problem = ready(cfgs[lane])
            if problem:
                q.put({"lane": lane, "kind": "error", "message": problem}); q.put({"lane": lane, "kind": "done"})
            else:
                th = threading.Thread(target=run_lane, args=(lane, cfgs[lane], task, sess, q, t0), daemon=True); th.start(); workers.append(th)
        threading.Thread(target=lambda: ([w.join() for w in workers], sess["lock"].release()), daemon=True).start()
        done = 0
        try:
            while done < 2:
                try:
                    ev = q.get(timeout=5)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n"); self.wfile.flush()
                    continue
                done += ev["kind"] == "done"
                self.wfile.write(f"data: {json.dumps(ev, default=str)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b'data: {"kind": "finished"}\n\n'); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass                                   # the browser closed the stream (Stop); lanes finish in the background


if __name__ == "__main__":
    s = SETTINGS
    state = "MOCK model (numbers are not results)" if s["mode"] == "mock" else \
        f"Fireworks · key {'set ' + mask(s['key']) if s['key'] else 'NOT set (add it in Settings)'} · model {s['model'] or 'NOT set'}"
    print(f"ContextRelay Live on http://127.0.0.1:{args.port}   {state}")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
