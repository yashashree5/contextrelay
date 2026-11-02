"""A fake OpenAI-compatible streaming server for testing the pipeline offline.
It imitates prefix caching (cached tokens = shared prefix with an earlier request).
Its numbers are NOT results; it only proves the code runs end to end."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SEEN, LOCK = [], threading.Lock()
DELAY = 0.0   # >0 imitates prefill time (more uncached tokens = slower first token); for the live UI only


def shared_prefix(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = body["messages"]
        text = json.dumps(msgs)
        with LOCK:
            best = max((shared_prefix(text, s) for s in SEEN), default=0)
            SEEN.append(text)
        last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        n_tool = sum(m["role"] == "tool" for m in msgs[last_user:])     # tool results since the latest user message
        names = {t["function"]["name"] for t in body["tools"]}
        branch = str(msgs[last_user].get("content", "")).startswith("You are a helper branch")
        if branch:                                                        # fork-join helper: one lookup, one line
            call = ("list_orders", {"customer_id": 8, "status": "delivered"}) if n_tool == 0 else ("submit_answer", {"answer": "spent 1234.56"})
        elif "fork" in names and n_tool == 1:
            call = ("fork", {"questions": [f"Total delivered spend of customer {c}?" for c in (8, 18, 25, 31)]})
        elif "fork" in names and n_tool == 2:
            call = ("search_products", {"category": "kitchen"})
        elif "fork" in names and n_tool >= 3:
            call = ("submit_answer", {"answer": "56"})
        elif n_tool == 0:
            call = ("find_customers", {"city": "Austin"})
        elif n_tool == 1:
            call = ("list_orders", {"customer_id": 8})
        elif n_tool == 2 and any(t["function"]["name"] == "expand" for t in body["tools"]):
            call = ("expand", {"ref_id": "ref_1", "fields": ["id", "name"], "contains": "a"})
        elif n_tool <= 3:
            call = ("search_products", {"category": "kitchen"})
        else:
            call = ("submit_answer", {"answer": "56"})
        args = json.dumps(call[1])
        chunks = [{"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": f"c{len(SEEN)}", "type": "function",
                   "function": {"name": call[0], "arguments": ""}}]}}]}]
        for i in range(0, len(args), 7):
            chunks.append({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": args[i:i + 7]}}]}}]})
        prompt = len(text) // 4
        chunks.append({"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": 20, "total_tokens": prompt + 20,
                                                "prompt_tokens_details": {"cached_tokens": (best // 4) // 64 * 64}}})
        if DELAY:
            time.sleep(DELAY * (0.25 + max(0, prompt - best // 4) / 6000))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for c in chunks:
            if DELAY:
                time.sleep(DELAY * 0.02)
            c.update({"id": "x", "object": "chat.completion.chunk", "created": 0, "model": body["model"]})
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
