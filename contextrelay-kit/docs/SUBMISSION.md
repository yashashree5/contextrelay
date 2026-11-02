# ContextRelay · submission text (Silicon Squad)

## Project overview

**Task.** Tool-calling AI agents answer business questions by calling APIs that return large JSON. Every raw result is
pasted into the conversation and re-read on every later model call, so agents pay for the same tokens again and again, get
slower as the conversation grows, and carry anything hidden inside that data (including injected instructions) into every
prompt.

**Intended user.** Teams running tool-calling agents on hosted models, who pay per input token and wait on time to first
token: customer support, operations and analytics agents over internal APIs.

**Approach.** ContextRelay is a harness, not a new model. It sits between the agent loop and the model on Fireworks:
1. Raw tool output goes to a ref store outside the prompt.
2. A short rule-based summary with a pointer (`ref_n`) is appended to the conversation once and never edited, so the
   provider's prompt cache keeps matching.
3. `expand(ref)` returns exact rows on demand, so nothing is lost.
4. Fork-join: independent lookups run in parallel branches that start from the cached conversation and return one line each;
   raw data never reaches the main conversation.

**Why it matters.** On 100 held-out tasks with the same frontier model (Kimi K3 on Fireworks) on both sides, ContextRelay
reads 41% fewer fresh tokens per task, has a 41% smaller peak prompt and 24% lower cost per correct answer, at 95% vs 98%
accuracy (exact McNemar p = 0.45, not significant). The obvious fix, truncating old tool outputs, drops to 44% accuracy
because the agent loses data and loops (McNemar p = 1.7e-12 vs ContextRelay). In an injection test, a planted instruction reached the model in 20 of 20
tasks with full history and 0 of 20 with ContextRelay. Any Fireworks customer can adopt it without training anything.

## Before-and-after results

- **Baseline model:** Kimi K3 (`accounts/fireworks/models/kimi-k3`) on Fireworks, full conversation history.
- **Our system:** the same Kimi K3 with the ContextRelay harness.
- **Evaluation dataset:** ContextRelay Shop, a seeded SQLite store (200 customers, 300 products, 2,000 orders) with
  100 held-out test tasks over 4 task types and 20 separate dev tasks. Answers are computed by SQL; ties removed.
- **Metrics:** accuracy with 95% bootstrap CI, exact McNemar paired test, tokens read fresh per task, tokens sent, peak
  prompt, cached share, cost per 1,000 correct answers, time to first token (median, p95), injection reach.
- **Method:** same tasks, tools, system prompt, checker, temperature 0 and concurrency 4 for both sides; only the harness
  differs. Full numbers and limitations are in the README; raw logs are in `results_kimi/` and `results_contam/`.

## Sponsors: Fireworks, NVIDIA, Microsoft

**Fireworks (serving).** Every model call in the benchmark, the demo and the UI runs on Fireworks serverless models:
Kimi K3, NVIDIA Nemotron 3 Ultra and GLM-5.3. ContextRelay is built around Fireworks prompt caching. History is
append-only, so the cached prefix keeps matching, and the share of input served from cache rises from 59% to 68% on Kimi K3.
Fork-join branches start from the trunk's exact cached prompt.

**NVIDIA (NVIDIA Best-Use Award).** We ran the same 100 held-out tasks on **NVIDIA Nemotron 3 Ultra (NVFP4)**
(`accounts/fireworks/models/nemotron-3-ultra-nvfp4`), full history vs ContextRelay:

| Metric | Nemotron · full history | Nemotron + ContextRelay | Change |
|---|---|---|---|
| Pass rate (95% CI) | 98% (95–100) | 98% (95–100) | equal, McNemar p = 1.0 |
| Heavy / light tasks | 96% / 100% | 96% / 100% | equal |
| Peak prompt (largest call) | 3,353 | 2,363 | **−30%** |
| Tokens read fresh per task | 6,976 | 6,063 | −13% |
| Share of input served from cache | 19% | 30% | +11 pts |
| Input tokens per call | 1,701 | 1,541 | −9% |
| Time to first token, median | 1.13 s | 0.99 s | −12% |
| Latency per task, median | 7.9 s | 7.4 s | −6% |
| Cost per 1,000 correct | $8.11 | $7.68 | −5% (placeholder prices) |
| Expand calls per task | 0 | 0.55 | overhead |

Total tokens per task are about equal (9,631 vs 9,640), because Nemotron calls `expand` more often than Kimi K3. The gains are
smaller than on Kimi K3, but accuracy holds exactly, and the prompt, time to first token and latency all go down.
Fewer tokens per call means more agent tasks served per GPU at the same latency. Raw logs: `results_nemotron/`.

**Microsoft (trusted agentic AI).** A trusted agent must not obey instructions hidden in the data its tools return. In our
injection test, a planted instruction reached the model in 20 of 20 tasks with full history and **0 of 20** with
ContextRelay. The harness uses the OpenAI-compatible chat API, so it can sit in front of any compatible endpoint; we tested it
only on Fireworks. Built and run on Windows 11 with VS Code.

## Demo video

Recorded from the `/video` page (under 120 seconds): the problem, a test prompt on the frontier model, the baseline
architecture, the ContextRelay tweak, the same prompt with ContextRelay, and the before/after metrics.
