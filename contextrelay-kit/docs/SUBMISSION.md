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
accuracy (exact McNemar p = 0.45, not significant). In an injection test, a planted instruction reached the model in 20 of 20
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

## Sponsor track

Fireworks: every model call in the benchmark, the demo and the UI runs on Fireworks serverless models (Kimi K3, GLM-5.3).

## Demo video

Recorded from the `/video` page (under 120 seconds): the problem, a test prompt on the frontier model, the baseline
architecture, the ContextRelay tweak, the same prompt with ContextRelay, and the before/after metrics.
