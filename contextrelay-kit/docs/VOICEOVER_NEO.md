# ContextRelay · voice-over for Google Vids (voice: Neo, upbeat, medium pitch)

The video at `/video` runs **1:59.5**. Its on-screen captions are this exact script, so the voice and the picture match
line by line. In Google Vids, start each line at the time shown. Keep the speed at 1.0x; every line fits its slot at
Neo's normal pace.

| Start | End | Scene | Neo says |
|---|---|---|---|
| 0:00 | 0:03 | Title | Silicon Squad presents ContextRelay. |
| 0:03 | 0:10 | The pitch | The hottest topic in every company, in every domain: token usage. ContextRelay is one harness that cuts it. |
| 0:10 | 0:20 | Level 1 · the problem | AI agents re-read everything. Every tool result is pasted in whole, and the agent re-reads it all before every move. |
| 0:20 | 0:29 | Level 2 · why this question | Our test question: five customers, ten lookups, big JSON and free-text fields. Everything that makes agent memory blow up. |
| 0:29 | 0:39 | Level 3 · baseline run | First, Kimi K3 on Fireworks, used the normal way. 11 model calls, and the prompt grows to 7,732 tokens. |
| 0:39 | 0:51 | Level 3 · inside the baseline | Inside the baseline, every raw result is pasted back in full. The conversation only grows, and you pay for it on every call. |
| 0:51 | 1:03 | Level 4 · power-up | Power-up: the ContextRelay harness. Context minimization, nothing lost with expand, context branching, and a contamination shield. |
| 1:03 | 1:08 | Level 5 · same test | Same model. Same tools. Same question. |
| 1:08 | 1:20 | Level 5 · harness at work | Raw data goes to the ref store. Each customer gets its own parallel branch and sends back one line. Biggest prompt: 2,307 instead of 7,732. |
| 1:20 | 1:21.6 | Level 6 · the 10 metrics | Now the 10 metrics, on 100 held-out tasks. |
| 1:21.6 | 1:24.6 | Metric 1 | One. Pass rate: 95 versus 98. Statistically tied. |
| 1:24.6 | 1:27.6 | Metric 2 | Two. Heavy tasks: 90 versus 96. |
| 1:27.6 | 1:30.6 | Metric 3 | Three. Control: 100 percent both. No harm. |
| 1:30.6 | 1:33.6 | Metric 4 | Four. Tokens per task: down 23 percent. |
| 1:33.6 | 1:36.6 | Metric 5 | Five. Time to first token: about equal. |
| 1:36.6 | 1:39.6 | Metric 6 | Six. Latency per task: about equal. |
| 1:39.6 | 1:42.6 | Metric 7 | Seven. Main metric: cost per correct, down 24 percent. |
| 1:42.6 | 1:45.6 | Metric 8 | Eight. Overhead: 0.34 expand calls per task. |
| 1:45.6 | 1:48.6 | Metric 9 | Nine. Extractor tokens: zero. Rules, not models. |
| 1:48.6 | 1:51.6 | Metric 10 | Ten. McNemar: no significant difference in accuracy. |
| 1:51.6 | 1:56 | Bonus | Bonus: injections, 20 down to zero. Nemotron: same accuracy. |
| 1:56 | 1:59.5 | Outro | ContextRelay: read less, read cleaner, work in parallel. |

## What each metric tile shows, and why it is there

Kimi K3 on Fireworks, 100 held-out tasks. Each tile has two bars: **Baseline · Frontier** (Kimi K3, full history) and **Frontier + ContextRelay**.

| # | Metric | Baseline · Frontier / **Frontier + ContextRelay** | Why it matters |
|---|---|---|---|
| 1 | Pass rate (SQL-graded, 95% CI) | 98% / **95%** | Savings only count if answers stay right. |
| 2 | Pass rate, heavy tasks (the 50 biggest prompts) | 96% / **90%** | Heavy tasks are where context bloats. |
| 3 | Pass rate, light tasks (the control) | 100% / **100%** | Proves the harness does no harm. |
| 4 | Total tokens per task (input per call 1,561 → 1,111) | 8,415 / **6,494** (−23%) | Every re-read token is billed. |
| 5 | Time to first token, median | 1.49 s / **1.56 s** | The wait before the first word. |
| 6 | Latency per task, median | 11.6 s / **12.3 s** | The whole task, tools included. |
| 7 | Cost per 1,000 correct (cached rate), the main metric | $5.59 / **$4.22** (−24%) | The price of a right answer. |
| 8 | Expand calls per task | 0 / **0.34** | The price of compression. |
| 9 | Extractor tokens | **0** (rule-based summaries) | No extra model reads the data. |
| 10 | McNemar, exact paired test | 5 vs 2 disagreeing tasks, p = 0.45: no significant difference | Is the difference real, or luck? |
| + | Contamination shield | injected instruction reached the model: 20 of 20 → **0 of 20** | Trusted agents. |
| + | NVIDIA Nemotron 3 Ultra on Fireworks | 98% = 98%, peak prompt −30% | Works on a second model. |

Note on metric 1: the pass rule is our own SQL check on the final answer, not BFCL's per-turn state checks, because the
benchmark is our ContextRelay Shop, not BFCL.
