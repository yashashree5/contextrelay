# How context and retrieval work in ContextRelay

This doc explains what the model sees on each call, why the prompt cache stays warm, how the agent gets back data it did not see in full, and what happens when you send several prompts in the live UI.

## 1. Context inside one prompt (the agent loop)

`run_task` in [`agent.py`](../agent.py) runs one task. It is one prompt from the user, answered with up to 15 model calls:

```
history = [system("Run <run_tag>. <SYSTEM>"), user(question)]
loop:
    policy.before_call(history)      # editing policies change old messages here
    send the whole history to the model
    model returns a tool call  ->  run the tool  ->  append the result
    stop when the model calls submit_answer or answers in plain text
```

Every call sends the whole `history`. What differs between policies is what a tool result looks like when it goes into `history`, and whether earlier messages are changed later.

## 2. The `relay_append` flow (ContextRelay)

When a shop tool returns its raw JSON (about 2,000 to 3,500 tokens), [`policies.py`](../policies.py) does this:

1. `_store()` saves the raw output in `policy.refs["ref_N"]`. This is an in-memory dict outside the prompt.
2. `summarize()` builds a short summary using fixed rules, with no model call:
   - the row count
   - counts of the `status`, `category` and `city` values
   - sum, min and max of `total` and `price`
   - the first 10 rows with their key fields only (`id`, `name`, `email`, `city`, `customer_id`, `date`, `status`, `total`, `category`, `price`)
   - line items for the first 2 rows
   - an `id:name` list of every row when there are more than 10 rows
   - a hint: `More detail: expand(ref_id='ref_N', fields=[...], contains='...')`
3. Only that summary is appended as the tool message, and it is never edited afterwards.

## 3. Why the prompt cache stays warm

Providers cache the start of a prompt that matches an earlier request. Under `relay_append`:

```
call 1: [sys][user]
call 2: [sys][user][asst][summary1]
call 3: [sys][user][asst][summary1][asst][summary2]
```

Each prompt starts with the full previous prompt, so only the newly added messages are uncached.

| Policy | Earlier tool messages | Cache effect |
|---|---|---|
| `full` | raw JSON, never edited | cache hits, but the prompt is large |
| `truncate` | all but the last 2 replaced with `[output omitted…]` | prompt is smaller, but every edit breaks the cache from that point on |
| `relay_rewrite` | raw JSON first, swapped for the summary one call later | same summaries as ours, but the swap breaks the cache. This is the control. |
| `relay_append` | summary from the start, never edited | prompt is small and the cache hits |

## 4. Retrieval: the `expand` tool

When the summary is not enough, the model calls `expand` (defined in [`tools.py`](../tools.py), implemented in `Policy.expand`):

```
expand(ref_id, fields=None, contains=None, limit=20)
```

1. Look up `refs[ref_id]`. An unknown id returns `{"error": "unknown ref ..."}`.
2. `contains`: keep only rows whose JSON text includes this value, ignoring case.
3. `fields`: keep only these keys in each row.
4. `limit`: return at most this many rows, clamped to 1 to 100.
5. Return `{ref_id, matched, rows}`. This result is appended in full and never edited.

This is an exact lookup by ref id plus a substring filter. There are no embeddings and no vector search: the model reads the summary, decides what it is missing, and asks for those rows by ref id. The `expands` count in the results shows how often the summary was not enough.

## 5. Several prompts in the live UI: nothing carries over

In the live UI ([`live.html`](../live.html) and [`live_server.py`](../live_server.py)), each prompt is a separate run:

- The browser sends only the new prompt text, not the earlier conversation.
- The server creates a **new policy object** for each run. Its `refs` dict is empty and numbering restarts at `ref_1`, so a ref id from an earlier prompt returns `unknown ref`.
- The server starts a **new `history`**, holding only the system message and the new question.
- The server puts a **new random `run_tag`** at the start of the system prompt. The very first characters change, so no part of the prompt is cached from earlier prompts.

So by the 6th or 7th prompt, the model knows nothing about prompts 1 to 5. Context, refs and cache reuse all exist only inside a single prompt's agent loop. This matches the evaluation, where each task is independent. A chat-style mode would need a server-side session that keeps `history`, the policy (with its `refs`) and one fixed `run_tag` per session, and appends each new user message.
