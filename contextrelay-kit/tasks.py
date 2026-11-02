"""Generate tasks whose answers are computed by SQL, never by a model."""
import json
import random
import re
import sqlite3

MONTHS = ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]
MONTH_NAME = {"2026-01": "January", "2026-02": "February", "2026-03": "March",
              "2026-04": "April", "2026-05": "May", "2026-06": "June"}


def q(con, sql, args=()):
    return con.execute(sql, args).fetchall()


def most_pending(con, rng):
    names = [r[0] for r in q(con, "SELECT name FROM customers")]
    a, b, c = rng.sample(names, 3)
    counts = {n: q(con, """SELECT COUNT(*) FROM orders o JOIN customers c ON c.id=o.customer_id
                           WHERE c.name=? AND o.status='pending'""", (n,))[0][0] for n in (a, b, c)}
    top = sorted(counts.values(), reverse=True)
    if top[0] == top[1]:
        return None
    return {"question": f"Among {a}, {b} and {c}, who has the most pending orders? Answer with their full name only.",
            "answer": max(counts, key=counts.get), "kind": "name", "candidates": [a, b, c]}


def spend_compare(con, rng):
    names = [r[0] for r in q(con, "SELECT name FROM customers")]
    a, b = rng.sample(names, 2)
    m = rng.choice(MONTHS)
    spend = {n: q(con, """SELECT COALESCE(SUM(total),0) FROM orders o JOIN customers c ON c.id=o.customer_id
                          WHERE c.name=? AND o.status='delivered' AND o.date LIKE ?""", (n, m + "%"))[0][0]
             for n in (a, b)}
    if abs(spend[a] - spend[b]) < 5:
        return None
    return {"question": (f"Between {a} and {b}, who spent more in total on delivered orders in "
                         f"{MONTH_NAME[m]} 2026? Answer with their full name only."),
            "answer": max(spend, key=spend.get), "kind": "name", "candidates": [a, b]}


def cheaper_in_category(con, rng):
    name = rng.choice([r[0] for r in q(con, "SELECT name FROM customers")])
    orders = q(con, """SELECT o.id, o.date FROM orders o JOIN customers c ON c.id=o.customer_id
                       WHERE c.name=? ORDER BY o.date DESC, o.id DESC""", (name,))
    if len(orders) < 2 or orders[0][1] == orders[1][1]:
        return None
    items = q(con, """SELECT p.category, i.unit_price FROM order_items i JOIN products p ON p.id=i.product_id
                      WHERE i.order_id=? ORDER BY i.unit_price DESC""", (orders[0][0],))
    if len(items) > 1 and items[0][1] == items[1][1]:
        return None
    cat, price = items[0]
    n = q(con, "SELECT COUNT(*) FROM products WHERE category=? AND price < ?", (cat, price))[0][0]
    return {"question": (f"Look at {name}'s most recent order and take its most expensive item by unit price. "
                         f"How many products in that item's category cost less than that item? Answer with a number only."),
            "answer": str(n), "kind": "number", "candidates": []}


def busiest_in_city(con, rng):
    city = rng.choice([r[0] for r in q(con, "SELECT DISTINCT city FROM customers")])
    letter = rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    people = q(con, "SELECT id, name, email FROM customers WHERE city=? AND name LIKE ?", (city, letter + "%"))
    if not 2 <= len(people) <= 4:
        return None
    m = rng.choice(MONTHS)
    counts = {(n, e): q(con, "SELECT COUNT(*) FROM orders WHERE customer_id=? AND date LIKE ?", (i, m + "%"))[0][0]
              for i, n, e in people}
    top = sorted(counts.values(), reverse=True)
    if top[0] == top[1]:
        return None
    best = max(counts, key=counts.get)
    return {"question": (f"Of the customers in {city} whose first name starts with '{letter}', which one placed the most "
                         f"orders in {MONTH_NAME[m]} 2026? Answer with their email address only."),
            "answer": best[1], "kind": "email", "candidates": [e for (_, e) in counts]}


TEMPLATES = [most_pending, spend_compare, cheaper_in_category, busiest_in_city]


def make_tasks(db="shop.db", per_template=10, seed=11):
    con, rng, tasks, seen = sqlite3.connect(db), random.Random(seed), [], set()
    for tmpl in TEMPLATES:
        made = 0
        while made < per_template:
            t = tmpl(con, rng)
            if t and t["question"] not in seen:        # every task appears once
                seen.add(t["question"])
                t["id"] = f"{tmpl.__name__}-{made}"
                tasks.append(t)
                made += 1
    return tasks


def norm(s):
    return re.sub(r"[^a-z0-9@.\s]", "", str(s).lower()).strip().rstrip(".")


def check(task, answer):
    pred, gold = norm(answer), norm(task["answer"])
    if task["kind"] == "number":
        nums = re.findall(r"-?\d+", pred)
        return len(nums) == 1 and nums[0] == gold
    if pred == gold:
        return True
    others = [norm(c) for c in task["candidates"] if norm(c) != gold]
    return gold in pred and not any(o in pred for o in others)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-template", type=int, default=25, help="test tasks per template (4 templates)")
    ap.add_argument("--dev-per-template", type=int, default=5, help="dev tasks per template, for tuning only")
    args = ap.parse_args()
    # the original 40 (seed 11, 10 per template) stay exactly as they were, so task ids in the
    # guide and the Proof by Example doc still match; extra test tasks come from their own seed
    base = make_tasks(per_template=min(10, args.per_template), seed=11)
    seen = {t["question"] for t in base}
    test = []
    if args.per_template > 10:
        extra = [t for t in make_tasks(per_template=args.per_template * 2, seed=12) if t["question"] not in seen]
        for tmpl in TEMPLATES:
            mine = [t for t in base if t["id"].rsplit("-", 1)[0] == tmpl.__name__]
            more = [t for t in extra if t["id"].rsplit("-", 1)[0] == tmpl.__name__][:args.per_template - len(mine)]
            test += mine + [dict(t, id=f"{tmpl.__name__}-{len(mine) + i}") for i, t in enumerate(more)]
    else:
        test = base
    seen = {t["question"] for t in test}
    # dev set: different seed, and any question that also appears in the test set is dropped
    dev = [t for t in make_tasks(per_template=args.dev_per_template * 3, seed=97) if t["question"] not in seen]
    by_tmpl = {}
    for t in dev:
        by_tmpl.setdefault(t["id"].rsplit("-", 1)[0], []).append(t)
    dev = [dict(t, id=f"dev-{t['id']}") for ts in by_tmpl.values() for t in ts[:args.dev_per_template]]
    json.dump(test, open("tasks.json", "w"), indent=1)
    json.dump(dev, open("tasks_dev.json", "w"), indent=1)
    print(len(test), "held-out test tasks -> tasks.json (report these only)")
    print(len(dev), "dev tasks -> tasks_dev.json (tune prompts and the summarizer on these only)")
    for t in test[::args.per_template]:
        print("-", t["question"], "->", t["answer"])
