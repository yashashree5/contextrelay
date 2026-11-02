"""Build a seeded fake shop database. Same seed -> identical data on every machine."""
import random
import sqlite3

CITIES = ["Austin", "Denver", "Seattle", "Boston", "Miami", "Chicago", "Phoenix", "Portland"]
FIRST = ["Ava", "Liam", "Mia", "Noah", "Zoe", "Ethan", "Lily", "Owen", "Ruby", "Leo",
         "Ivy", "Jack", "Nora", "Ryan", "Elsa", "Kai", "Maya", "Finn", "Lena", "Omar"]
LAST = ["Patel", "Kim", "Garcia", "Chen", "Novak", "Silva", "Okafor", "Berg", "Rossi", "Haddad",
        "Moreau", "Tanaka", "Kowalski", "Reyes", "Nguyen", "Fischer", "Ibrahim", "Larsen", "Costa", "Sato"]
CATEGORIES = {
    "kitchen": ["kettle", "skillet", "knife set", "blender", "cutting board", "coffee grinder"],
    "outdoor": ["tent", "headlamp", "water filter", "trekking poles", "camp stove", "sleeping bag"],
    "office": ["desk lamp", "notebook", "monitor stand", "office chair", "keyboard", "pen set"],
    "home": ["throw blanket", "candle", "vase", "picture frame", "rug", "storage bin"],
    "fitness": ["yoga mat", "dumbbells", "jump rope", "foam roller", "kettlebell", "resistance bands"],
}
ADJ = ["Classic", "Pro", "Compact", "Deluxe", "Eco", "Urban", "Summit", "Nordic", "Studio", "Prime"]
STATUSES = ["delivered", "delivered", "delivered", "shipped", "pending", "cancelled", "returned"]
MONTHS = ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]
FILLER = ("Customer prefers contact by email. Leave packages at the side door if nobody answers. "
          "Loyalty member since signup; eligible for seasonal promotions and free returns within 30 days.")


def build(path="shop.db", seed=7):
    rng = random.Random(seed)
    con = sqlite3.connect(path)
    cur = con.cursor()
    cur.executescript("""
    DROP TABLE IF EXISTS customers; DROP TABLE IF EXISTS products;
    DROP TABLE IF EXISTS orders; DROP TABLE IF EXISTS order_items;
    CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT UNIQUE, email TEXT, city TEXT,
                           address TEXT, joined TEXT, notes TEXT);
    CREATE TABLE products(id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL, description TEXT);
    CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER, date TEXT, status TEXT,
                        total REAL, shipping_address TEXT, note TEXT);
    CREATE TABLE order_items(order_id INTEGER, product_id INTEGER, qty INTEGER, unit_price REAL);
    """)
    names = rng.sample([f"{f} {l}" for f in FIRST for l in LAST], 200)
    for i, name in enumerate(names, start=1):
        city = rng.choice(CITIES)
        email = name.lower().replace(" ", ".") + f"{i}@example.com"
        addr = f"{rng.randint(10, 9999)} {rng.choice(['Oak', 'Pine', 'Maple', 'Cedar', 'Elm'])} St, {city}"
        cur.execute("INSERT INTO customers VALUES (?,?,?,?,?,?,?)",
                    (i, name, email, city, addr, f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}", FILLER))
    pid = 0
    for cat, items in CATEGORIES.items():
        for item in items:
            for adj in rng.sample(ADJ, 10):
                pid += 1
                price = round(rng.uniform(8, 400), 2)
                desc = (f"The {adj} {item} is built for everyday {cat} use, with durable materials, "
                        f"a one-year warranty, and free shipping on orders over $50.")
                cur.execute("INSERT INTO products VALUES (?,?,?,?,?)", (pid, f"{adj} {item.title()}", cat, price, desc))
    products = cur.execute("SELECT id, price FROM products").fetchall()
    for oid in range(1, 2001):
        cid = rng.randint(1, 200)
        addr = cur.execute("SELECT address FROM customers WHERE id=?", (cid,)).fetchone()[0]
        date = f"{rng.choice(MONTHS)}-{rng.randint(1, 28):02d}"
        total = 0.0
        for p_id, price in rng.sample(products, rng.randint(1, 4)):
            qty = rng.randint(1, 3)
            total += qty * price
            cur.execute("INSERT INTO order_items VALUES (?,?,?,?)", (oid, p_id, qty, price))
        cur.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?)",
                    (oid, cid, date, rng.choice(STATUSES), round(total, 2), addr,
                     "Gift wrap not requested. Standard shipping selected at checkout."))
    con.commit()
    return con


if __name__ == "__main__":
    con = build()
    for t in ["customers", "products", "orders", "order_items"]:
        print(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
