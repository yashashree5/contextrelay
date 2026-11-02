"""Shop tools. They return verbose JSON on purpose, like real APIs do."""
import json
import sqlite3
import threading


class Shop:
    def __init__(self, path="shop.db"):
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.lock = threading.Lock()          # one shared connection, many agent threads

    def _rows(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.con.execute(sql, args).fetchall()]

    def find_customers(self, name=None, city=None):
        sql, args = "SELECT * FROM customers WHERE 1=1", []
        if name:
            sql += " AND name LIKE ?"; args.append(f"%{name}%")
        if city:
            sql += " AND city = ?"; args.append(city)
        return self._rows(sql + " ORDER BY id", args)

    def _items(self, order_id):
        return self._rows("""SELECT p.id AS product_id, p.name, p.category, i.qty, i.unit_price, p.description
                             FROM order_items i JOIN products p ON p.id = i.product_id
                             WHERE i.order_id = ?""", (order_id,))

    def list_orders(self, customer_id, status=None, month=None):
        sql, args = "SELECT * FROM orders WHERE customer_id = ?", [int(customer_id)]
        if status:
            sql += " AND status = ?"; args.append(status)
        if month:
            sql += " AND date LIKE ?"; args.append(f"{month}%")
        orders = self._rows(sql + " ORDER BY date DESC, id DESC", args)
        for o in orders:
            o["items"] = self._items(o["id"])
        return orders

    def get_order(self, order_id):
        rows = self._rows("SELECT * FROM orders WHERE id = ?", (int(order_id),))
        if not rows:
            return {"error": f"no order {order_id}"}
        rows[0]["items"] = self._items(rows[0]["id"])
        return rows[0]

    def search_products(self, query=None, category=None):
        sql, args = "SELECT * FROM products WHERE 1=1", []
        if query:
            sql += " AND name LIKE ?"; args.append(f"%{query}%")
        if category:
            sql += " AND category = ?"; args.append(category)
        return self._rows(sql + " ORDER BY id", args)

    def call(self, name, args):
        fn = {"find_customers": self.find_customers, "list_orders": self.list_orders,
              "get_order": self.get_order, "search_products": self.search_products}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except Exception as e:  # bad arguments from the model: report, don't crash
            return {"error": f"{type(e).__name__}: {e}"}


def _fn(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": list(required)}}}

S = {"type": "string"}
SHOP_TOOLS = [
    _fn("find_customers", "Find customers by (partial) name and/or exact city.", {"name": S, "city": S}),
    _fn("list_orders", "List a customer's orders with line items, newest first. month is YYYY-MM.",
        {"customer_id": {"type": "integer"}, "status": {"type": "string",
         "enum": ["delivered", "shipped", "pending", "cancelled", "returned"]}, "month": S}, ["customer_id"]),
    _fn("get_order", "Get one order with its line items.", {"order_id": {"type": "integer"}}, ["order_id"]),
    _fn("search_products", "Search products by (partial) name and/or category "
        "(kitchen, outdoor, office, home, fitness).", {"query": S, "category": S}),
    _fn("submit_answer", "Submit the final answer. Call this exactly once when done.", {"answer": S}, ["answer"]),
]
FORK_TOOL = _fn("fork", "Answer several independent sub-questions in parallel helper branches. Use it when the same lookup "
                "is needed for several entities (e.g. each customer's delivered spend). Each sub-question must be "
                "self-contained (include ids, status, month). Returns one short answer per sub-question.",
                {"questions": {"type": "array", "items": S}}, ["questions"])
EXPAND_TOOL = _fn("expand", "Get stored rows of an earlier tool result by its ref id. "
                  "Optionally pick fields, and filter to rows whose text contains a value.",
                  {"ref_id": S, "fields": {"type": "array", "items": S}, "contains": S,
                   "limit": {"type": "integer"}}, ["ref_id"])
