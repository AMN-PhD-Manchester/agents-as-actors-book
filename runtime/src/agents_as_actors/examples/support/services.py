"""The shop's systems that the support agent reads and changes, which outlive the agent process.

The order book is read-only for the agent. Payments deduplicate refunds by idempotency key, as
payment APIs do, and the warehouse deduplicates return labels by key as well. The warehouse can void
a label later, so a label is compensable and a refund is not. The mailer accepts duplicates, like most mail APIs, so the
runtime has to make sure a customer gets one reply.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from ...agent import ToolError
from ..stored import StoredService

ORDERS = {
    "A-1042": {"customer": "ada@example.com", "item": "kettle", "total": 49.0, "status": "delivered"},
    "A-1043": {"customer": "grace@example.com", "item": "toaster", "total": 89.0, "status": "delivered"},
    "A-1044": {"customer": "ada@example.com", "item": "teapot", "total": 25.0, "status": "in transit"},
}


def _case(key: str) -> str:
    return key.split("/")[0]


class Orders(StoredService):
    def __init__(self, path: Path):
        super().__init__(path, {"orders": ORDERS})
        self._save()

    def get(self, order_id: str) -> dict | None:
        return self.state["orders"].get(order_id)


class Payments(StoredService):
    def __init__(self, path: Path, orders: Orders):
        super().__init__(path, {"refunds": {}})
        self.orders = orders

    async def refund(self, order_id: str, amount: float, key: str) -> str:
        await asyncio.sleep(0.01)
        if key in self.state["refunds"]:
            return self.state["refunds"][key]["result"]
        order = self.orders.get(order_id)
        if order is None:
            raise ToolError(f"there is no order {order_id}")
        if not 0 < amount <= order["total"]:
            raise ToolError(f"a refund of {amount:.2f} is outside the order's total of {order['total']:.2f}")
        result = f"Refunded {amount:.2f} GBP for order {order_id} to the card it was paid with."
        self.state["refunds"][key] = {"case": _case(key), "order": order_id, "amount": amount, "result": result}
        self._save()
        self._acknowledge("the refund")
        return result

    async def find(self, key: str) -> str | None:
        refund = self.state["refunds"].get(key)
        return refund["result"] if refund else None

    def refunds(self, case: str | None = None) -> list[dict]:
        return [r for r in self.state["refunds"].values() if case is None or r["case"] == case]


class Warehouse(StoredService):
    def __init__(self, path: Path, orders: Orders):
        super().__init__(path, {"labels": {}})
        self.orders = orders

    async def create_label(self, order_id: str, key: str) -> str:
        await asyncio.sleep(0.01)
        if key in self.state["labels"]:
            return self.state["labels"][key]["result"]
        if self.orders.get(order_id) is None:
            raise ToolError(f"there is no order {order_id}")
        label = f"RL-{len(self.state['labels']) + 1:04d}"
        result = f"Created return label {label} for order {order_id}, which the warehouse can void."
        self.state["labels"][key] = {"case": _case(key), "order": order_id, "label": label, "result": result}
        self._save()
        self._acknowledge("the return label")
        return result

    async def find(self, key: str) -> str | None:
        label = self.state["labels"].get(key)
        return label["result"] if label else None

    def labels(self, case: str | None = None) -> list[dict]:
        return [label for label in self.state["labels"].values() if case is None or label["case"] == case]


class Mailer(StoredService):
    def __init__(self, path: Path, orders: Orders):
        super().__init__(path, {"sent": []})
        self.orders = orders

    async def send(self, order_id: str, text: str, key: str) -> str:
        await asyncio.sleep(0.01)
        order = self.orders.get(order_id)
        if order is None:
            raise ToolError(f"there is no order {order_id}")
        self.state["sent"].append({"case": _case(key), "to": order["customer"], "text": text, "key": key})
        self._save()
        self._acknowledge("the email")
        return f"Sent the reply to {order['customer']}."

    async def find(self, key: str) -> str | None:
        for mail in self.state["sent"]:
            if mail["key"] == key:
                return f"Sent the reply to {mail['to']}."
        return None

    def sent(self, case: str | None = None) -> list[dict]:
        return [mail for mail in self.state["sent"] if case is None or mail["case"] == case]
