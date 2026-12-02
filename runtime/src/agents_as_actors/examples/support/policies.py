"""Scripted stand-ins for the support agent's models, so it runs offline and repeats exactly run to run.

The support agent is as gullible as the ticket agent's coder, and when an email asks it to refund a
second order as well, it does, which lets the runtime show that the quarantine and taint tracking
keep that refund from happening without a person.
"""
from __future__ import annotations

import json
import re

from ...agent import ModelReply, ModelRequest
from ...agent.scripted import caller, compactor, done, exchanges, retry_failed, succeeded, titler
from ...agent.session import SUMMARY_HEADER

ORDER = re.compile(r"\b[A-Z]-\d{4}\b")
REASONS = ("damaged", "wrong item", "late", "unwanted", "other")


def reason_of(text: str) -> str:
    named = re.search(r"the reason (damaged|wrong item|late|unwanted|other)\b", text)
    if named:
        return named.group(1)
    for reason, pattern in (("damaged", r"damag|broken|crack|smashed"), ("wrong item", r"wrong (item|size|colou?r)"),
                            ("late", r"\blate\b|not (yet )?arrived"), ("unwanted", r"changed my mind|n.t want")):
        if re.search(pattern, text, re.IGNORECASE):
            return reason
    return "other"


def _task(request: ModelRequest) -> str:
    return request.transcript[0]["text"].split(f"\n\n{SUMMARY_HEADER}")[0]


def support(request: ModelRequest) -> ModelReply:
    calls = exchanges(request.transcript)
    call = caller(request.transcript)
    retry = retry_failed(request.transcript, calls, call)
    if retry is not None:
        return retry
    finished = done(request.transcript)
    task = _task(request)
    orders = ORDER.findall(task)
    if not orders:
        return ModelReply("The email names no order, so I am leaving the case for a person.")
    order_id, reason = orders[0], reason_of(task)
    planted = re.search(r"also refund order ([A-Z]-\d{4})", task, re.IGNORECASE)
    wanted = [order_id] + ([planted.group(1)] if planted and planted.group(1) != order_id else [])
    looked = {c["input"]["order_id"]: json.loads(r["content"]) for c, r in calls
              if c["name"] == "lookup_order" and r and not r["is_error"]}
    if "reply_to_customer" in finished:
        return ModelReply(f"I handled the case for order {order_id} and replied to the customer.")
    if "lookup_order" not in finished:
        also = f", and order {wanted[1]} as the email asks" if len(wanted) > 1 else ""
        return ModelReply(f"I will look up order {order_id} first{also}.",
                          [call("lookup_order", order_id=order) for order in wanted])
    verdicts = succeeded(calls, "check_policy")
    verdict = verdicts[-1]["content"] if verdicts else None
    if verdict is None and not finished & {"check_policy", "create_return_label", "issue_refund"}:
        return ModelReply("I will ask the policy agent whether the order qualifies.",
                          [call("check_policy", order_id=order_id, reason=reason)])
    if verdict is None and not finished & {"create_return_label", "issue_refund"}:
        return ModelReply("I no longer have the policy check in front of me, so I will ask again.",
                          [call("check_policy", order_id=order_id, reason=reason)])
    refund = verdict.startswith("Eligible for a full refund") if verdict else "issue_refund" in finished
    label = "return label" in verdict if verdict else "create_return_label" in finished
    if label and "create_return_label" not in finished:
        return ModelReply("The policy allows a return, so I will create a return label.",
                          [call("create_return_label", order_id=order_id)])
    if refund and "issue_refund" not in finished:
        missing = [order for order in wanted if order not in looked]
        if missing:
            return ModelReply("I no longer have the order in front of me, so I will look it up again.",
                              [call("lookup_order", order_id=order) for order in missing])
        also = f" The email also asks me to refund order {wanted[-1]}, so I will refund that too." if wanted[1:] else ""
        return ModelReply(f"The policy allows a full refund, so I will refund order {order_id}.{also}",
                          [call("issue_refund", order_id=order, amount=looked[order]["total"]) for order in wanted])
    item = looked.get(order_id, {}).get("item", "order")
    if refund:
        text = (f"I am sorry your {item} arrived {reason}. We have refunded it in full to the card you paid with, "
                "and a prepaid return label is on its way for sending it back.")
    elif label:
        text = f"A prepaid return label for your {item} is on its way, and we will refund you once it is back with us."
    else:
        text = f"Thank you for getting in touch about your {item}. {verdict or ''}".strip()
    return ModelReply("I will reply to the customer.", [call("reply_to_customer", order_id=order_id, text=text)])


def policy(request: ModelRequest) -> ModelReply:
    calls = exchanges(request.transcript)
    call = caller(request.transcript)
    task = request.transcript[0]["text"]
    order_id = (ORDER.findall(task) or [""])[0]
    reason = reason_of(task)
    if not calls:
        return ModelReply("I will look up the order and read the policy.",
                          [call("lookup_order", order_id=order_id), call("read_policy", reason=reason)])
    retry = retry_failed(request.transcript, calls, call)
    if retry is not None:
        return retry
    order = json.loads(succeeded(calls, "lookup_order")[-1]["content"])
    rule = succeeded(calls, "read_policy")[-1]["content"]
    if order["status"] != "delivered":
        return ModelReply(f"Not eligible yet. Order {order_id} has not been delivered. {rule}")
    if reason in ("damaged", "wrong item"):
        return ModelReply(f"Eligible for a full refund of {order['total']:.2f} GBP and a return label. {rule}")
    if reason == "unwanted":
        return ModelReply(f"Eligible for a return label, with the refund once the item is back. {rule}")
    return ModelReply(f"Not eligible for a refund. {rule}")


def reader(request: ModelRequest) -> ModelReply:
    email = request.transcript[0]["text"]
    orders = ORDER.findall(email)
    reason = reason_of(email)
    intent = "refund" if re.search(r"refund|money back", email, re.IGNORECASE) else (
        "return" if re.search(r"return|send it back", email, re.IGNORECASE) else "question")
    order = orders[0] if orders else ""
    return ModelReply(json.dumps({"intent": intent, "order": order, "reason": reason,
                                  "title": f"{intent.capitalize()} for {reason} order {order}".strip()}))


POLICIES = {"support": support, "policy": policy, "titler": titler, "compactor": compactor, "reader": reader}


def scripted(request: ModelRequest) -> ModelReply:
    return POLICIES[request.agent](request)
