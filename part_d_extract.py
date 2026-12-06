"""Part D task 3: validated structured extraction with Pydantic, retry-with-feedback and graceful failure."""
import json
from collections import Counter
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import STATS, call_llm, reset_stats

ROLE = {"system": "system", "human": "user", "ai": "assistant"}
MAX_RETRIES = 2


class TicketRecord(BaseModel):
    """Structured fields extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demo_pydantic():
    """Show how Pydantic coerces a numeric string and rejects out-of-range or out-of-list values."""
    base = {"subscriber_id": "TP00001", "category": "billing", "urgency": 3, "wants_refund": True}
    ok = TicketRecord.model_validate({**base, "urgency": "3"})
    print("urgency '3' ->", repr(ok.urgency), type(ok.urgency).__name__)
    for label, bad in [("urgency=9", {**base, "urgency": 9}), ("category='refund'", {**base, "category": "refund"})]:
        try:
            TicketRecord.model_validate(bad)
        except ValidationError as e:
            err = e.errors()[0]
            print(f"{label} -> ValidationError: field {err['loc'][0]!r}, error type {err['type']!r}: {err['msg']}")


parser = PydanticOutputParser(pydantic_object=TicketRecord)
SYSTEM = ("TICKET EXTRACTOR. You extract structured data from a customer support ticket. "
          "Reply with one JSON object only, no other text. Use null when a field is not in the ticket. "
          "{format_instructions}")
prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{ticket}")]).partial(
    format_instructions=parser.get_format_instructions())
LAST = {"reply": None}


def llm_step(prompt_value):
    """Convert the LangChain prompt value to chat messages, call the model and keep the raw reply."""
    messages = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    LAST["reply"] = call_llm(messages)
    return LAST["reply"]


chain = prompt | llm_step | parser          # prompt -> my function -> Pydantic parser

def extract(ticket_text):
    """Extract a TicketRecord, retrying up to 2 times with the bad reply and a VALIDATION ERROR message.

    Returns (record or None, attempts, first_failure_kind or None). Never raises on a parse failure.
    """
    messages = [{"role": ROLE[m.type], "content": m.content} for m in prompt.invoke({"ticket": ticket_text}).to_messages()]
    first_failure = None
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            if attempt == 1:
                return chain.invoke({"ticket": ticket_text}), attempt, first_failure
            LAST["reply"] = call_llm(messages)
            return parser.parse(LAST["reply"]), attempt, first_failure
        except (OutputParserException, ValidationError) as e:
            reply = LAST["reply"]
            if attempt == 1:
                first_failure = classify_failure(reply)
            if attempt > MAX_RETRIES:
                return None, attempt, first_failure
            messages = messages + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": f"VALIDATION ERROR: {e}. Reply again with one corrected JSON object only."}]


def classify_failure(reply):
    """Label why a first reply failed: unreadable ticket, chatty non-JSON, or JSON that breaks the schema."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        return "not_json:unreadable_ticket" if reply.startswith("I am unable") else "not_json:chatty_prose"
    if data.get("urgency") not in (1, 2, 3, 4, 5):
        return "schema:urgency_out_of_range"
    return "schema:category_not_allowed"


if __name__ == "__main__":
    demo_pydantic()
    tickets = pd.read_csv("data/raw/tickets.csv")
    mock_llm.reset()
    reset_stats()
    rows, kinds, status_counts, valid_records = [], Counter(), Counter(), []
    for _, t in tickets.iterrows():
        rec, attempts, first_failure = extract(t["text"])
        if first_failure:
            kinds[first_failure] += 1
        if rec is None:
            status, attempts_out = "manual_review", attempts
        else:
            status, attempts_out = "valid", attempts
            valid_records.append(rec)
        status_counts[(status, attempts_out)] += 1
        rows.append({"ticket_id": t["ticket_id"], "status": status, "attempts": attempts_out,
                     "record": json.loads(rec.model_dump_json()) if rec else None})
    with open("outputs/ticket_extractions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("\noutcomes (status, attempts):", dict(status_counts))
    print("first-attempt failures:", sum(kinds.values()), dict(kinds))
    print("rate-limited responses recovered:", STATS["rate_limited_recovered"])
    print("valid records:", len(valid_records), "| wants_refund true:", sum(r.wants_refund for r in valid_records),
          "| null subscriber_id:", sum(r.subscriber_id is None for r in valid_records))
