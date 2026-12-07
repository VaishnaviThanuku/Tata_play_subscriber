# Task 3: validated structured extraction with retry and manual-review fallback
import json
import os
import sys
from typing import Literal, Optional

import pandas as pd
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chains import llm_step, parse_with_retry
from llm_client import STATS, mock_llm, reset_stats

RAW, OUT = os.path.join("data", "raw"), "outputs"


class TicketRecord(BaseModel):
    # the docstring is the schema description in the prompt
    """The fields extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def pydantic_demo():
    # what Pydantic converts and what it rejects
    base = {"subscriber_id": "TP00001", "category": "billing", "wants_refund": False}
    rows = []
    for label, data in [('urgency="3" (a string)', {**base, "urgency": "3"}),
                        ("urgency=9", {**base, "urgency": 9}),
                        ('category="refund"', {**base, "urgency": 3, "category": "refund"})]:
        try:
            rec = TicketRecord(**data)
            rows.append({"input": label, "result": f"accepted: urgency={rec.urgency!r} ({type(rec.urgency).__name__})",
                         "field": "", "error_type": ""})
        except ValidationError as err:
            e = err.errors()[0]
            rows.append({"input": label, "result": "ValidationError", "field": ".".join(map(str, e["loc"])),
                         "error_type": e["type"]})
    return pd.DataFrame(rows)


def failure_kind(reply, ticket):
    if ticket.strip() == "...":
        return "not valid JSON: unreadable ticket"
    try:
        data = json.loads(reply)
    except (TypeError, ValueError):
        return "not valid JSON: wrapped in chatty prose"
    try:
        TicketRecord(**data)
    except ValidationError as err:
        e = err.errors()[0]
        return f"valid JSON, breaks schema: {e['loc'][0]} = {e.get('input')!r}"
    return "other"


def main():
    os.makedirs(OUT, exist_ok=True)
    print("== Pydantic on three hand-made inputs ==")
    print(pydantic_demo().to_string(index=False))

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. You read one customer support ticket for a satellite TV provider and extract "
                   "its fields as JSON.\n{format_instructions}"),
        ("human", "{ticket}"),
    ]).partial(format_instructions=parser.get_format_instructions())
    chain = prompt | llm_step | parser

    tickets = pd.read_csv(os.path.join(RAW, "tickets.csv"))
    mock_llm.reset()
    reset_stats()
    lines, failures = [], []
    for _, t in tickets.iterrows():
        record, attempts, fails = parse_with_retry(chain, prompt, {"ticket": t.text}, parser.parse, max_retries=2)
        status = "valid" if record is not None else "manual_review"
        lines.append({"ticket_id": t.ticket_id, "status": status, "attempts": attempts,
                      "record": json.loads(record.model_dump_json()) if record is not None else None})
        if fails:
            failures.append({"ticket_id": t.ticket_id, "kind": failure_kind(fails[0][0], t.text),
                             "first_reply": fails[0][0], "final_status": status, "attempts": attempts})

    with open(os.path.join(OUT, "ticket_extractions.jsonl"), "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    failures = pd.DataFrame(failures)
    failures.to_csv(os.path.join(OUT, "extraction_failures.csv"), index=False)

    res = pd.DataFrame(lines)
    outcome = res.groupby(["status", "attempts"]).size()
    valid = [l["record"] for l in lines if l["record"] is not None]
    print(f"\n== Extraction of {len(res)} tickets ==")
    print("outcomes (status, attempts):", outcome.to_dict())
    print(f"first-attempt failures: {len(failures)}")
    print(failures["kind"].value_counts().to_string())
    print(f"rate-limited responses recovered: {STATS['recovered']} (posts {STATS['posts']})")
    print(f"valid records: {len(valid)}; wants_refund true: {sum(r['wants_refund'] for r in valid)}; "
          f"subscriber_id null: {sum(r['subscriber_id'] is None for r in valid)}")
    print("manual_review tickets:", res.loc[res.status == "manual_review", "ticket_id"].tolist())


if __name__ == "__main__":
    main()
