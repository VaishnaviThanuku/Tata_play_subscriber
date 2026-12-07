# Task 5: the Retention Copilot, build_brief(subscriber_id) returns a validated retention brief
import json
import os
import sqlite3
import sys
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # src/, for features.py
from chains import llm_step, parse_with_retry
from features import FEATURES, SNAPSHOT, add_recharge_features
from llm_client import STATS, mock_llm, reset_stats
from rag import build_collection, format_context, load_policies, retrieve

OUT = "outputs"
DB = os.path.join("data", "tataplay.db")
POLICY_FILES = set(load_policies())
SYSTEM = ("RETENTION BRIEF. You write a retention brief for one subscriber for the retention desk. Reply with one "
          "JSON object only, with the keys subscriber_id, risk_band, recommended_action and policy_source. Use only "
          "the policy context below; policy_source must be the file name of the policy you used.")

_state = {}


class RetentionBrief(BaseModel):
    # the docstring is the schema description in the prompt
    """A validated retention brief."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def risk_band(p):
    return "High" if p >= 0.40 else "Medium" if p >= 0.20 else "Low"


def resources():
    if not _state:
        _state["model"] = joblib.load(os.path.join(OUT, "churn_model.joblib"))
        _state["priority"] = pd.read_csv(os.path.join(OUT, "retention_priority.csv")).set_index("subscriber_id")
        _state["segments"] = pd.read_csv(os.path.join(OUT, "segments.csv")).set_index("subscriber_id")
        _state["collection"] = build_collection(400, 60)
        _state["parser"] = PydanticOutputParser(pydantic_object=RetentionBrief)
        _state["prompt"] = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{user_message}")])
    return _state


def read_subscriber(con, subscriber_id):
    # (i) tenure and failed recharges by SQL, the feature row with Part B's add_recharge_features
    tenure, n_failed_sql = con.execute(
        """SELECT s.tenure_months,
                  COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0)
           FROM subscribers s
           LEFT JOIN recharges r ON r.subscriber_id = s.subscriber_id AND r.recharge_date <= ?
           WHERE s.subscriber_id = ?
           GROUP BY s.subscriber_id, s.tenure_months""", (SNAPSHOT.strftime("%Y-%m-%d"), subscriber_id)).fetchone()
    subs = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(subscriber_id,))
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(subscriber_id,))
    # None from SQLite -> NaN
    with pd.option_context("future.no_silent_downcasting", True):
        subs = subs.replace({None: np.nan}).infer_objects()
    row = add_recharge_features(subs, rech)
    assert len(row) == 1 and int(row["n_failed_6m"].iloc[0]) == n_failed_sql, "SQL and feature counts disagree"
    return int(tenure), int(n_failed_sql), row


def check_brief(text, facts):
    brief = resources()["parser"].parse(text)
    problems = []
    if brief.subscriber_id != facts["subscriber_id"]:
        problems.append(f"subscriber_id must be {facts['subscriber_id']}, got {brief.subscriber_id}")
    if brief.risk_band != facts["risk_band"]:
        problems.append(f"risk_band must be {facts['risk_band']}, got {brief.risk_band}")
    if brief.policy_source not in POLICY_FILES:
        problems.append(f"policy_source must be one of {sorted(POLICY_FILES)}, got {brief.policy_source}")
    if problems:
        raise OutputParserException("; ".join(problems), llm_output=text)
    return brief


def build_brief(subscriber_id):
    r = resources()
    con = sqlite3.connect(DB)
    try:
        tenure, n_failed, row = read_subscriber(con, subscriber_id)
    finally:
        con.close()

    # (ii) file probability must match the saved model's to 4 decimals
    p_file = float(r["priority"].loc[subscriber_id, "churn_probability"])
    p_model = float(r["model"].predict_proba(row[FEATURES])[0, 1])
    assert round(p_file, 4) == round(p_model, 4), f"{subscriber_id}: file {p_file} vs model {p_model}"
    band = risk_band(p_file)

    # (iii) segment, (iv) policy chunks
    segment = r["segments"].loc[subscriber_id, "segment_name"]
    query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    hits = retrieve(r["collection"], query, k=3)

    # (v) the message
    facts = {"subscriber_id": subscriber_id, "risk_band": band, "tenure_months": int(tenure),
             "failed_recharges_6m": int(n_failed), "segment": segment}
    user = ("FACTS:\n" + "\n".join(f"{k}: {v}" for k, v in facts.items())
            + "\n\nPOLICY CONTEXT:\n" + format_context(hits))

    # (vi) validate and retry like Task 3
    parse = lambda text: check_brief(text, facts)  # noqa: E731
    chain = r["prompt"] | llm_step | parse
    brief, attempts, failures = parse_with_retry(chain, r["prompt"], {"user_message": user}, parse, max_retries=2)
    return {"facts": {**facts, "churn_probability": round(p_file, 4), "rescored_probability": round(p_model, 4),
                      "query": query, "retrieved": [f"{h['source']}#{h['chunk']}" for h in hits]},
            "status": "valid" if brief else "manual_review", "attempts": attempts,
            "errors": [e for _, e in failures],
            "brief": json.loads(brief.model_dump_json()) if brief else None}


def expected_offer(band, tenure, n_failed):
    # the rule from retention_offers_policy.txt, to check every brief
    if band != "High":
        return "No retention offer applies"
    if n_failed >= 3:
        return "auto-renew setup call"
    if tenure >= 12:
        return "loyalty discount of 15 percent"
    return "free add-on pack for 2 months"


def main():
    priority = pd.read_csv(os.path.join(OUT, "retention_priority.csv"))
    mock_llm.reset()
    reset_stats()
    results = [build_brief(sid) for sid in priority["subscriber_id"]]
    with open(os.path.join(OUT, "retention_briefs.jsonl"), "w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res) + "\n")

    rows = []
    for res in results:
        fa, br = res["facts"], res["brief"] or {}
        rule = expected_offer(fa["risk_band"], fa["tenure_months"], fa["failed_recharges_6m"])
        rows.append({"subscriber_id": fa["subscriber_id"], "p": fa["churn_probability"], "risk_band": fa["risk_band"],
                     "tenure": fa["tenure_months"], "failed": fa["failed_recharges_6m"], "segment": fa["segment"],
                     "status": res["status"], "attempts": res["attempts"],
                     "recommended_action": br.get("recommended_action"), "policy_source": br.get("policy_source"),
                     "rule_expects": rule,
                     "follows_rule": bool(br) and rule in br["recommended_action"]
                                     and br["policy_source"] == "retention_offers_policy.txt"})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(table.drop(columns=["segment"]).to_string(index=False))
    print(f"\nvalid briefs: {(table.status == 'valid').sum()} of {len(table)}; follow the rule: {table.follows_rule.sum()}")
    print("per risk_band:", table.risk_band.value_counts().to_dict())
    print("per recommended action:", table.recommended_action.value_counts().to_dict())
    print(f"rate limits recovered: {STATS['recovered']}; posts {STATS['posts']}")
    assert table.follows_rule.all() and (table.status == "valid").all()


if __name__ == "__main__":
    main()
