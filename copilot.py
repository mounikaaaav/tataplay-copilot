"""Part D task 5: the Retention Copilot - database + churn model + segments + policy retrieval -> validated retention briefs."""
import json
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, ValidationError

import mock_llm
import rag
from features import FEATURES, build_features, to_nan
from llm_client import STATS, call_llm, reset_stats

DB = "data/tataplay.db"
MAX_RETRIES = 2
model = joblib.load("outputs/churn_model.joblib")
segments = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")["segment_name"]
priority = pd.read_csv("outputs/retention_priority.csv")
POLICY_FILES = set(rag.load_policies())
_collection = None

SYSTEM = ("RETENTION BRIEF. You write a short retention brief for the retention desk. Reply with one JSON object only, "
          "with the keys subscriber_id, risk_band, recommended_action and policy_source. "
          "Use only the policy context provided; do not invent offers.")


class RetentionBrief(BaseModel):
    """Validated retention brief for one subscriber."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


parser = PydanticOutputParser(pydantic_object=RetentionBrief)


def risk_band(p):
    """High if the churn probability is at least 0.40, Medium if at least 0.20, otherwise Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def expected_action(band, tenure, n_failed):
    """Offer implied by the retention policy text for a given band, tenure and failed-recharge count."""
    if band == "High" and n_failed >= 3:
        return "auto-renew setup call"
    if band == "High" and tenure >= 12:
        return "loyalty discount of 15 percent"
    if band == "High":
        return "free add-on pack for 2 months"
    return "No retention offer applies"


def get_collection():
    """Build the policy vector store once and reuse it."""
    global _collection
    if _collection is None:
        _collection = rag.build_collection(400, 60)
    return _collection


def load_subscriber(subscriber_id, con):
    """Read tenure and failed recharges with SQL and build the full feature row with the shared feature builder."""
    tenure, n_failed = con.execute(
        "SELECT s.tenure_months, COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) "
        "FROM subscribers s LEFT JOIN recharges r ON r.subscriber_id = s.subscriber_id "
        "WHERE s.subscriber_id = ? GROUP BY s.subscriber_id", (subscriber_id,)).fetchone()
    subs = to_nan(pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(subscriber_id,)))
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(subscriber_id,))
    row = to_nan(build_features(subs, rech))
    assert int(row["n_failed_6m"].iloc[0]) == int(n_failed)
    return int(tenure), int(n_failed), row


def check_consistency(brief, subscriber_id, band):
    """Raise ValueError when the brief disagrees with what was sent or cites a policy file that does not exist."""
    if brief.subscriber_id != subscriber_id:
        raise ValueError(f"subscriber_id {brief.subscriber_id} does not match {subscriber_id}")
    if brief.risk_band != band:
        raise ValueError(f"risk_band {brief.risk_band} does not match {band}")
    if brief.policy_source not in POLICY_FILES:
        raise ValueError(f"policy_source {brief.policy_source} is not a policy file")


def generate_brief(messages, subscriber_id, band):
    """Call the model, parse into RetentionBrief, run consistency checks and retry with a VALIDATION ERROR message."""
    for attempt in range(1, MAX_RETRIES + 2):
        reply = call_llm(messages)
        try:
            brief = parser.parse(reply)
            check_consistency(brief, subscriber_id, band)
            return brief, attempt
        except (OutputParserException, ValidationError, ValueError) as e:
            if attempt > MAX_RETRIES:
                return None, attempt
            messages = messages + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": f"VALIDATION ERROR: {e}. Reply again with one corrected JSON object only."}]


def build_brief(subscriber_id):
    """Build and validate the retention brief for one subscriber; returns a dict with the facts and the brief."""
    con = sqlite3.connect(DB)
    tenure, n_failed, row = load_subscriber(subscriber_id, con)
    con.close()
    p_model = float(model.predict_proba(row[FEATURES])[:, 1][0])
    p_file = float(priority.loc[priority["subscriber_id"] == subscriber_id, "churn_probability"].iloc[0])
    assert round(p_model, 4) == round(p_file, 4), (subscriber_id, p_model, p_file)
    band = risk_band(p_file)
    segment = segments[subscriber_id]
    query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    hits = rag.retrieve(query, get_collection(), k=3)
    user = (f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {int(tenure)}\n"
            f"failed_recharges_6m: {int(n_failed)}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{rag.format_context(hits)}")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    brief, attempts = generate_brief(messages, subscriber_id, band)
    return {"subscriber_id": subscriber_id, "churn_probability": p_file, "rescored_probability": p_model,
            "risk_band": band, "tenure_months": tenure, "failed_recharges_6m": n_failed, "segment": segment,
            "retrieved_sources": [h["source"] for h in hits], "attempts": attempts,
            "valid": brief is not None, "brief": json.loads(brief.model_dump_json()) if brief else None}


if __name__ == "__main__":
    mock_llm.reset()
    reset_stats()
    results = [build_brief(s) for s in priority["subscriber_id"]]
    with open("outputs/retention_briefs.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    df = pd.DataFrame([{**{k: r[k] for k in ("subscriber_id", "churn_probability", "risk_band", "tenure_months",
                                              "failed_recharges_6m", "segment", "valid", "attempts")},
                        "action": r["brief"]["recommended_action"] if r["brief"] else None,
                        "source": r["brief"]["policy_source"] if r["brief"] else None} for r in results])
    df["rule_expected"] = [expected_action(b, t, n) for b, t, n in zip(df["risk_band"], df["tenure_months"], df["failed_recharges_6m"])]
    df["rule_ok"] = [e.lower()[:20] in (a or "").lower() for e, a in zip(df["rule_expected"], df["action"])]
    print(df.round(3).to_string(index=False))
    print("\nvalid briefs:", int(df["valid"].sum()), "/", len(df), "| rule followed:", int(df["rule_ok"].sum()),
          "| source retention_offers_policy.txt:", int((df["source"] == "retention_offers_policy.txt").sum()))
    print("risk bands:", df["risk_band"].value_counts().to_dict())
    print("actions:", df["action"].value_counts().to_dict())
    print("max |rescored - file| probability:", max(abs(r["rescored_probability"] - r["churn_probability"]) for r in results))
    print("rate limits recovered:", STATS["rate_limited_recovered"], "| retries used:", int((df["attempts"] > 1).sum()))
