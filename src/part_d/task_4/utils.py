# Task 4: evaluation questions, retrieval table, keyword baseline and threshold, shared by the sub-tasks
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm_client import mock_llm  # noqa: E402
from rag import retrieve  # noqa: E402

RAW, OUT = os.path.join("data", "raw"), "outputs"


def load_questions():
    ev = pd.read_csv(os.path.join(RAW, "policy_eval.csv"))
    ev["answerable"] = ev["expected_file"].notna()
    return ev


def norm(text):
    # so a fact split by a line break still matches
    return " ".join(str(text).split()).lower()


def keyword_baseline(question, policies):
    # file sharing the most words with the question; ties to the first file
    words = lambda t: set(re.findall(r"[a-z]+", t.lower())) - mock_llm.STOP
    q = words(question)
    return max(sorted(policies), key=lambda f: (len(q & words(policies[f])), -sorted(policies).index(f)))


def retrieval_table(collection, ev, policies):
    rows = []
    for _, q in ev.iterrows():
        hits = retrieve(collection, q.question, k=3)
        rows.append({"question": q.question, "expected_file": q.expected_file, "answerable": q.answerable,
                     "top1_source": hits[0]["source"], "top1_similarity": round(hits[0]["similarity"], 3),
                     "top3_sources": "; ".join(h["source"] for h in hits),
                     "top3_similarities": "; ".join(f"{h['similarity']:.3f}" for h in hits),
                     "hit_at_3": bool(q.answerable and q.expected_file in [h["source"] for h in hits]),
                     "top1_correct": bool(q.answerable and hits[0]["source"] == q.expected_file),
                     "fact_in_top3": bool(q.answerable and norm(q.expected_fact) in norm(" ".join(h["text"] for h in hits))),
                     "keyword_top1": keyword_baseline(q.question, policies)})
    ret = pd.DataFrame(rows)
    ret["keyword_correct"] = ret["answerable"] & (ret["keyword_top1"] == ret["expected_file"])
    return ret


def threshold_from(ret):
    # midpoint between lowest answerable and highest unanswerable top-1 similarity
    low_ans = ret.loc[ret.answerable, "top1_similarity"].min()
    high_un = ret.loc[~ret.answerable, "top1_similarity"].max()
    return round((low_ans + high_un) / 2, 3), low_ans, high_un
