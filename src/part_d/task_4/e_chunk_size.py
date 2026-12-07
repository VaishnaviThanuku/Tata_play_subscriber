# Task 4(e): chunk size 400/60 versus 200/30
import os

import pandas as pd

from utils import OUT, load_questions, norm, retrieval_table, threshold_from
from llm_client import mock_llm, reset_stats
from rag import answer, build_collection, load_policies


def main():
    os.makedirs(OUT, exist_ok=True)
    ev = load_questions()
    base = build_collection(400, 60)
    threshold, _, _ = threshold_from(retrieval_table(base, ev, load_policies()))

    sizes = []
    for size, overlap in [(400, 60), (200, 30)]:
        col = base if size == 400 else build_collection(size, overlap)
        mock_llm.reset()
        reset_stats()
        fact_top3 = fact_answer = 0
        detail = []
        for _, q in ev[ev.answerable].iterrows():
            reply, _, hits = answer(col, q.question, threshold)
            in_top3 = norm(q.expected_fact) in norm(" ".join(h["text"] for h in hits))
            in_answer = norm(q.expected_fact) in norm(reply)
            fact_top3 += in_top3
            fact_answer += in_answer
            detail.append((q.question, round(hits[0]["similarity"], 3), in_top3, in_answer, norm(reply)[:90]))
        sizes.append({"size": size, "overlap": overlap, "chunks": col.count(), "fact_in_top3": fact_top3,
                      "answers_with_fact": fact_answer, "answerable_questions": int(ev.answerable.sum())})
        if size == 200:
            print("== (e) 200/30 detail: question, top-1 similarity, fact in top 3, fact in answer, answer ==")
            for d in detail:
                print("  ", d)

    sizes = pd.DataFrame(sizes)
    sizes.to_csv(os.path.join(OUT, "rag_chunk_sizes.csv"), index=False)
    print(sizes.to_string(index=False))


if __name__ == "__main__":
    main()
