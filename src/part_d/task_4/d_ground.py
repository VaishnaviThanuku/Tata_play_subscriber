# Task 4(d): calibrate the threshold, answer grounded and ungrounded
import os

from utils import OUT, load_questions, norm, retrieval_table, threshold_from
from llm_client import mock_llm, reset_stats
from rag import FALLBACK, answer, answer_ungrounded, build_collection, load_policies


def main():
    os.makedirs(OUT, exist_ok=True)
    ev = load_questions()
    col = build_collection(400, 60)
    ret = retrieval_table(col, ev, load_policies())

    threshold, low_ans, high_un = threshold_from(ret)
    print(f"== (d) threshold = midpoint of {low_ans:.3f} and {high_un:.3f} = {threshold:.3f} "
          f"(window {low_ans - high_un:.3f} wide) ==")

    mock_llm.reset()
    reset_stats()
    grounded = [answer(col, q, threshold)[0] for q in ev.question]
    mock_llm.reset()
    reset_stats()
    ungrounded = [answer_ungrounded(q) for q in ev.question]

    out = ret[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3"]].assign(
        grounded_answer=grounded, ungrounded_answer=ungrounded)
    out.to_csv(os.path.join(OUT, "rag_eval.csv"), index=False)

    has_fact = [bool(a) and norm(f) in norm(g) for a, f, g in zip(ev.answerable, ev.expected_fact, grounded)]
    fallback = [g == FALLBACK for a, g in zip(ev.answerable, grounded) if not a]
    print(f"grounded answers containing the expected fact: {sum(has_fact)} of {ev.answerable.sum()}")
    print(f"unanswerable questions given the fallback sentence: {sum(fallback)} of {(~ev.answerable).sum()}")
    print(f"distinct ungrounded answers: {len(set(ungrounded))} -> {ungrounded[0]!r}")
    for q, g in zip(ev.question, grounded):
        print(f"  Q: {q}\n     A: {norm(g)[:150]}")


if __name__ == "__main__":
    main()
