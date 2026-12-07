# Task 4(c): retrieval on the 16 questions against a keyword baseline
import os

from utils import OUT, load_questions, retrieval_table
from rag import build_collection, load_policies


def main():
    os.makedirs(OUT, exist_ok=True)
    ev = load_questions()
    ret = retrieval_table(build_collection(400, 60), ev, load_policies())
    ret.to_csv(os.path.join(OUT, "rag_retrieval.csv"), index=False)

    ans, un = ret[ret.answerable], ret[~ret.answerable]
    print(f"== (c) retrieval on {len(ans)} answerable questions ==")
    print(f"correct file in top 3: {ans.hit_at_3.sum()} of {len(ans)}; top-1 file correct: {ans.top1_correct.sum()} of {len(ans)}")
    print(f"answerable top-1 similarity: {ans.top1_similarity.min():.3f} to {ans.top1_similarity.max():.3f} "
          f"(mean {ans.top1_similarity.mean():.3f})")
    print("unanswerable top-1 similarity:", dict(zip(un.question, un.top1_similarity)))
    print(f"keyword baseline top-1 correct: {ans.keyword_correct.sum()} of {len(ans)}")
    print(ret[["question", "expected_file", "top1_source", "top1_similarity", "keyword_top1"]].to_string(index=False))


if __name__ == "__main__":
    main()
