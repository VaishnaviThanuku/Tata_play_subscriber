# Task 1(d): 30 calls hit 3 rate limits, all recovered by the retry (33 posts)
from utils import HELLO, fresh, save
from llm_client import STATS, build_headers, call_llm


def main():
    assert build_headers()["Authorization"].startswith("Bearer ")
    fresh()
    replies = [call_llm(HELLO) for _ in range(30)]
    result = {"calls": len(replies), "rate_limited": STATS["rate_limited"], "recovered": STATS["recovered"],
              "posts": STATS["posts"]}
    save("d_rate_limit", result)

    assert result == {"calls": 30, "rate_limited": 3, "recovered": 3, "posts": 33}
    print("\n3 rate limits recovered, 33 posts - matches the reference")


if __name__ == "__main__":
    main()
