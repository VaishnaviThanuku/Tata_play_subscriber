# Task 1(a): no Authorization header gives 401, a wrong URL gives 404, neither retried
from utils import HELLO, fresh, save
from llm_client import STATS, LLMError, call_llm, mock_llm

CASES = {
    "no_authorization_header": {"headers": {"Content-Type": "application/json"}},
    "wrong_url": {"url": mock_llm.URL.replace("/chat/completions", "/chat/complete")},
}


def main():
    result = {}
    for name, kwargs in CASES.items():
        fresh()
        try:
            call_llm(HELLO, **kwargs)
            result[name] = {"status": 200}
        except LLMError as err:
            result[name] = {"status": err.status, "error": str(err), "posts": STATS["posts"]}
    save("a_errors", result)

    assert result["no_authorization_header"]["status"] == 401 and result["wrong_url"]["status"] == 404
    assert result["no_authorization_header"]["posts"] == 1 and result["wrong_url"]["posts"] == 1
    print("\n401 and 404, each after a single post - matches the reference")


if __name__ == "__main__":
    main()
