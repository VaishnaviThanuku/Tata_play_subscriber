# Task 1(b): max_tokens=3 returns finish_reason "length" and the client warns
from utils import HELLO, fresh, save
from llm_client import LAST, STATS, call_llm


def main():
    fresh()
    text = call_llm(HELLO, max_tokens=3)
    result = {"reply": text, "finish_reason": LAST["finish_reason"], "length_warnings": STATS["length"]}
    save("b_length", result)

    assert result["finish_reason"] == "length"
    print('\nfinish_reason "length" - matches the reference')


if __name__ == "__main__":
    main()
