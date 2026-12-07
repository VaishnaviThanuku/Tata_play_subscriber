# Task 1(c): the model has no memory, only the messages list counts
from utils import fresh, save
from llm_client import call_llm

QUESTION = {"role": "user", "content": "What is my name?"}
EARLIER_TURN = [{"role": "user", "content": "My name is Asha."},
                {"role": "assistant", "content": "Nice to meet you, Asha."}]


def main():
    fresh()
    alone = call_llm([QUESTION])
    fresh()
    with_history = call_llm(EARLIER_TURN + [QUESTION])
    result = {"asked_alone": alone, "with_earlier_turn": with_history}
    save("c_memory", result)

    assert result == {"asked_alone": "I do not know your name.", "with_earlier_turn": "Your name is Asha."}
    print("\nno memory without the earlier turn; remembered with it - matches the reference")


if __name__ == "__main__":
    main()
