# Tasks 2, 3, 5: LangChain prompt -> call_llm glue and the parse-and-retry loop
from langchain_core.exceptions import OutputParserException

from llm_client import call_llm

ROLE = {"system": "system", "human": "user", "ai": "assistant"}


def to_api_messages(prompt_value):
    return [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]


def llm_step(prompt_value):
    return call_llm(to_api_messages(prompt_value))


def parse_with_retry(chain, prompt, inputs, parse, max_retries=2):
    # returns (record or None, attempts, [(bad reply, error), ...])
    failures = []
    try:
        return chain.invoke(inputs), 1, failures
    except (OutputParserException, ValueError) as err:
        failures.append((getattr(err, "llm_output", None), str(err)))
    messages = to_api_messages(prompt.invoke(inputs))
    for retry in range(1, max_retries + 1):
        bad_reply, error = failures[-1]
        messages = messages + [{"role": "assistant", "content": bad_reply or ""},
                               {"role": "user", "content": f"VALIDATION ERROR: {error}"}]
        reply = call_llm(messages)
        try:
            return parse(reply), retry + 1, failures
        except (OutputParserException, ValueError) as err:
            failures.append((reply, str(err)))
    return None, max_retries + 1, failures
