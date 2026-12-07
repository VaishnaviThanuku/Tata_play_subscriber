# Task 2: weak, zero-shot and few-shot ticket classification
import os
import sys

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chains import llm_step
from llm_client import STATS, mock_llm, reset_stats

RAW, OUT = os.path.join("data", "raw"), "outputs"
LABELS = ["billing", "signal", "plan_change", "cancellation"]

WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = (
    "TICKET CLASSIFIER.\n"
    "You are a support-desk assistant for a satellite TV provider.\n"
    "Task: read the customer's ticket and decide which team should handle it.\n"
    "Allowed labels: billing, signal, plan_change, cancellation.\n"
    "Respond with only the label, exactly as written above, and nothing else.\n"
    "Do not create new labels: if unsure, choose the closest of the four."
)


def few_shot_prompt(examples):
    # 'Ticket: ...' / 'Label: ...' pairs, the format the mock reads
    shots = "\n\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(examples["text"], examples["label"]))
    return f"{STRONG}\n\nExamples:\n\n{shots}"


def make_chain(system_text):
    # braces escaped so the template does not read them as variables
    prompt = ChatPromptTemplate.from_messages([("system", system_text.replace("{", "{{").replace("}", "}}")),
                                               ("human", "{ticket}")])
    return prompt | llm_step | StrOutputParser()


def run(chain, texts):
    mock_llm.reset()
    reset_stats()
    outputs = [chain.invoke({"ticket": t}).strip() for t in texts]
    return outputs, STATS["recovered"], STATS["posts"]


def main():
    os.makedirs(OUT, exist_ok=True)
    tickets = pd.read_csv(os.path.join(RAW, "tickets.csv"))
    readable = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
    examples = pd.read_csv(os.path.join(RAW, "few_shot_examples.csv"))
    print(f"{len(readable)} readable tickets (dropped {len(tickets) - len(readable)} '...' tickets); "
          f"{len(examples)} few-shot examples")

    prompts = {"weak": WEAK, "zero_shot": STRONG, "few_shot": few_shot_prompt(examples)}
    results, summary = {}, []
    for name, system in prompts.items():
        outputs, recovered, posts = run(make_chain(system), readable["text"])
        results[name] = outputs
        valid = sum(o in LABELS for o in outputs)
        correct = sum(o == t for o, t in zip(outputs, readable["true_category"]))
        summary.append({"prompt": name, "tickets": len(outputs), "valid_labels": valid, "correct": correct,
                        "accuracy_pct": round(100 * correct / len(outputs), 2), "recovered_rate_limits": recovered,
                        "posts": posts})
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(OUT, "classification_summary.csv"), index=False)
    print(summary.to_string(index=False))
    print("\nexample weak-prompt output:", repr(results["weak"][0]))

    out = readable[["ticket_id", "true_category"]].assign(zero_shot=results["zero_shot"], few_shot=results["few_shot"])
    out.to_csv(os.path.join(OUT, "ticket_classification.csv"), index=False)
    wrong = readable.assign(few_shot=results["few_shot"], zero_shot=results["zero_shot"])
    wrong = wrong[wrong["few_shot"] != wrong["true_category"]]
    print(f"\n== {len(wrong)} tickets few-shot still gets wrong ==")
    for _, r in wrong.iterrows():
        print(f"{r.ticket_id}  true={r.true_category}  few_shot={r.few_shot}  zero_shot={r.zero_shot}\n    {r.text}")


if __name__ == "__main__":
    main()
