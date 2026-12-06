"""Part D task 2: ticket classification with weak, zero-shot and few-shot prompts (LangChain prompt | function | parser)."""
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from llm_client import STATS, call_llm, reset_stats

LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE = {"system": "system", "human": "user", "ai": "assistant"}


def llm_step(prompt_value):
    """Turn a LangChain prompt value into chat messages, call the client and return the reply text."""
    messages = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return call_llm(messages)


WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk assistant for a satellite TV and broadband company. "
          "Classify the customer's ticket into exactly one of these four labels: billing, signal, plan_change, cancellation. "
          "Respond with only the label. Do not create any new labels.")
shots = pd.read_csv("data/raw/few_shot_examples.csv")
FEW = STRONG + "\n\nExamples:\n" + "\n".join(f"Ticket: {t}\nLabel: {l}\n" for t, l in zip(shots["text"], shots["label"]))


def make_chain(system_text):
    """Build prompt | llm_step | StrOutputParser for a given system prompt (braces escaped for the template)."""
    prompt = ChatPromptTemplate.from_messages([("system", system_text.replace("{", "{{").replace("}", "}}")),
                                               ("human", "{ticket}")])
    return prompt | llm_step | StrOutputParser()


tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
print("readable tickets:", len(tickets))

results = {}
for name, system_text in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", FEW)]:
    mock_llm.reset()
    reset_stats()
    chain = make_chain(system_text)
    outs = [chain.invoke({"ticket": t}).strip() for t in tickets["text"]]
    results[name] = outs
    valid = sum(o in LABELS for o in outs)
    correct = sum(o == t for o, t in zip(outs, tickets["true_category"]))
    print(f"{name}: valid {valid}/{len(outs)} | correct {correct} ({correct / len(outs) * 100:.2f}%) | "
          f"rate limits recovered {STATS['rate_limited_recovered']}")

out = pd.DataFrame({"ticket_id": tickets["ticket_id"], "true_category": tickets["true_category"],
                    "zero_shot": results["zero_shot"], "few_shot": results["few_shot"]})
out.to_csv("outputs/ticket_classification.csv", index=False)
wrong = tickets.assign(few_shot=results["few_shot"])
wrong = wrong[wrong["few_shot"] != wrong["true_category"]]
print("\nfew-shot errors:")
for _, r in wrong.iterrows():
    print(f"  {r['ticket_id']} true={r['true_category']} predicted={r['few_shot']} | {r['text']}")
print("weak sample output:", results["weak"][0])
