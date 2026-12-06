"""Part D task 4: chunking, embedding, retrieval evaluation, calibrated rejection threshold and grounded answers."""
import re

import pandas as pd

import mock_llm
import rag
from llm_client import reset_stats
from rag import FALLBACK, answer, build_collection, chunk_text, load_policies, retrieve

ev = pd.read_csv("data/raw/policy_eval.csv", keep_default_na=False)
answerable = ev["expected_file"] != ""


def norm(s):
    """Collapse whitespace and lower-case so fragments with stray line breaks can be compared."""
    return " ".join(s.split()).lower()


# (a) chunking
print("chunks per file (400/60):", {n: len(chunk_text(t)) for n, t in load_policies().items()},
      "total", sum(len(chunk_text(t)) for t in load_policies().values()))

# (b) + (c) retrieval evaluation
col = build_collection(400, 60)
print("embedding function:", rag.EMBEDDER_USED, "| collection size:", col.count())
rows = []
for _, q in ev.iterrows():
    hits = retrieve(q["question"], col)
    rows.append({"question": q["question"], "expected_file": q["expected_file"], "top1_source": hits[0]["source"],
                 "top1_similarity": hits[0]["similarity"], "hit_at_3": q["expected_file"] in [h["source"] for h in hits]})
res = pd.DataFrame(rows)
a, u = res[answerable.values], res[~answerable.values]
print(f"answerable: top-3 file hits {int(a['hit_at_3'].sum())}/12 | top-1 file {int((a['top1_source'] == a['expected_file']).sum())}/12")
print(f"answerable top-1 similarity {a['top1_similarity'].min():.3f} to {a['top1_similarity'].max():.3f} (mean {a['top1_similarity'].mean():.3f})")
print("unanswerable top-1 similarities:", [round(x, 3) for x in u["top1_similarity"]], "| max", round(u["top1_similarity"].max(), 3))
for _, r in res.iterrows():
    print(f"   {r['top1_similarity']:.3f} {r['top1_source']:<32} <- {r['question'][:70]}")

# keyword baseline
STOP = mock_llm.STOP
policy_words = {n: set(re.findall(r"[a-z]+", t.lower())) - STOP for n, t in load_policies().items()}
correct = 0
for _, q in ev[answerable].iterrows():
    qw = set(re.findall(r"[a-z]+", q["question"].lower())) - STOP
    scores = {n: len(qw & w) for n, w in policy_words.items()}
    pick = sorted(scores, key=lambda n: (-scores[n], n))[0]
    correct += pick == q["expected_file"]
print(f"keyword baseline top-1 correct: {correct}/12")

# (d) calibrate and ground
lo, hi = a["top1_similarity"].min(), u["top1_similarity"].max()
threshold = round((lo + hi) / 2, 3)
print(f"\nthreshold = midpoint({lo:.3f}, {hi:.3f}) = {threshold} | window width {lo - hi:.3f}")
mock_llm.reset()
reset_stats()
res["grounded_answer"] = ""
res["ungrounded_answer"] = ""
for _, q in ev.iterrows():
    g, src = answer(q["question"], col, threshold, grounded=True)
    ug, _ = answer(q["question"], col, threshold, grounded=False)
    res.loc[res["question"] == q["question"], ["grounded_answer", "ungrounded_answer"]] = [g, ug]
res[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer", "ungrounded_answer"]].to_csv(
    "outputs/rag_eval.csv", index=False)
facts = ev["expected_fact"]
ok = [norm(f) in norm(g) for f, g in zip(facts[answerable], res.loc[answerable.values, "grounded_answer"])]
print(f"grounded answers containing the expected fact: {sum(ok)}/12")
print("unanswerable getting the fallback:", int((res.loc[~answerable.values, "grounded_answer"] == FALLBACK).sum()), "/ 4")
print("distinct ungrounded answers:", res["ungrounded_answer"].nunique(), "->", res["ungrounded_answer"].iloc[0])
for (_, q), g in zip(ev[answerable].iterrows(), res.loc[answerable.values, "grounded_answer"]):
    print(f"   [{'ok' if norm(q['expected_fact']) in norm(g) else 'MISS'}] {q['question'][:55]:<55} -> {norm(g)[:90]}")

# (e) chunk size matters
col2 = build_collection(200, 30)
n_chunks = col2.count()
in_top3 = in_answer = 0
mock_llm.reset()
for _, q in ev[answerable].iterrows():
    hits = retrieve(q["question"], col2)
    in_top3 += any(norm(q["expected_fact"]) in norm(h["text"]) for h in hits)
    g, _ = answer(q["question"], col2, threshold, grounded=True)
    in_answer += norm(q["expected_fact"]) in norm(g)
print(f"\n200/30: {n_chunks} chunks | fact in top-3 chunks {in_top3}/12 | grounded answers with fact {in_answer}/12")
in_top3_400 = sum(any(norm(q["expected_fact"]) in norm(h["text"]) for h in retrieve(q["question"], col)) for _, q in ev[answerable].iterrows())
print(f"400/60: fact in top-3 chunks {in_top3_400}/12")
