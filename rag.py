"""Retrieval helpers for the policy assistant: chunking, embedding, Chroma storage, retrieval and grounded answers."""
import glob
import itertools
import os

import chromadb
from chromadb.utils import embedding_functions

import mock_llm
from llm_client import call_llm

FALLBACK = "I don't have enough information to answer that."
GROUNDED = ("POLICY ASSISTANT. Answer the customer's question using only the context below. "
            "If the context does not contain the answer, say you do not have enough information.")
UNGROUNDED = "POLICY ASSISTANT. Answer the question."
_counter = itertools.count()
EMBEDDER_USED = None


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character windows starting every (size - overlap) characters.

    A start position is used only while start + overlap < len(text), so no chunk is only repeated text.
    """
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def load_policies(folder=os.path.join("data", "policies")):
    """Return {file name: text} for every policy file, sorted by name."""
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        with open(path) as f:
            out[os.path.basename(path)] = f.read()
    return out


def get_embedder():
    """Return the sentence-transformers MiniLM embedding function (falls back to Chroma's ONNX build of the same model)."""
    global EMBEDDER_USED
    try:
        fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        EMBEDDER_USED = "SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2)"
    except Exception:
        fn = embedding_functions.ONNXMiniLM_L6_V2()
        EMBEDDER_USED = "ONNXMiniLM_L6_V2"
    return fn


_EMBEDDER = None


def build_collection(size=400, overlap=60):
    """Chunk every policy file, embed the chunks and store them in a fresh in-memory cosine-distance Chroma collection."""
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = get_embedder()
    client = chromadb.Client()
    col = client.create_collection(f"policies_{next(_counter)}_{size}", embedding_function=_EMBEDDER,
                                   metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for name, text in load_policies().items():
        for i, chunk in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{name}-{i}")
            docs.append(chunk)
            metas.append({"source": name, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def retrieve(query, col, k=3):
    """Return the top-k chunks as dicts with source, similarity (1 - cosine distance) and text."""
    res = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]


def format_context(hits):
    """Render retrieved chunks as '[file]' headers followed by the chunk text, separated by blank lines."""
    return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


def answer(question, col, threshold, grounded=True):
    """Answer a policy question from retrieved context.

    Grounded mode returns the fallback sentence without calling the model when the best similarity is below the
    threshold; ungrounded mode has no threshold and no grounding instruction. Returns (answer, sources).
    """
    hits = retrieve(question, col)
    if grounded and hits[0]["similarity"] < threshold:
        return FALLBACK, []
    user = f"CONTEXT:\n{format_context(hits)}\nQUESTION:\n{question}"
    messages = [{"role": "system", "content": GROUNDED if grounded else UNGROUNDED}, {"role": "user", "content": user}]
    return call_llm(messages), [h["source"] for h in hits]
