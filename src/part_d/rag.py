# Tasks 4, 5: chunking, in-memory ChromaDB store (cosine), retrieval and grounded answers
import logging
import os

# no ChromaDB telemetry
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

import chromadb  # noqa: E402
from chromadb.config import Settings
from chromadb.utils import embedding_functions

from llm_client import call_llm

POLICY_DIR = os.path.join("data", "policies")
FALLBACK = "I don't have enough information to answer that."
THRESHOLD = 0.32
GROUNDED_SYSTEM = ("POLICY ASSISTANT. You answer questions about the provider's policies. Answer using only the "
                   "context below. If the context does not contain the answer, say that you do not have enough "
                   "information to answer.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."

_client = None
_embedder = None


def chunk_text(text, size=400, overlap=60):
    # stop once a chunk would only repeat the previous overlap
    step, chunks, start = size - overlap, [], 0
    while start == 0 or start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def load_policies():
    return {f: open(os.path.join(POLICY_DIR, f), encoding="utf-8").read()
            for f in sorted(os.listdir(POLICY_DIR)) if f.endswith(".txt")}


def embedder():
    global _embedder
    if _embedder is None:
        _embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    return _embedder


def build_collection(size=400, overlap=60):
    global _client
    _client = _client or chromadb.Client(Settings(anonymized_telemetry=False))
    name = f"policies_{size}_{overlap}"
    if name in [c.name for c in _client.list_collections()]:
        _client.delete_collection(name)
    col = _client.create_collection(name, metadata={"hnsw:space": "cosine"}, embedding_function=embedder())
    ids, docs, metas = [], [], []
    for source, text in load_policies().items():
        for i, chunk in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{source}#{i}")
            docs.append(chunk)
            metas.append({"source": source, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def retrieve(collection, query, k=3):
    res = collection.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "chunk": m["chunk"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]


def format_context(hits):
    return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


def answer(collection, question, threshold=THRESHOLD):
    hits = retrieve(collection, question, k=3)
    # below the threshold: fallback without calling the model
    if hits[0]["similarity"] < threshold:
        return FALLBACK, [], hits
    user = f"CONTEXT:\n{format_context(hits)}\nQUESTION:\n{question}"
    reply = call_llm([{"role": "system", "content": GROUNDED_SYSTEM}, {"role": "user", "content": user}])
    return reply, [h["source"] for h in hits], hits


def answer_ungrounded(question):
    return call_llm([{"role": "system", "content": UNGROUNDED_SYSTEM}, {"role": "user", "content": question}])
