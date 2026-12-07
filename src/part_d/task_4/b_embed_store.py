# Task 4(b): embed the chunks into an in-memory ChromaDB collection and retrieve
import os

import pandas as pd

from utils import OUT
from rag import build_collection, retrieve

EXAMPLE = "How do I cancel my subscription?"


def main():
    os.makedirs(OUT, exist_ok=True)
    col = build_collection(400, 60)
    stored = col.get(include=["metadatas"])
    store = pd.DataFrame([{"id": i, **m} for i, m in zip(stored["ids"], stored["metadatas"])])
    store.to_csv(os.path.join(OUT, "rag_store.csv"), index=False)

    print(f"== (b) collection {col.name!r}: {col.count()} chunks, distance {col.metadata['hnsw:space']} ==")
    print(store.to_string(index=False))
    print(f"\nretrieve({EXAMPLE!r}, k=3):")
    for h in retrieve(col, EXAMPLE, k=3):
        print(f"  {h['source']} #{h['chunk']}  similarity {h['similarity']:.3f}")


if __name__ == "__main__":
    main()
