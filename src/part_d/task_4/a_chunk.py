# Task 4(a): chunk the five policy files (400/60)
import os

import pandas as pd

from utils import OUT
from rag import chunk_text, load_policies


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for source, text in load_policies().items():
        for i, chunk in enumerate(chunk_text(text, 400, 60)):
            rows.append({"source": source, "chunk": i, "start": i * 340, "length": len(chunk)})
    chunks = pd.DataFrame(rows)
    chunks.to_csv(os.path.join(OUT, "rag_chunks.csv"), index=False)

    counts = chunks.groupby("source").size().to_dict()
    print(f"== (a) chunks (400/60): {len(chunks)} ==", counts)
    print(chunks.to_string(index=False))


if __name__ == "__main__":
    main()
