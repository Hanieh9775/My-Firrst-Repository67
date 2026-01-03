"""
Mini Search Engine
Inverted Index + TF-IDF Ranking
Single-file implementation

Features:
- Document indexing
- Inverted index
- TF-IDF scoring
- Ranked search results
- Clean data structures
- Core search engine concepts

Run:
python app.py
"""

import math
import re
from collections import defaultdict
from typing import Dict, List

# -------------------------
# Utilities
# -------------------------
def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z]+", text.lower())

# -------------------------
# Search Engine
# -------------------------
class MiniSearchEngine:
    def __init__(self):
        self.documents: Dict[int, str] = {}
        self.inverted_index: Dict[str, Dict[int, int]] = defaultdict(dict)
        self.doc_count = 0

    # -------------------------
    # Indexing
    # -------------------------
    def add_document(self, text: str):
        doc_id = self.doc_count
        self.documents[doc_id] = text
        self.doc_count += 1

        term_freq = defaultdict(int)
        for token in tokenize(text):
            term_freq[token] += 1

        for term, freq in term_freq.items():
            self.inverted_index[term][doc_id] = freq

    # -------------------------
    # Scoring
    # -------------------------
    def tf_idf(self, term: str, doc_id: int) -> float:
        tf = self.inverted_index[term].get(doc_id, 0)
        if tf == 0:
            return 0.0

        df = len(self.inverted_index[term])
        idf = math.log((1 + self.doc_count) / (1 + df)) + 1
        return tf * idf

    # -------------------------
    # Search
    # -------------------------
    def search(self, query: str, limit: int = 5):
        scores = defaultdict(float)
        tokens = tokenize(query)

        for term in tokens:
            if term not in self.inverted_index:
                continue

            for doc_id in self.inverted_index[term]:
                scores[doc_id] += self.tf_idf(term, doc_id)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [
            {
                "doc_id": doc_id,
                "score": round(score, 4),
                "content": self.documents[doc_id]
            }
            for doc_id, score in ranked[:limit]
        ]

# -------------------------
# Demo CLI
# -------------------------
def main():
    engine = MiniSearchEngine()

    engine.add_document("Search engines use inverted indexes for fast lookup")
    engine.add_document("TF IDF is a common ranking algorithm in information retrieval")
    engine.add_document("Distributed systems often use logs and indexes")
    engine.add_document("Python is great for building prototypes")
    engine.add_document("Search relevance is a hard problem")

    print("Mini Search Engine Ready")
    print("Type a search query (or 'exit')")

    while True:
        query = input(">> ").strip()
        if query == "exit":
            break

        results = engine.search(query)
        if not results:
            print("No results")
            continue

        for r in results:
            print(f"[{r['score']}] {r['content']}")

if __name__ == "__main__":
    main()
