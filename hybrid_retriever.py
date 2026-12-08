"""
Hybrid retriever — combines BM25 sparse search with FAISS dense search.

Uses Reciprocal Rank Fusion (RRF) to merge ranked lists from both retrievers.
BM25 catches exact drug-name and term matches that dense vectors miss.
Dense retrieval catches semantic similarity that keyword search misses.
"""

import numpy as np
from rank_bm25 import BM25Okapi
from langchain_community.vectorstores import FAISS

import config


class HybridRetriever:
    def __init__(self, db: FAISS):
        self.db = db
        self._doc_ids = list(db.docstore._dict.keys())
        self._docs = [db.docstore._dict[did] for did in self._doc_ids]
        tokenized = [doc.page_content.lower().split() for doc in self._docs]
        self._bm25 = BM25Okapi(tokenized)
        print(f"HybridRetriever ready: {len(self._docs)} docs indexed for BM25")

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        fetch_multiplier: int = 3,
    ) -> list[dict]:
        top_k = top_k or config.TOP_K
        fetch_k = top_k * fetch_multiplier

        # --- Dense retrieval ---
        dense_results = self.db.similarity_search_with_relevance_scores(query, k=fetch_k)
        dense_id_to_rank: dict[str, int] = {}
        dense_scores: dict[str, float] = {}
        for rank, (doc, score) in enumerate(dense_results):
            for did, d in self.db.docstore._dict.items():
                if d.page_content == doc.page_content:
                    dense_id_to_rank[did] = rank + 1
                    dense_scores[did] = score
                    break

        # --- BM25 retrieval ---
        bm25_scores_arr = self._bm25.get_scores(query.lower().split())
        bm25_top_indices = np.argsort(bm25_scores_arr)[::-1][:fetch_k]
        bm25_id_to_rank: dict[str, int] = {}
        for rank, idx in enumerate(bm25_top_indices):
            bm25_id_to_rank[self._doc_ids[idx]] = rank + 1

        # --- Reciprocal Rank Fusion ---
        k_rrf = 60
        all_ids = set(dense_id_to_rank) | set(bm25_id_to_rank)
        rrf_scores: dict[str, float] = {}
        for did in all_ids:
            rrf = 0.0
            if did in dense_id_to_rank:
                rrf += 1.0 / (k_rrf + dense_id_to_rank[did])
            if did in bm25_id_to_rank:
                rrf += 1.0 / (k_rrf + bm25_id_to_rank[did])
            rrf_scores[did] = rrf

        top_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)[:top_k]

        results = []
        for did in top_ids:
            doc = self.db.docstore._dict[did]
            results.append({
                "content": doc.page_content,
                "score": round(rrf_scores[did], 6),
                "pmid": doc.metadata.get("pmid", ""),
                "title": doc.metadata.get("title", ""),
                "year": doc.metadata.get("year", ""),
                "journal": doc.metadata.get("journal", ""),
                "source": doc.metadata.get("source", ""),
            })

        return results
