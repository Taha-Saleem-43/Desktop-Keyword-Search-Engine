"""
Query Engine - Boolean, Count, TF-IDF + Dot/Cosine + Phrase/Proximity
"""

import math
import re
from typing import List, Tuple, Dict
from collections import defaultdict
from .indexer import InvertedIndex


class QueryEngine:
    def __init__(self, index: InvertedIndex):
        self.index = index

    def _doc_weight(self, term: str, doc_id: int, vector_type: str) -> float:
        tf = self.index.index.get(term, {}).get(doc_id, 0)
        if tf == 0:
            return 0.0
        if vector_type == 'boolean':
            return 1.0
        if vector_type == 'count':
            return float(tf)
        idf = math.log((self.index.total_docs + 1) /
                       (self.index.doc_freq.get(term, 0) + 1)) + 1
        return tf * idf

    def _query_weight(self, term: str, query_tf: int, vector_type: str) -> float:
        if vector_type == 'boolean':
            return 1.0 if query_tf > 0 else 0.0
        if vector_type == 'count':
            return float(query_tf)
        idf = math.log((self.index.total_docs + 1) /
                       (self.index.doc_freq.get(term, 0) + 1)) + 1
        return query_tf * idf

    def search(self, query: str, vector_type: str = 'tfidf',
               similarity: str = 'cosine', top_k: int = 10) -> List[Tuple[int, str, float]]:
        query = query.strip()
        if query.startswith('"') and query.endswith('"'):
            return self._phrase_search(query[1:-1], top_k)
        prox_match = re.match(r'^(\S+)\s+(\S+)\s+\^(\d+)$', query)
        if prox_match:
            t1, t2, k = prox_match.group(1), prox_match.group(2), int(prox_match.group(3))
            return self._proximity_search(t1, t2, k, top_k)
        return self._keyword_search(query, vector_type, similarity, top_k)

    def _keyword_search(self, query: str, vector_type: str,
                        similarity: str, top_k: int) -> List[Tuple[int, str, float]]:
        tokens = self.index.tokenize(query)
        if not tokens:
            return []
        query_tf: Dict[str, int] = defaultdict(int)
        for t in tokens:
            query_tf[t] += 1

        scores: Dict[int, float] = defaultdict(float)
        for term, qtf in query_tf.items():
            if term not in self.index.index:
                continue
            qw = self._query_weight(term, qtf, vector_type)
            if qw == 0:
                continue
            for doc_id, tf in self.index.index[term].items():
                scores[doc_id] += self._doc_weight(term, doc_id, vector_type) * qw

        if not scores:
            return []

        if similarity == 'cosine':
            q_norm = math.sqrt(sum(
                self._query_weight(t, qtf, vector_type) ** 2
                for t, qtf in query_tf.items()
            ))
            if q_norm == 0:
                return []
            for doc_id in scores:
                d_norm = self.index.doc_norms[vector_type].get(doc_id, 1.0)
                denom = d_norm * q_norm
                scores[doc_id] = scores[doc_id] / denom if denom else 0.0

        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        return [(doc_id, self.index.doc_paths[doc_id], score) for doc_id, score in ranked]

    def _phrase_search(self, phrase: str, top_k: int) -> List[Tuple[int, str, float]]:
        tokens = self.index.tokenize(phrase)
        if not tokens:
            return []
        candidate_docs = set(self.index.positions.get(tokens[0], {}).keys())
        for tok in tokens[1:]:
            candidate_docs &= set(self.index.positions.get(tok, {}).keys())

        results = []
        for doc_id in candidate_docs:
            positions_lists = [self.index.positions[tok][doc_id] for tok in tokens]
            first_positions = set(positions_lists[0])
            match = False
            for start in first_positions:
                if all(start + i in set(positions_lists[i]) for i in range(1, len(tokens))):
                    match = True
                    break
            if match:
                results.append((doc_id, self.index.doc_paths[doc_id], 1.0))
        return results[:top_k]

    def _proximity_search(self, term1: str, term2: str,
                          k: int, top_k: int) -> List[Tuple[int, str, float]]:
        t1_tokens = self.index.tokenize(term1)
        t2_tokens = self.index.tokenize(term2)
        if not t1_tokens or not t2_tokens:
            return []
        t1, t2 = t1_tokens[0], t2_tokens[0]

        docs_t1 = set(self.index.positions.get(t1, {}).keys())
        docs_t2 = set(self.index.positions.get(t2, {}).keys())
        candidates = docs_t1 & docs_t2

        results = []
        for doc_id in candidates:
            pos1 = sorted(self.index.positions[t1][doc_id])
            pos2 = sorted(self.index.positions[t2][doc_id])
            found = False
            j = 0
            for p1 in pos1:
                while j < len(pos2) and pos2[j] < p1 - k:
                    j += 1
                for p2 in pos2[j:]:
                    if abs(p2 - p1) <= k:
                        found = True
                        break
                if found:
                    break
            if found:
                min_dist = min(abs(p2 - p1) for p1 in pos1 for p2 in pos2)
                score = 1.0 / (1 + min_dist)
                results.append((doc_id, self.index.doc_paths[doc_id], score))

        results.sort(key=lambda x: -x[2])
        return results[:top_k]
