"""
Inverted Index Builder and Manager
"""

import os
import re
import math
import pickle
import logging
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

STOPWORDS = {
    'a','an','the','is','it','in','on','at','to','for','of','and','or','but',
    'not','with','this','that','are','was','were','be','been','being','have',
    'has','had','do','does','did','will','would','could','should','may','might',
    'shall','can','as','by','from','up','about','into','through','during',
    'before','after','above','below','between','each','there','then','than',
    'so','if','its','also','we','you','he','she','they','their','our','your',
    'his','her','my','i','all','any','both','few','more','most','other','some',
    'such','no','nor','only','own','same','too','very','s','t','just','now'
}


class InvertedIndex:
    def __init__(self, use_stopwords: bool = True, use_stemming: bool = False):
        self.index: Dict[str, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.positions: Dict[str, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
        self.doc_freq: Dict[str, int] = {}
        self.doc_lengths: Dict[int, int] = {}
        self.doc_paths: Dict[int, str] = {}
        self.doc_norms: Dict[str, Dict[int, float]] = {'boolean': {}, 'count': {}, 'tfidf': {}}
        self.total_docs: int = 0
        self.use_stopwords = use_stopwords
        self.use_stemming = use_stemming
        self._stemmer = None
        if use_stemming:
            try:
                from nltk.stem import PorterStemmer
                self._stemmer = PorterStemmer()
            except ImportError:
                logger.warning("NLTK not available, stemming disabled")

    def tokenize(self, text: str) -> List[str]:
        text = text.lower()
        tokens = re.findall(r'\b[a-z][a-z0-9]*\b', text)
        if self.use_stopwords:
            tokens = [t for t in tokens if t not in STOPWORDS]
        if self.use_stemming and self._stemmer:
            tokens = [self._stemmer.stem(t) for t in tokens]
        return tokens

    def tokenize_with_positions(self, text: str) -> List[Tuple[str, int]]:
        text = text.lower()
        raw_tokens = re.findall(r'\b[a-z][a-z0-9]*\b', text)
        result = []
        pos = 0
        for token in raw_tokens:
            if self.use_stopwords and token in STOPWORDS:
                pos += 1
                continue
            if self.use_stemming and self._stemmer:
                token = self._stemmer.stem(token)
            result.append((token, pos))
            pos += 1
        return result

    def add_document(self, doc_id: int, file_path: str, text: str):
        self.doc_paths[doc_id] = file_path
        token_positions = self.tokenize_with_positions(text)
        if not token_positions:
            self.doc_lengths[doc_id] = 0
            return
        for token, pos in token_positions:
            self.index[token][doc_id] += 1
            self.positions[token][doc_id].append(pos)
        self.doc_lengths[doc_id] = len(token_positions)

    def finalize(self):
        self.total_docs = len(self.doc_paths)
        logger.info(f"Computing document frequencies for {len(self.index)} terms...")
        for term, postings in self.index.items():
            self.doc_freq[term] = len(postings)
        logger.info("Computing document norms...")
        self._compute_norms()
        logger.info("Index finalization complete.")

    def _idf(self, term: str) -> float:
        df = self.doc_freq.get(term, 0)
        return math.log((self.total_docs + 1) / (df + 1)) + 1

    def _compute_norms(self):
        for term, postings in self.index.items():
            for doc_id in postings:
                self.doc_norms['boolean'][doc_id] = self.doc_norms['boolean'].get(doc_id, 0) + 1
        for doc_id in self.doc_norms['boolean']:
            self.doc_norms['boolean'][doc_id] = math.sqrt(self.doc_norms['boolean'][doc_id])

        for term, postings in self.index.items():
            for doc_id, tf in postings.items():
                self.doc_norms['count'][doc_id] = self.doc_norms['count'].get(doc_id, 0) + tf ** 2
        for doc_id in self.doc_norms['count']:
            self.doc_norms['count'][doc_id] = math.sqrt(self.doc_norms['count'][doc_id])

        for term, postings in self.index.items():
            idf = self._idf(term)
            for doc_id, tf in postings.items():
                w = tf * idf
                self.doc_norms['tfidf'][doc_id] = self.doc_norms['tfidf'].get(doc_id, 0) + w ** 2
        for doc_id in self.doc_norms['tfidf']:
            self.doc_norms['tfidf'][doc_id] = math.sqrt(self.doc_norms['tfidf'][doc_id])

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        data = {
            'index': dict(self.index),
            'positions': dict(self.positions),
            'doc_freq': self.doc_freq,
            'doc_lengths': self.doc_lengths,
            'doc_paths': self.doc_paths,
            'doc_norms': self.doc_norms,
            'total_docs': self.total_docs,
            'use_stopwords': self.use_stopwords,
            'use_stemming': self.use_stemming,
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        logger.info(f"Index saved to {path} ({size_mb:.2f} MB)")

    @classmethod
    def load(cls, path: str) -> 'InvertedIndex':
        with open(path, 'rb') as f:
            data = pickle.load(f)
        idx = cls(use_stopwords=data['use_stopwords'], use_stemming=data['use_stemming'])
        idx.index = defaultdict(lambda: defaultdict(int),
                                {k: defaultdict(int, v) for k, v in data['index'].items()})
        idx.positions = defaultdict(lambda: defaultdict(list),
                                    {k: defaultdict(list, v) for k, v in data['positions'].items()})
        idx.doc_freq = data['doc_freq']
        idx.doc_lengths = data['doc_lengths']
        idx.doc_paths = data['doc_paths']
        idx.doc_norms = data['doc_norms']
        idx.total_docs = data['total_docs']
        logger.info(f"Index loaded: {idx.total_docs} docs, {len(idx.index)} terms")
        return idx

    def stats(self) -> dict:
        return {
            'total_documents': self.total_docs,
            'total_terms': len(self.index),
            'avg_doc_length': sum(self.doc_lengths.values()) / max(len(self.doc_lengths), 1),
            'top_terms': sorted(self.doc_freq.items(), key=lambda x: -x[1])[:10],
        }
