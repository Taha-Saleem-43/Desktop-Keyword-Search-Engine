"""
File Crawler and Indexing Pipeline
"""

import os
import logging
import time
from pathlib import Path
from typing import List, Optional, Callable
from .indexer import InvertedIndex

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    '.txt', '.md', '.py', '.csv', '.log', '.rst',
    '.html', '.xml', '.json', '.cfg', '.ini', '.yaml', '.yml'
}


def extract_text(file_path: str) -> Optional[str]:
    for encoding in ('utf-8', 'latin-1', 'cp1252'):
        try:
            with open(file_path, 'r', encoding=encoding, errors='replace') as f:
                return f.read(500_000)
        except (OSError, PermissionError):
            return None
    return None


def discover_files(root_dirs: List[str], extensions: set = None,
                   max_files: Optional[int] = None) -> List[str]:
    if extensions is None:
        extensions = SUPPORTED_EXTENSIONS
    found = []
    for root in root_dirs:
        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                if Path(fname).suffix.lower() in extensions:
                    found.append(os.path.join(dirpath, fname))
                    if max_files and len(found) >= max_files:
                        return found
    return found


def build_index(root_dirs: List[str], index_path: str = 'data/index.pkl',
                extensions: set = None, use_stopwords: bool = True,
                use_stemming: bool = False, max_files: Optional[int] = None,
                progress_callback: Optional[Callable] = None) -> InvertedIndex:

    logger.info(f"Discovering files in: {root_dirs}")
    start = time.time()
    files = discover_files(root_dirs, extensions, max_files)
    logger.info(f"Found {len(files)} files to index")

    idx = InvertedIndex(use_stopwords=use_stopwords, use_stemming=use_stemming)
    indexed = 0
    skipped = 0

    for doc_id, fpath in enumerate(files):
        text = extract_text(fpath)
        if text is None or len(text.strip()) == 0:
            skipped += 1
            continue
        idx.add_document(doc_id, fpath, text)
        indexed += 1
        if indexed % 1000 == 0:
            elapsed = time.time() - start
            rate = indexed / elapsed
            logger.info(f"Indexed {indexed}/{len(files)} files ({rate:.0f} files/sec)")
            if progress_callback:
                progress_callback(indexed, len(files))

    logger.info(f"Indexing done: {indexed} indexed, {skipped} skipped ({time.time()-start:.1f}s)")
    idx.finalize()
    idx.save(index_path)
    return idx
