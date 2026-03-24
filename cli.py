"""
Desktop Search Engine - CLI
Usage:
    python cli.py index  --dirs data/corpus
    python cli.py search --query "machine learning"
    python cli.py search --query '"punjab university"'
    python cli.py search --query "pakistan cricket ^5"
    python cli.py stats
    python cli.py demo
"""

import argparse
import os
import sys
import time

# Fix import path so 'core' is always found
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.indexer import InvertedIndex
from core.crawler import build_index
from core.query_engine import QueryEngine

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║          Desktop Keyword Search Engine v1.0                  ║
║   Inverted Index | Boolean · Count · TF-IDF | Dot · Cosine  ║
╚══════════════════════════════════════════════════════════════╝
"""


def cmd_index(args):
    print(BANNER)
    for d in args.dirs:
        if not os.path.exists(d):
            print(f"[ERROR] Directory not found: {d}")
            sys.exit(1)
    print(f"Indexing: {args.dirs}")
    t0 = time.time()
    idx = build_index(
        root_dirs=args.dirs,
        index_path=args.index_path,
        use_stopwords=not args.no_stopwords,
        use_stemming=args.stemming,
        max_files=args.max_files,
    )
    elapsed = time.time() - t0
    stats = idx.stats()
    print(f"\n{'='*60}")
    print(f"Indexing complete in {elapsed:.1f}s")
    print(f"  Documents indexed : {stats['total_documents']:,}")
    print(f"  Unique terms      : {stats['total_terms']:,}")
    print(f"  Avg doc length    : {stats['avg_doc_length']:.1f} tokens")
    print(f"  Index saved to    : {args.index_path}")
    print(f"{'='*60}")


def cmd_search(args):
    if not os.path.exists(args.index_path):
        print(f"[ERROR] Index not found at '{args.index_path}'")
        print("        Run:  python cli.py index --dirs data/corpus")
        sys.exit(1)
    idx = InvertedIndex.load(args.index_path)
    engine = QueryEngine(idx)

    print(BANNER)
    print(f"Query      : {args.query}")
    print(f"Vector     : {args.vector.upper()}")
    print(f"Similarity : {args.sim.upper()}")
    print(f"Top-K      : {args.topk}")
    print(f"{'─'*60}")

    t0 = time.time()
    results = engine.search(args.query, vector_type=args.vector,
                            similarity=args.sim, top_k=args.topk)
    elapsed = (time.time() - t0) * 1000

    if not results:
        print("No results found.")
        return

    print(f"{'Rank':<5} {'Score':<14} {'File Path'}")
    print(f"{'─'*5} {'─'*14} {'─'*41}")
    for rank, (doc_id, path, score) in enumerate(results, 1):
        short = path if len(path) <= 50 else '...' + path[-47:]
        print(f"{rank:<5} {score:<14.6f} {short}")
    print(f"\n{len(results)} results in {elapsed:.1f}ms")


def cmd_stats(args):
    if not os.path.exists(args.index_path):
        print(f"[ERROR] Index not found at '{args.index_path}'")
        sys.exit(1)
    print(BANNER)
    idx = InvertedIndex.load(args.index_path)
    stats = idx.stats()
    size_mb = os.path.getsize(args.index_path) / (1024 * 1024)
    print(f"Index Statistics")
    print(f"{'─'*40}")
    print(f"  File              : {args.index_path} ({size_mb:.2f} MB)")
    print(f"  Total documents   : {stats['total_documents']:,}")
    print(f"  Unique terms      : {stats['total_terms']:,}")
    print(f"  Avg doc length    : {stats['avg_doc_length']:.1f} tokens")
    print(f"\nTop 10 most frequent terms:")
    for term, df in stats['top_terms']:
        print(f"    {term:<25} df={df:,}")


def cmd_demo(args):
    if not os.path.exists(args.index_path):
        print(f"[ERROR] Index not found. Run:  python cli.py index --dirs data/corpus")
        sys.exit(1)
    print(BANNER)
    idx = InvertedIndex.load(args.index_path)
    engine = QueryEngine(idx)
    stats = idx.stats()
    print(f"Loaded: {stats['total_documents']:,} documents | {stats['total_terms']:,} terms\n")
    print("Query syntax:")
    print("  machine learning          → keyword search")
    print('  "punjab university"       → phrase query')
    print("  pakistan cricket ^5       → proximity (within 5 words)")
    print("\nCommands: :vector [boolean|count|tfidf]  :sim [dot|cosine]  :topk N  :quit\n")

    vector_type = 'tfidf'
    similarity  = 'cosine'
    top_k       = 10

    while True:
        try:
            query = input(f"[{vector_type}/{similarity}/k={top_k}] query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not query:
            continue
        if query == ':quit':
            print("Goodbye.")
            break
        if query.startswith(':vector '):
            v = query.split()[1]
            if v in ('boolean', 'count', 'tfidf'):
                vector_type = v
                print(f"  → Vector type: {vector_type}")
            else:
                print("  Options: boolean, count, tfidf")
            continue
        if query.startswith(':sim '):
            s = query.split()[1]
            if s in ('dot', 'cosine'):
                similarity = s
                print(f"  → Similarity: {similarity}")
            else:
                print("  Options: dot, cosine")
            continue
        if query.startswith(':topk '):
            try:
                top_k = int(query.split()[1])
                print(f"  → Top-K: {top_k}")
            except ValueError:
                print("  Usage: :topk <number>")
            continue

        t0 = time.time()
        results = engine.search(query, vector_type=vector_type,
                                similarity=similarity, top_k=top_k)
        elapsed = (time.time() - t0) * 1000

        if not results:
            print("  → No results found.\n")
            continue

        print(f"\n  {'Rank':<5} {'Score':<14} {'File Path'}")
        print(f"  {'─'*5} {'─'*14} {'─'*40}")
        for rank, (doc_id, path, score) in enumerate(results, 1):
            short = path if len(path) <= 48 else '...' + path[-45:]
            print(f"  {rank:<5} {score:<14.6f} {short}")
        print(f"\n  {len(results)} result(s) in {elapsed:.1f}ms\n")


def main():
    parser = argparse.ArgumentParser(
        description='Desktop Keyword Search Engine',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--index-path', default='data/index.pkl',
                        help='Path to index file (default: data/index.pkl)')
    sub = parser.add_subparsers(dest='command')

    # index
    p = sub.add_parser('index', help='Build inverted index')
    p.add_argument('--dirs', nargs='+', required=True, help='Directories to index')
    p.add_argument('--no-stopwords', action='store_true')
    p.add_argument('--stemming', action='store_true')
    p.add_argument('--max-files', type=int, default=None)

    # search
    p = sub.add_parser('search', help='Search the index')
    p.add_argument('--query', '-q', required=True)
    p.add_argument('--vector', choices=['boolean', 'count', 'tfidf'], default='tfidf')
    p.add_argument('--sim', choices=['dot', 'cosine'], default='cosine')
    p.add_argument('--topk', type=int, default=10)

    # stats
    sub.add_parser('stats', help='Show index statistics')

    # demo
    sub.add_parser('demo', help='Interactive search demo')

    args = parser.parse_args()

    if   args.command == 'index':  cmd_index(args)
    elif args.command == 'search': cmd_search(args)
    elif args.command == 'stats':  cmd_stats(args)
    elif args.command == 'demo':   cmd_demo(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
