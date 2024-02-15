"""CLI for indexing docs and asking questions."""

from __future__ import annotations

import argparse
import json

from src.index import build_vectorstore
from src.rag import ask


def main() -> None:
    parser = argparse.ArgumentParser(description="Local PDF RAG (LangChain + Chroma)")
    sub = parser.add_subparsers(dest="command", required=True)

    index_cmd = sub.add_parser("index", help="Build vector index from data/docs")
    index_cmd.add_argument("--docs", default="data/docs")
    index_cmd.add_argument("--store", default="vectorstore")

    ask_cmd = sub.add_parser("ask", help="Ask a question against the index")
    ask_cmd.add_argument("question")
    ask_cmd.add_argument("--store", default="vectorstore")

    args = parser.parse_args()
    if args.command == "index":
        build_vectorstore(args.docs, args.store)
        print(f"Indexed documents into {args.store}")
    elif args.command == "ask":
        print(json.dumps(ask(args.question, args.store), indent=2))


if __name__ == "__main__":
    main()
