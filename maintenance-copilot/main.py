"""Command line:  python main.py ingest  |  python main.py"""
import sys

from pipeline import ask
from vector_store import build_index, ensure_index


def show(result):
    print("\nRETRIEVED CHUNKS")
    for i, c in enumerate(result["chunks"], 1):
        print(f"\n[{i}] {c['source']} (score {c['score']})\n{c['text']}")
    if result["safety"]:
        print("\nSAFETY FIRST (quoted from documents)")
        for s in result["safety"]:
            print(f"\n{s['text']}")
    print(f"\nANSWER\n{result['answer']}\n")


def main():
    if sys.argv[1:] == ["ingest"]:
        print(f"Indexed {build_index()} chunks.")
        return
    ensure_index()
    while question := input("\nQuestion (Enter to quit): ").strip():
        show(ask(question))


if __name__ == "__main__":
    main()
