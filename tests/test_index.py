from pathlib import Path

from src.index import build_vectorstore


def test_build_vectorstore(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text("RAG uses retrieval plus generation.", encoding="utf-8")
    store_path = str(tmp_path / "store")
    store = build_vectorstore(str(docs), store_path)
    assert store._collection.count() > 0
