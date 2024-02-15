"""Build a local Chroma vector index from PDF documents."""

from __future__ import annotations

from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


def load_documents(docs_dir: str):
    paths = list(Path(docs_dir).glob("**/*"))
    documents = []
    for path in paths:
        if path.suffix.lower() == ".pdf":
            documents.extend(PyPDFLoader(str(path)).load())
        elif path.suffix.lower() == ".txt":
            documents.extend(TextLoader(str(path), encoding="utf-8").load())
    if not documents:
        raise FileNotFoundError(f"No .pdf or .txt files found in {docs_dir}")
    return documents


def build_vectorstore(docs_dir: str, persist_dir: str = "vectorstore") -> Chroma:
    docs = load_documents(docs_dir)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    store = Chroma.from_documents(chunks, embedding=embeddings, persist_directory=persist_dir)
    store.persist()
    return store
