# Local PDF RAG with LangChain

Indiana University **MS Data Science** project (Spring 2024). Early **retrieval-augmented generation (RAG)** stack using the 2024 trend of LangChain + local embeddings + vector stores.

## Overview

Index PDF or text notes into **ChromaDB**, retrieve relevant chunks with **sentence-transformers** embeddings, and answer questions with a small local **Hugging Face** text-generation model via LangChain's `RetrievalQA` chain.

This repo mirrors the architecture pattern used in later portfolio work ([enterprise-RAG-agent](https://github.com/nitishp54/enterprise-RAG-agent)), but stays coursework-sized and fully local (no paid API required).

## Tech Stack

| Layer | Tools |
|-------|-------|
| Orchestration | LangChain |
| Vector DB | ChromaDB |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| LLM | Hugging Face Transformers (default: flan-t5-small) |
| Documents | PyPDF, plain text |

## Project Structure

```
2024_1st/
├── data/docs/             # Source .txt / .pdf files
├── vectorstore/           # Persisted Chroma index (after index)
├── src/
│   ├── index.py           # Chunk + embed + persist
│   ├── rag.py             # RetrievalQA chain
│   └── cli.py             # index / ask commands
├── tests/test_index.py
├── requirements.txt
└── README.md
```

## Getting Started

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.cli index --docs data/docs
python -m src.cli ask "What is retrieval-augmented generation?"
pytest -q
```

Optional: set a different local model via `LOCAL_LLM` env var (must be a Hugging Face text2text or causal model your machine can load).

## Design Notes

- **Chunk size 500 / overlap 80** balances context vs. retrieval precision on short notes.
- **Top-k=3** retrieval keeps answers grounded in a small evidence set.
- Swap the generator for OpenAI/Ollama in a fork; the indexing layer stays the same.

## Course Context

Second-year MS electives on NLP and applied AI (2024 RAG wave).

## License

MIT

## Author

Nitish Pawale · [GitHub](https://github.com/nitishp54) · [LinkedIn](https://www.linkedin.com/in/nitish-sanjay-pawale-/)
