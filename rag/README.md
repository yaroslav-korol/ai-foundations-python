# RAG Tutorial with LangChain (v0.3)

This project demonstrates a Retrieval-Augmented Generation (RAG) workflow using LangChain version 0.3.x. It covers document/directory loading, splitting, embedding, vector storage, retrieval, and conversational question answering with local and cloud LLMs.

## Features
- Loads and splits PDF documents (one by one, or load all PDFs from directory - uncomment the relevant code block).
- Embeds text using local Ollama models or OpenAI
- Stores and retrieves document chunks with Chroma
- Supports similarity and MMR search
- Metadata-aware retrieval
- Contextual compression for efficient LLM calls
- Conversational QA with memory using LangGraph

## Requirements
- Python 3.12+
- LangChain v0.3.x and related packages (see `pyproject.toml`)
- Ollama (for local LLM/embedding)

## Usage
1. Install dependencies:
   ```bash
   # Using pip
   pip install -r rag/pyproject.toml
   # Or using uv (recommended)
   uv sync -p rag/pyproject.toml
   ```
2. Run the tutorial:
   ```bash
   # Using python
   python rag/rag_langchain_tutorial.py
   # Or using uv
   uv run rag/rag_langchain_tutorial.py
   ```

## Attention / Note
**This code is written for LangChain version 0.3.x.**
LangChain is evolving rapidly, and APIs may change in future releases. Some classes, methods, or workflows in this tutorial may be deprecated or incompatible with newer versions. Always check the official LangChain documentation for updates.

## References
- [LangChain Documentation](https://python.langchain.com/docs/)
- [Ollama](https://ollama.com/)
- [Chroma](https://docs.trychroma.com/)
