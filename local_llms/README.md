# Local LLMs with Ollama & LangChain

This project demonstrates how to run and interact with local Large Language Models (LLMs) using Ollama and LangChain in Python.

## Features
- Run local LLMs via Ollama (direct API and LangChain integration)
- Example code for generating responses with different models
- Includes a sample `Modelfile` for custom model setup
- Cheatsheet for common Ollama CLI commands

## Requirements
- Python 3.12+
- Ollama (installed and running)
- `langchain-ollama` and `ollama` Python packages (see `pyproject.toml`)

## Usage
1. Install dependencies:
   ```bash
   # Using pip
   pip install -r pyproject.toml
   # Or using uv (recommended)
   uv sync -p pyproject.toml
   ```
2. Start Ollama server (if not running):
   ```bash
   ollama serve
   ```
3. Run the example script:
   ```bash
   # Using python
   python local_llms_basics.py
   # Or using uv
   uv run local_llms_basics.py
   ```

## References
- [Ollama Documentation](https://ollama.com/)
- [LangChain Ollama](https://python.langchain.com/docs/integrations/llms/ollama)
- See `ollama_cheatsheet.md` for CLI and API usage tips

