# GenAI Learning Journey (Python + LangChain)

This repository is my personal learning workspace for building Generative AI applications with Python and LangChain. It contains the notebooks and small apps I built while practicing core GenAI concepts step by step.

> **Note:** This is a personal learning repository, not an official course repository.

## Reference Course

This learning work is inspired by the TechSimplus course:

- https://github.com/techsimpluslearning/Complete-GenAI-Course-Python-Langchain

I am using the course as a learning reference, but the code and progress in this repository reflect my own practice and implementation.

## What This Repository Contains

- **Jupyter notebooks** for concept-by-concept learning (LangChain basics, prompts/chains, memory, structured output, Ollama, Groq, streaming, agents, Google search agent).
- **Small Python apps** for hands-on practice (Streamlit Q&A bot and a CLI Google search agent).
- **Environment templates** (`.env.example`) and dependency pins (`requirements.txt`) for reproducible local setup.

## Tech Stack

- Python 3.12 (local validated environment)
- LangChain / LangChain Core
- Google Gemini via `langchain-google-genai` / `google-genai`
- Groq via `langchain-groq` (for Groq-based examples)
- Ollama via `langchain-ollama` (for local-model examples)
- Streamlit (for the Q&A app UI)
- Jupyter Notebook / IPykernel

## Repository Structure

```text
gen_ai/
├── apps/                  # Small practice applications
├── notebooks/             # Learning notebooks (chronological)
├── .env.example           # Environment variable template (no real secrets)
├── .gitignore
├── requirements.txt
└── README.md
```

## Existing Applications

| App | Status | Description | Notes |
|---|---|---|---|
| `apps/1_qna_chat_bot.py` | Implemented | Streamlit Q&A chatbot using Google Gemini + LangChain | Requires `GOOGLE_API_KEY` (and optional `GEMINI_MODEL`). Live Gemini response depends on your API/network availability. |
| `apps/2_google_agent.py` | Implemented | CLI agent that uses Groq + Serper Google search tool | Requires `GROQ_API_KEY` and `SERPER_API_KEY`. Live Groq/Serper responses depend on your keys/network/service availability. |

## Existing Notebooks (Chronological)

| # | Notebook | Topic |
|---|---|---|
| 1 | `notebooks/1_basic_langchain_with_google_genai.ipynb` | Basic LangChain + Google Gemini setup and invocation |
| 2 | `notebooks/2_prompt_chains.ipynb` | Prompt templates and chains |
| 3 | `notebooks/3_basic_memory_with_langchain.ipynb` | Basic memory with LangChain |
| 4 | `notebooks/4_structured_output.ipynb` | Structured output |
| 5 | `notebooks/5_ollama_app.ipynb` | Local LLM usage with Ollama |
| 6 | `notebooks/6_groq_langchain.ipynb` | Groq with LangChain |
| 7 | `notebooks/7_streaming_response.ipynb` | Streaming responses |
| 8 | `notebooks/8_basic_agents.ipynb` | Basic agent/tool calling |
| 9 | `notebooks/9_google_search_agent.ipynb` | Google search agent (Serper) |

## Setup (Local)

### 1. Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can still run commands using:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Configure environment variables

1. Copy `.env.example` to `.env`.
2. Fill in the required keys for the notebook/app you want to run.
3. Keep `.env` local and private (never commit it).

Example keys used in this project:

- `GOOGLE_API_KEY` (Gemini notebooks/app)
- `GEMINI_MODEL` (optional, defaults are set in code/notebooks)
- `GROQ_API_KEY` (Groq notebook/app)
- `GROQ_MODEL` (optional)
- `SERPER_API_KEY` (Google search agent examples)
- `OLLAMA_MODEL` (optional, local Ollama notebook)

## Running the Apps

### Streamlit Q&A Bot (Gemini)

From the project root:

```powershell
.\venv\Scripts\python.exe -m streamlit run .\apps\1_qna_chat_bot.py
```

### Google Search Agent (CLI, Groq + Serper)

From the project root:

```powershell
.\venv\Scripts\python.exe .\apps\2_google_agent.py
```

Type `quit` or `exit` to stop the CLI agent.

## Running Notebooks

Open the notebooks in VS Code or Jupyter and run cells in order (top to bottom). Some notebooks require:

- A valid API key in `.env` (Gemini/Groq/Serper examples)
- Network access
- A local Ollama installation and a pulled model for `notebooks/5_ollama_app.ipynb`

Example Ollama setup for the default notebook model:

```powershell
ollama pull gemma3:1b
```

If you use a different local Ollama model, set `OLLAMA_MODEL` in `.env`.

## Learning Progress

- [x] Basic Gemini + LangChain invocation
- [x] Prompt templates and chains
- [x] Basic memory
- [x] Structured output
- [x] Ollama local model basics
- [x] Groq + LangChain basics
- [x] Streaming responses
- [x] Basic agents / tools
- [x] Google search agent (Serper)
- [ ] More apps and advanced lessons (to be added as I learn)

## Notes / Limitations

- This is a learning repository; examples may be simple and evolve over time.
- Live LLM/API integrations (Gemini, Groq, Serper) require valid credentials and network access.
- API availability/rate limits can cause temporary failures (for example model overload/503 responses).
- I do not claim every external integration is verified in every environment; run the setup steps and test with your own credentials.

## Security

- Do not commit `.env` or any API keys.
- Use `.env.example` as a template only.
- Review notebook outputs before publishing to avoid accidentally exposing sensitive information.

## License

No license file has been added yet. If I decide to publish this repository publicly with a specific reuse policy, I will add an appropriate `LICENSE` file.
