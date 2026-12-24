# GenAI Learning Journey (Python + LangChain)

This repository is my personal learning workspace for building Generative AI applications with Python and LangChain. It contains the notebooks and small apps I built while practicing core GenAI concepts step by step.

> **Note:** This is a personal learning repository, not an official course repository.

## Reference Course

This learning work is inspired by the TechSimplus course:

- https://github.com/techsimpluslearning/Complete-GenAI-Course-Python-Langchain

I am using the course as a learning reference, but the code and progress in this repository reflect my own practice and implementation.

## What This Repository Contains

- **Jupyter notebooks** for concept-by-concept learning (LangChain basics, prompts/chains, memory, structured output, Ollama, Groq, streaming, agents, Google search agent, RAG document loading/splitting/embeddings, and a RAG AI agent over a local PDF).
- **Small Python apps** for hands-on practice (Gemini Q&A bot, CLI Google search agent, Groq Q&A web app, and SQL task agent).
- **Environment templates** (`.env.example`) and dependency pins (`requirements.txt`) for reproducible local setup.

## Tech Stack

- Python 3.12 (local validated environment)
- LangChain / LangChain Core
- Google Gemini via `langchain-google-genai` / `google-genai`
- Groq via `langchain-groq` (for Groq-based examples)
- Ollama via `langchain-ollama` (for local-model examples)
- Streamlit (for the web app UIs)
- Jupyter Notebook / IPykernel
- RAG/document helpers: `pypdf`, `beautifulsoup4`, `wikipedia`, `chardet`, `langchain-text-splitters`, `langchain-chroma`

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

The following are kept local and excluded from public publishing via `.gitignore`: `.env`, `venv/`, generated SQLite databases (`my_tasks.db`, `apps/my_tasks.db`, `notebooks/tasks.db`), the generated Chroma index (`notebooks/vector_db/`), the local placeholder notebooks/13_rag_based_pdf_qna_bot.ipynb and the incomplete `apps/5_rag_agent.py`, and the external `data/` assets described below.

## Existing Applications

| App | Status | Description | Notes |
|---|---|---|---|
| `apps/1_qna_chat_bot.py` | Implemented | Streamlit Q&A chatbot using Google Gemini + LangChain | Requires `GOOGLE_API_KEY` (and optional `GEMINI_MODEL`). Live Gemini response depends on your API/network availability. |
| `apps/2_google_agent.py` | Implemented | CLI agent that uses Groq + Serper Google search tool | Requires `GROQ_API_KEY` and `SERPER_API_KEY`. Live Groq/Serper responses depend on your keys/network/service availability. |
| `apps/3_qna_bot_with_groq.py` | Implemented | Streamlit Q&A agent with Groq + Serper Google search and streaming replies | Requires `GROQ_API_KEY` and `SERPER_API_KEY`; optional `GROQ_MODEL` (default `openai/gpt-oss-20b`). Streams text chunks and keeps chat history in session state. |
| `apps/4_sql_agent.py` | Implemented | Streamlit SQL task-management agent over a local SQLite `tasks` table | Requires `GROQ_API_KEY`; optional `GROQ_MODEL`. Creates/uses `my_tasks.db` in the project root when the app starts. |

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
| 10 | `notebooks/10_rag_load_document.ipynb` | RAG document loading (text, PDF, web, Wikipedia) |
| 11 | `notebooks/11_rag_spliter.ipynb` | Text splitting for RAG |
| 12 | `notebooks/12_vector_embeddings.ipynb` | Embeddings and Chroma vector store |
| 14 | `notebooks/14_rag_ai_agent.ipynb` | RAG AI agent: Gemini embeddings + in-memory vector store + Groq tool-calling agent |

`notebooks/13_rag_based_pdf_qna_bot.ipynb` is an empty local placeholder, and `apps/5_rag_agent.py` is an incomplete work-in-progress (imports only); both are excluded from the public repository until they contain real, tested content.

### RAG AI Agent Notebook (`notebooks/14_rag_ai_agent.ipynb`)

This notebook answers questions about a local PDF by loading its pages, splitting them into overlapping chunks, embedding them with Gemini (`gemini-embedding-2`), storing them in an in-memory vector store, and exposing a `retriever_tool` to a Groq tool-calling agent.

Prerequisites and limitations:

- Keys in `.env`: `GOOGLE_API_KEY` (Gemini embeddings) and `GROQ_API_KEY` (Groq chat model). The setup cell checks for both without printing them.
- Dependencies from `requirements.txt`: `python-dotenv`, `langchain`, `langchain-community`, `langchain-text-splitters`, `langchain-google-genai`, `langchain-groq`, `pypdf`.
- Run from `notebooks/` and supply your own **synthetic or non-sensitive sample PDF** at `../data/medical_report.pdf`. The `data/` folder is local-only and must not be uploaded; clear notebook outputs before sharing so no document contents are published.
- `InMemoryVectorStore` does not persist across kernel restarts: re-run the loading, splitting, and embedding cells to rebuild it (which regenerates embeddings and uses API credits).
- `apps/5_rag_agent.py` is not a working application yet; it is excluded via `.gitignore`.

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
- `HUGGINGFACEHUB_API_TOKEN` (optional, listed in `.env.example` for token-based examples)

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

### QuickAnswer Groq Q&A Agent (Streamlit, Groq + Serper)

```powershell
.\venv\Scripts\python.exe -m streamlit run .\apps\3_qna_bot_with_groq.py
```

### TaskBot SQL Agent (Streamlit, Groq + SQLite)

```powershell
.\venv\Scripts\python.exe -m streamlit run .\apps\4_sql_agent.py
```

On first start, `apps/4_sql_agent.py` creates a local `my_tasks.db` (with a `tasks` table) in the project root. That database is ignored by Git and stays local.

## Running Notebooks

Open the notebooks in VS Code or Jupyter and run cells in order (top to bottom). Some notebooks require:

- A valid API key in `.env` (Gemini/Groq/Serper examples)
- Network access
- A local Ollama installation and a pulled model for `notebooks/5_ollama_app.ipynb`
- Local sample files under `data/` for `notebooks/10_rag_load_document.ipynb`, `notebooks/11_rag_spliter.ipynb`, and `notebooks/14_rag_ai_agent.ipynb` (`../data/speech.txt` and `../data/medical_report.pdf` relative to `notebooks/`)

### External Data Assets (Not Included in the Public Repository)

The `data/` folder contains course/external learning assets used by notebooks 10–11, notebook 14, and the SQL examples (`data_science_syllabus.pdf`, `employee_records.csv`, `medical_report.pdf`, `speech.txt`, `sql_prompt.txt`). These files are **not included** in the public repository and are ignored by `.gitignore` — in particular, `medical_report.pdf` contains sample personal/medical information that should not be republished. To run the file-loading cells locally, place your own **synthetic or non-sensitive** `speech.txt` and `medical_report.pdf` files in a local `data/` directory before running those cells, and clear notebook outputs before sharing. `notebooks/12_vector_embeddings.ipynb` writes its Chroma index into the ignored `notebooks/vector_db/` folder.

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
- [x] RAG document loading and text splitting
- [x] Vector embeddings and Chroma vector store
- [x] Streamlit Groq Q&A agent app
- [x] Streamlit SQL task agent app
- [x] RAG AI agent notebook (Groq + Gemini embeddings; code and setup validated offline, live run requires your own keys and PDF)

## Notes / Limitations

- This is a learning repository; examples may be simple and evolve over time.
- Live LLM/API integrations (Gemini, Groq, Serper) require valid credentials and network access.
- API availability/rate limits can cause temporary failures (for example model overload/503 responses).
- I do not claim every external integration is verified in every environment; run the setup steps and test with your own credentials.
- Generated local artifacts and external `data/` assets are excluded from the repository; see the sections above before running the RAG and SQL examples.

## Security

- Do not commit `.env` or any API keys.
- Use `.env.example` as a template only.
- Review notebook outputs before publishing to avoid accidentally exposing sensitive information.

## License

No license file has been added yet. If I decide to publish this repository publicly with a specific reuse policy, I will add an appropriate `LICENSE` file.
