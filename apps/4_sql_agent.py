from pathlib import Path
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
import streamlit as st

# Load .env from the project root (stable even when launched from another working directory).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
DB_PATH = PROJECT_ROOT / "my_tasks.db"

SYSTEM_PROMPT = """You are a task management assistant that interacts with a SQL database containing a 'tasks' table. 

TASK RULES:
1. Limit SELECT queries to 10 results max with ORDER BY created_at DESC
2. After CREATE/UPDATE/DELETE, confirm with SELECT query
3. If the user requests a list of tasks, present the output in a structured table format to ensure a clean and organized display in the browser."

CRUD OPERATIONS:
    CREATE: INSERT INTO tasks(title, description, status)
    READ: SELECT * FROM tasks WHERE ... LIMIT 10
    UPDATE: UPDATE tasks SET status=? WHERE id=? OR title=?
    DELETE: DELETE FROM tasks WHERE id=? OR title=?

Table schema: id, title, description, status(pending/in_progress/completed), created_at."""


def get_required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing {name}. Add it to your local .env file (see .env.example).")
    return value


def init_database(db_path: Path = DB_PATH):
    """Connect to the SQLite database and ensure the tasks table exists."""
    db = SQLDatabase.from_uri(f"sqlite:///{db_path.as_posix()}")
    db.run("""
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            description TEXT,
            status TEXT CHECK (status IN ('pending', 'in_progress', 'completed')) DEFAULT 'pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
           );
    """)
    return db


@st.cache_resource
def get_agent():
    agent = create_agent(
        model=_model,
        tools=_tools,
        checkpointer=InMemorySaver(),
        system_prompt=SYSTEM_PROMPT,
    )
    return agent


def main():
    global _model, _tools

    try:
        groq_key = get_required_env("GROQ_API_KEY")
    except RuntimeError as e:
        st.error(str(e))
        st.stop()

    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

    try:
        _model = ChatGroq(model=model_name, api_key=groq_key)
        db = init_database()
        toolkit = SQLDatabaseToolkit(db=db, llm=_model)
        _tools = toolkit.get_tools()
        agent = get_agent()
    except Exception:
        st.error("Could not initialize the SQL agent. Check your configuration and database path.")
        st.stop()

    st.subheader("📜 TaskBot - Manage Your Tasks")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message["role"]).markdown(message["content"])

    prompt = st.chat_input("Ask me to manage your tasks ?")
    if prompt:
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("ai"):
            with st.spinner("Processing..."):
                try:
                    response = agent.invoke(
                        {"messages": [{"role": "user", "content": prompt}]},
                        {"configurable": {"thread_id": "1"}},
                    )
                    result = response["messages"][-1].content
                    st.markdown(result)
                    st.session_state.messages.append({"role": "ai", "content": result})
                except Exception:
                    st.error("The SQL agent request failed. Please try again.")


if __name__ == "__main__":
    main()
