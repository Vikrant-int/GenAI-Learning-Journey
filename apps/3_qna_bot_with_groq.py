from pathlib import Path
import os
import uuid

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
import streamlit as st

# Load .env from the project root (stable even when launched from another working directory).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def get_required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing {name}. Add it to your local .env file (see .env.example).")
    return value


def extract_text(content) -> str:
    """Extract displayable text from a LangChain message chunk."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = content.get("text")
        return text if isinstance(text, str) else ""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


try:
    groq_key = get_required_env("GROQ_API_KEY")
    serper_key = get_required_env("SERPER_API_KEY")
except RuntimeError as e:
    st.error(str(e))
    st.stop()

model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

try:
    llm = ChatGroq(model=model_name, api_key=groq_key, streaming=True)
    search = GoogleSerperAPIWrapper(serper_api_key=serper_key)
    tools = [search.run]

    if "memory" not in st.session_state:
        st.session_state.memory = MemorySaver()
    if "history" not in st.session_state:
        st.session_state.history = []
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())

    agent = create_agent(
        model=llm,
        tools=tools,
        checkpointer=st.session_state.memory,
        system_prompt="You are a amazing ai agent and can search on google as well",
    )
except Exception:
    st.error("Could not initialize the Groq Q&A agent. Check your configuration and try again.")
    st.stop()

#### Building Web Interface.....

st.subheader("QuickAnswer - Answers at the speed of thought")

for message in st.session_state.history:
    role = message["role"]
    content = message["content"]
    st.chat_message(role).markdown(content)

query = st.chat_input("Ask Anything?")
if query:
    st.chat_message("user").markdown(query)
    st.session_state.history.append({"role": "user", "content": query})

    try:
        response = agent.stream(
            {"messages": [{"role": "user", "content": query}]},
            {"configurable": {"thread_id": st.session_state.thread_id}},
            stream_mode="messages",
        )

        ai_container = st.chat_message("ai")
        with ai_container:
            block = st.empty()
            message = ""

            for chunk in response:
                if isinstance(chunk, (tuple, list)) and chunk:
                    content = chunk[0].content
                else:
                    content = getattr(chunk, "content", None)
                text = extract_text(content)
                if text:
                    message += text
                    block.write(message)
            st.session_state.history.append({"role": "ai", "content": message})
    except Exception:
        st.error("The Groq Q&A request failed. Please check your connection, API quota and try again.")
