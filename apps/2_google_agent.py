from pathlib import Path
import os

from dotenv import load_dotenv
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver

# Load .env from the project root (stable even when launched from another working directory).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def get_required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing {name}. Add it to your local .env file (see .env.example).")
    return value


def main():
    groq_key = get_required_env("GROQ_API_KEY")
    serper_key = get_required_env("SERPER_API_KEY")

    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    model = ChatGroq(model=model_name, api_key=groq_key)
    search = GoogleSerperAPIWrapper(serper_api_key=serper_key)
    memory = MemorySaver()

    agent = create_agent(
        model=model,
        tools=[search.run],
        checkpointer=memory,
        system_prompt="You are an agent that can search Google for current information when needed.",
    )

    print(f"Google Search Agent ready (model: {model_name}). Type 'quit' to exit.")
    while True:
        try:
            query = input("User: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGood Bye")
            break

        if not query:
            continue
        if query.lower() in {"quit", "exit"}:
            print("Good Bye")
            break

        try:
            res = agent.invoke(
                {"messages": [{"role": "user", "content": query}]},
                {"configurable": {"thread_id": "1"}},
            )
            print("AI:", res["messages"][-1].content)
        except Exception as e:
            print(f"Error: {type(e).__name__}: {e}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Startup error: {e}")
