from pathlib import Path
import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit as st

# Load .env from the project root (stable even when launched from another working directory).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

st.title("🤖 AskBuddy – AI QnA Bot")
st.markdown("My QnA Bot with LangChain and Google Gemini !")

api_key = os.getenv("GOOGLE_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    role = message.get("role", "assistant")
    content = message.get("content", "")
    st.chat_message(role).markdown(content)

query = st.chat_input("Ask anything?")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    st.chat_message("user").markdown(query)

    if not api_key:
        error_msg = "Missing GOOGLE_API_KEY. Add it to your local .env file (see .env.example) and restart the app."
        st.chat_message("assistant").error(error_msg)
        st.session_state.messages.append({"role": "assistant", "content": error_msg})
    else:
        try:
            llm = ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key)
            res = llm.invoke(st.session_state.messages)
            answer = res.text if isinstance(res.text, str) and res.text.strip() else str(res.content)
            st.chat_message("assistant").markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as e:
            error_msg = f"Sorry, I couldn't complete that request: {type(e).__name__}. Please check your API key/model and try again."
            st.chat_message("assistant").error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
