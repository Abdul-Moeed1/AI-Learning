from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit as st

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

st.title("☠️AskBuddy - AI QnA Bot")
st.markdown("My QnA bot with Langchain and Google Gen AI")

query = st.chat_input("Ask Query")
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    role = message["role"]
    content = message["content"]
    st.chat_message(role).markdown(content)


if(query):
    st.chat_message("user").markdown(query)
    st.session_state.messages.append({"role" : "user" , "content"  : query})
    res = llm.invoke(query)
    st.chat_message("ai").markdown(res.text)
    st.session_state.messages.append({"role" : "ai" , "content"  : res.text})