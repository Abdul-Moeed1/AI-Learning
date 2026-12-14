from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit as st

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

st.title("☠️AskBuddy - AI QnA Bot")
st.markdown("My QnA bot with Langchain and Google Gen AI")