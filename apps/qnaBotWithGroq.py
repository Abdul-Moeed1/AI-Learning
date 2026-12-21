from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_community.utilities import GoogleSerperAPIWrapper
from langgraph.checkpoint.memory import MemorySaver
from langchain.agents import create_agent
import streamlit as st

llm = ChatGroq(model = "openai/gpt-oss-20b" , streaming=True)
search = GoogleSerperAPIWrapper()
if "memory" not in st.session_state:
    st.session_state.memory = MemorySaver()
    st.session_state.history = []

print(st.session_state.memory)

agent = create_agent(model = llm ,
                     tools= [search.run] , 
                     checkpointer= st.session_state.memory , 
                     system_prompt="You are an amazing ai agent that can use google search as well."
                     )

st.subheader("QuickAnswer - Answer at the speed of thought")

for message in st.session_state.history:
    st.chat_message(message["role"]).markdown(message["content"])

query = st.chat_input("Ask anything.")
if query:
    st.chat_message("user").markdown(query)
    st.session_state.history.append({"role" :"user" , "content" : query})

    res = agent.stream({"messages": {"role" :"user" , "content" : query}} , {"configurable": {"thread_id"  :"1"}} , stream_mode="messages")

    aiContainer = st.chat_message("assistant")

    message = ""

    with aiContainer:
        space = st.empty()
        for chunk in res:
            message = message  + chunk[0].content
            space.write(message)

        st.session_state.history.append({"role" :"assistant" , "content" : message})
  
