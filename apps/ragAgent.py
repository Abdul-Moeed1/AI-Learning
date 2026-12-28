from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import OpenAIEmbeddings 
from langchain_community.document_loaders import PyPDFLoader , PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st

if "documentUploaded" not in st.session_state:
    st.session_state.documentUploaded = False

if "agent" not in st.session_state:
    st.session_state.agent = None

if "vectorStore" not in st.session_state:
    st.session_state.vectorStore = None

if "messages" not in st.session_state:
    st.session_state.messages = []


def processDocument(path:str):

    # Loader
    loader = PyPDFDirectoryLoader(path=path)
    docs = loader.load()

    # splitter
    splitter = RecursiveCharacterTextSplitter(chunk_size = 1000 , chunk_overlap =200)
    data = splitter.split_documents(docs)

    # Vector embeddings and vector db
    embedding = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorDb = InMemoryVectorStore.from_documents(documents=data , embedding=embedding)

    # Agent
    llm  =  ChatGroq(model="openai/gpt-oss-20b")

    @tool
    def retrieve_context(query : str):
        """
            Retrieve the context from the documents according to the query.
        """
        docs = vectorDb.similarity_search(query=query , k=3)
        context = ""

        for doc in docs:
            context += doc.page_content + "\n\n"

        return context

    system_prompt = """You are a helpful assistant that answers questions using retrieved context. 
            My knowledge base consists of the details from the uploaded document. 
            ALWAYS use the `retrieve_context` tool for questions requiring external knowledge."""

    memory = InMemorySaver()

    agent = create_agent(
        model=llm,
        tools=[retrieve_context],
        system_prompt=system_prompt,
        checkpointer=memory
    )

    st.session_state.agent = agent
    st.session_state.documentUploaded = True

# Upload UI
if not st.session_state.documentUploaded:
    uploaded = st.file_uploader(label="Select PDF file" , accept_multiple_files=True , type=["pdf"])
    if uploaded : 
        with st.spinner("Processing..."):
            path = "./doc_files/"
            for file in uploaded:
                with open(path + file.name , "wb") as f:
                    f.write(file.getvalue())

            processDocument(path=path)
            st.rerun()


# Chat UI
if st.session_state.documentUploaded and st.session_state.agent:

    for message in st.session_state.messages:
        st.chat_message(message["role"]).markdown(message["content"])

    query = st.chat_input("Ask anything about uploaded documents....")
    if query:
        st.chat_message("user").markdown(query)
        st.session_state.messages.append({"role":"user" , "content" : query})
        response = st.session_state.agent.invoke({"messages" : [{"role":"user" , "content" : query} ]} , {
            "configurable"  :{"thread_id"  : 1}
        })

        answer =  response["messages"][-1].content
        st.session_state.messages.append({"role":"ai" , "content" : answer})
        st.chat_message("ai").markdown(answer)
