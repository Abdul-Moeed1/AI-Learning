from dotenv import load_dotenv
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

search = GoogleSerperAPIWrapper()

llm = ChatGroq(model = "openai/gpt-oss-20b")
agent = create_agent(model=llm , tools=[search .run] , system_prompt="You are an agent and can search for any question on google." ,  checkpointer=MemorySaver())

while True :
    query = input("User: ")
    if query.lower() in ["quit" , "stop" , "end"]:
        print("Ok goodbye 🖐️")
        break
    res = agent.invoke({"messages" : [{"role" : "user" , "content"  :query}]}, {"configurable" : {"thread_id" : "psl"}})
    print("AI: " , res["messages"][-1].content)