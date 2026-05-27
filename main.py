from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_qdrant import QdrantVectorStore
from langchain_ollama import OllamaEmbeddings
from qdrant_client import QdrantClient
from langgraph.checkpoint.redis import RedisSaver
import streamlit as st


@tool("getPlayById")
def getPlayById(play_id: int) -> dict:
    """Get a play by its ID (numnber) in the Dussack section of Wiktenauer. 
    Example: getPlayById(1) gets the second play. Play ID numners start from 0"""
    print("Search for play ID:", play_id)
    client = QdrantClient(url="http://localhost:6333")
    try:
        results = client.query_points(collection_name="dussack", 
                                  query=play_id, 
                                  limit=1, 
                                  with_payload=True)
        return {"play_id": play_id, "text": results.points[0].payload["text"]}
    except Exception as e:
        print(f"Error occurred: {e}")
        return {"play_id": play_id, "text": "Play not found"}

@tool("search_dussack")
def search_dussack(query: str) -> str:
    """Search for dussack techniques in the Dussack section of Wiktenauer."""
    print(f"Searching for: {query}")
    client = QdrantClient(url="http://localhost:6333")
    vector_store = QdrantVectorStore(client=client,
                                     collection_name="dussack",
                                     embedding=OllamaEmbeddings(model="mxbai-embed-large:latest"),
                                     content_payload_key="text")

    results = vector_store.similarity_search(query, k=3)
    return "\n\n".join([result.page_content for result in results])

@tool("find_similar_techniques")
def find_similar_techniques(play_id: int) -> list[dict]:
    """Find techniques similar to the given play ID in the Dussack section of Wiktenauer."""
    client = QdrantClient(url="http://localhost:6333")
    try:
        results = client.query_points(collection_name="dussack", 
                                  query=play_id, 
                                  limit=3, 
                                  with_payload=True)
    
        r  = [{"play_id": point.id, "text": point.payload["text"]} for point in results.points]
    except Exception as e:
        print(f"Error occurred: {e}")
        r = []
    return r

@tool("find_technique")
def find_technique(query: str) -> dict:
    """Find a technique in the Dussack section of Wiktenauer."""
    client = QdrantClient(url="http://localhost:6333")
    vector_store = QdrantVectorStore(client=client,
                                     collection_name="dussack",
                                     embedding=OllamaEmbeddings(model="mxbai-embed-large:latest"),
                                     content_payload_key="text")

    results = vector_store.similarity_search(query, k=1)
    return {"play_id": results[0].metadata["_id"], "text": results[0].page_content}

def generate_human_message(message: str):
    output=("human", message)
    return  output

llm = ChatOllama(model="qwen3-coder-next:cloud")

config = {"configurable": {"thread_id": "user_thread_1"}}

with RedisSaver.from_conn_string("redis://localhost:6379") as checkpointer:
    checkpointer.setup()
    agent = create_agent(llm,
                         tools=[getPlayById,search_dussack, find_similar_techniques, find_technique],
                         checkpointer=checkpointer)
    
    st.title("Dussack Technique Finder")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if prompt := st.chat_input("Message..."):
        message = {"role": "user", "content": prompt}
        st.session_state.messages.append(message)
        result = agent.invoke({"messages": message}, config=config)
        st.session_state.messages.append({"role": "assistant", "content": result["messages"][-1].content})

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

