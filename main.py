from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_qdrant import QdrantVectorStore
from langchain_ollama import OllamaEmbeddings
from qdrant_client import QdrantClient
from langgraph.checkpoint.redis import RedisSaver
import streamlit as st

selected_collection = None

def get_collections() -> list[str]:
    """Get all collections used to find techniques"""
    print("Fetching collections...")
    client = QdrantClient(url="http://localhost:6333")
    return [ collection.name  for collection in client.get_collections().collections]

@tool("getPlayById")
def getPlayById(play_id: int) -> dict:
    """Get a play by its ID (numnber) in the Dussack section of Wiktenauer. 
    Example: getPlayById(1) gets the second play. Play ID numners start from 0"""
    print("Search for play ID:", play_id)
    client = QdrantClient(url="http://localhost:6333")
    try:
        results = client.query_points(collection_name=selected_collection, 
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
                                     collection_name=selected_collection,
                                     embedding=OllamaEmbeddings(model="mxbai-embed-large:latest"),
                                     content_payload_key="text")

    results = vector_store.similarity_search(query, k=3)
    return "\n\n".join([result.page_content for result in results])

@tool("find_similar_techniques")
def find_similar_techniques(play_id: int) -> list[dict]:
    """Find techniques similar to the given play ID in the Dussack section of Wiktenauer."""
    print(f"Finding techniques similar to play ID: {play_id}")
    client = QdrantClient(url="http://localhost:6333")
    try:
        results = client.query_points(collection_name=selected_collection, 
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
    print(f"Finding technique for query: {query}")
    client = QdrantClient(url="http://localhost:6333")
    vector_store = QdrantVectorStore(client=client,
                                     collection_name=collection,
                                     embedding=OllamaEmbeddings(model="mxbai-embed-large:latest"),
                                     content_payload_key="text")

    results = vector_store.similarity_search(query, k=1)
    return {"play_id": results[0].metadata["_id"], "text": results[0].page_content}

def find_all_ids()-> list[int]:
    client = QdrantClient(url="http://localhost:6333")
    try:
        points, _ = client.scroll(collection_name=selected_collection, limit=100)
        return [point.id for point in points]
    except Exception as e:
        print(f"Error occurred: {e}")
        return []

def generate_human_message(message: str):
    output=("human", message)
    return  output

def send_prompt(prompt: str, config: dict = {}):
    message = {"role": "user", "content": prompt}
    st.session_state.messages.append(message)
    result = agent.invoke({"messages": message}, config=config)
    #print ("Agent result:", result["messages"][-1].content)
    st.session_state.messages.append({"role": "assistant", "content": result["messages"][-1].content})

llm = ChatOllama(model="granite4:latest")

config = {"configurable": {"thread_id": "user_thread_2"}}

with RedisSaver.from_conn_string("redis://localhost:6379") as checkpointer:
    checkpointer.setup()
    
    st.title("Dussack Technique Finder")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "selected_collection" not in st.session_state:
        st.session_state.selected_collection = None

    with st.sidebar:
        clear = st.button("Clear conversation")
        if clear:
            st.session_state.messages = []
            st.session_state.selected_collection = None
            checkpointer.deleteThread("user_thread_2")

        st.title("Techniques")
        selected_collection = st.selectbox("Select a collection:", get_collections())
        st.session_state.selected_collection = selected_collection

        print("Selected collection:", selected_collection)

        agent = create_agent(llm,
                         tools=[getPlayById,search_dussack, find_similar_techniques, find_technique],
                         checkpointer=checkpointer,
                         system_prompt="You are an assistant for finding historical fencing techniques. " \
                         "You have access to a database of techniques from the Dussack section of Wiktenauer. " \
                         "Use the tools at your disposal to find techniques based on user queries. " \
                         "Always try to use the tools to find the most relevant techniques for the user's query." 
                    )

        all_ids = find_all_ids()
        option = st.selectbox("Explain the technique:", all_ids)

        selected_play =getPlayById.invoke({"play_id": option})
        st.json(selected_play)

        prompt = f"Explain the technique with the play ID {option} in step by step format like this: Person 1: doenst something, Person 2: does something etc."
        send_prompt(prompt,config)
        
    if prompt := st.chat_input("Message..."):
        send_prompt(prompt,config)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

