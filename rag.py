import requests
import bs4
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient 
from qdrant_client.models import Distance, VectorParams
from qdrant_client.models import PointStruct


def fetch_wiktenauer_page(page_name: str) -> bs4.BeautifulSoup:
    resp = requests.get(
        "https://wiktenauer.com/api.php",
        params={
            "action": "parse",
            "page": page_name,
            "prop": "text",
            "format": "json"
        }
    )
    html = resp.json()["parse"]["text"]["*"]
    return bs4.BeautifulSoup(html, "lxml")


def extract_translation_plays(soup: bs4.BeautifulSoup) -> list[dict]:
    plays = []

    span = soup.find("span", id="Dussack")
    parent_h3 = span.find_parent("h3")
    parent_div = parent_h3.find_parent("div")
    root = parent_div.find_parent("div")

    if not root:
        return plays

    for row in root.select("table tr"):
        cells = row.find_all("td")
        if len(cells) >= 3:
            translation = cells[2].get_text(separator=" ", strip=True)
            if translation:
                plays.append({"text": translation})
    return plays

def save_to_qdrant(embedded_plays: list[dict], collection_name: str = "dussack") -> None:
    client = QdrantClient(url="http://localhost:6333")
    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=len(embedded_plays[0]["vector"]), distance=Distance.COSINE),
    )
    points = [
        PointStruct(id=i, vector=item["vector"], payload={"text": item["text"]})
        for i, item in enumerate(embedded_plays)
    ]
    client.upsert(collection_name=collection_name, points=points)
    print(f"Saved {len(points)} points to collection '{collection_name}'")


def embedd_plays(plays: list[dict]) -> list[dict]:
    texts = [play["text"] for play in plays]
    embeddings = OllamaEmbeddings(model="mxbai-embed-large:latest")
    vectors = embeddings.embed_documents(texts)
    return [
        {"text": texts[i], "vector": vectors[i]}
        for i in range(len(texts))
    ]

soup = fetch_wiktenauer_page("Paulus_Hector_Mair")
plays = extract_translation_plays(soup)
vectors = embedd_plays(plays)
save_to_qdrant(vectors, "dussack")
