import streamlit as st
import streamlit.components.v1 as components
from qdrant_client import QdrantClient
from pyvis.network import Network
import json

st.set_page_config(page_title="Qdrant Graph Explorer", layout="wide")

QDRANT_URL = "http://localhost:6333"
COLLECTION = "dussack"
TOP_K = 6

client = QdrantClient(url=QDRANT_URL)

st.sidebar.header("Graph Explorer")
query_id = st.sidebar.text_input("Seed Point ID (leave blank for random)")
top_k = st.sidebar.slider("Neighbours", 3, 20, TOP_K)
show_payload = st.sidebar.checkbox("Show payload on hover", value=True)

col_graph, col_data = st.columns([2, 1])

CLICK_JS = """
<script type="text/javascript">
  network.on("click", function(params) {
    if (params.nodes.length > 0) {
      var url = new URL(window.parent.location.href);
      url.searchParams.set("selected_node", String(params.nodes[0]));
      window.parent.location.href = url.toString();
    }
  });
</script>
"""


def build_graph(seed_id: str | None, k: int) -> tuple[str, dict]:
    net = Network(
        height="600px", width="100%",
        bgcolor="#0f1117", font_color="#ffffff",
        directed=False
    )
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=120)

    payloads = {}

    if seed_id:
        results = client.retrieve(
            collection_name=COLLECTION,
            ids=[seed_id],
            with_vectors=True,
            with_payload=True,
        )
        seed = results[0]
    else:
        scroll_result, _ = client.scroll(
            collection_name=COLLECTION,
            limit=1,
            with_vectors=True,
            with_payload=True,
        )
        seed = scroll_result[0]

    seed_id = str(seed.id)
    payloads[seed_id] = seed.payload

    net.add_node(
        seed_id,
        label=f"Point {seed_id[:6]}",
        color={"background": "#f5a623", "border": "#ff6b35"},
        size=20,
        title=json.dumps(seed.payload, indent=2) if show_payload else seed_id,
    )

    response = client.query_points(
        collection_name=COLLECTION,
        query=seed.vector,
        limit=k + 1,
        with_payload=True,
    )
    neighbours = [p for p in response.points if str(p.id) != seed_id][:k]

    for n in neighbours:
        nid = str(n.id)
        payloads[nid] = n.payload
        if show_payload and n.payload:
            label_text = next(
                (str(v)[:30] for v in n.payload.values() if isinstance(v, (str, int, float))),
                nid[:8],
            )
        else:
            label_text = nid[:8]

        net.add_node(
            nid,
            label=label_text,
            color={"background": "#00bfa5", "border": "#00e5cc"},
            size=14,
            title=json.dumps(n.payload, indent=2) if show_payload else nid,
        )
        net.add_edge(seed_id, nid, color="#444455", width=1.5)

    html = net.generate_html()
    html = html.replace("</body>", CLICK_JS + "</body>")
    return html, payloads


clicked_node = st.query_params.get("selected_node")

# Rebuild when: button pressed, first load, or a node was clicked
seed = clicked_node or query_id or None
prev_seed = st.session_state.get("last_seed")

if st.sidebar.button("Build Graph") or "graph_payloads" not in st.session_state or seed != prev_seed:
    with st.spinner("Querying Qdrant..."):
        try:
            html, payloads = build_graph(seed, top_k)
            st.session_state["graph_html"] = html
            st.session_state["graph_payloads"] = payloads
            st.session_state["last_seed"] = seed
        except Exception as e:
            st.error(f"Error: {e}")

with col_graph:
    st.subheader("Vector Neighbourhood Graph")
    if "graph_html" in st.session_state:
        components.html(st.session_state["graph_html"], height=620, scrolling=False)

with col_data:
    st.subheader("Point Payloads")
    if "graph_payloads" in st.session_state:
        payloads = st.session_state["graph_payloads"]
        keys = list(payloads.keys())
        default_index = keys.index(clicked_node) if clicked_node in keys else 0
        selected = st.selectbox("Select point", keys, index=default_index)
        if selected:
            st.json(payloads[selected])
