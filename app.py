import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
import chromadb
import io
import requests

# ---------------------------------------------------------------
# Page configuration (must be the first Streamlit command)
# ---------------------------------------------------------------
st.set_page_config(
    page_title="AI Document Assistant | Istanbul Atlas University",
    page_icon="🎓",
    layout="wide",
)

# ---------------------------------------------------------------
# Atlas University inspired theme (navy blue + red accent)
# Change these hex values if you want to match the logo exactly
# ---------------------------------------------------------------
NAVY = "#0B2A5B"
NAVY_DARK = "#061B3F"
RED = "#C8102E"
LIGHT_BG = "#F4F7FB"
WHITE = "#FFFFFF"
TEXT = "#1B2430"

st.markdown(
    f"""
<style>
    .stApp {{
        background-color: {LIGHT_BG};
        color: {TEXT};
    }}

    /* Hide default Streamlit chrome */
    #MainMenu, footer {{ visibility: hidden; }}

    /* Hero header */
    .hero {{
        background: linear-gradient(135deg, {NAVY_DARK} 0%, {NAVY} 70%, #123C7F 100%);
        border-bottom: 5px solid {RED};
        border-radius: 16px;
        padding: 34px 40px;
        margin-bottom: 22px;
        box-shadow: 0 6px 18px rgba(11, 42, 91, 0.25);
    }}
    .hero h1 {{
        color: {WHITE};
        margin: 0 0 6px 0;
        font-size: 2.3rem;
        font-weight: 800;
    }}
    .hero h3 {{
        color: #D6E2F5;
        margin: 0 0 18px 0;
        font-size: 1.1rem;
        font-weight: 400;
    }}
    .hero .badge {{
        display: inline-block;
        background: {RED};
        color: {WHITE};
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 8px;
    }}
    .hero .meta {{
        color: #D6E2F5;
        font-size: 0.95rem;
        margin-top: 14px;
    }}

    /* Section titles */
    h2, h3 {{ color: {NAVY} !important; }}
    .section-title {{
        color: {NAVY};
        font-size: 1.4rem;
        font-weight: 700;
        border-left: 5px solid {RED};
        padding-left: 12px;
        margin: 10px 0 14px 0;
    }}

    /* Cards */
    .card {{
        background: {WHITE};
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 14px;
        border: 1px solid #DCE4F0;
        border-left: 5px solid {NAVY};
        box-shadow: 0 2px 8px rgba(11, 42, 91, 0.08);
    }}
    .card .rank {{
        color: {RED};
        font-weight: 700;
        font-size: 1rem;
        margin-bottom: 6px;
    }}
    .card .tags span {{
        display: inline-block;
        background: #E8EEF9;
        color: {NAVY};
        border-radius: 6px;
        padding: 3px 10px;
        font-size: 0.8rem;
        margin-right: 6px;
        margin-top: 10px;
        font-weight: 600;
    }}

    /* Buttons */
    .stButton > button {{
        background-color: {NAVY};
        color: {WHITE};
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.4rem;
        font-weight: 600;
        transition: all 0.2s ease;
    }}
    .stButton > button:hover {{
        background-color: {RED};
        color: {WHITE};
        transform: translateY(-1px);
    }}
    .stButton > button[kind="primary"] {{
        background-color: {RED};
    }}
    .stButton > button[kind="primary"]:hover {{
        background-color: {NAVY};
    }}

    /* Inputs */
    .stTextInput input {{
        border: 2px solid #C5D2E8;
        border-radius: 10px;
        padding: 10px 14px;
    }}
    .stTextInput input:focus {{
        border-color: {RED};
        box-shadow: 0 0 0 1px {RED};
    }}

    /* File uploader */
    [data-testid="stFileUploader"] section {{
        background: {WHITE};
        border: 2px dashed {NAVY};
        border-radius: 12px;
    }}

    /* Metric */
    [data-testid="stMetric"] {{
        background: {WHITE};
        border: 1px solid #DCE4F0;
        border-top: 4px solid {RED};
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 2px 8px rgba(11, 42, 91, 0.08);
    }}
    [data-testid="stMetricValue"] {{ color: {NAVY}; }}

    /* Sidebar */
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {NAVY_DARK} 0%, {NAVY} 100%);
    }}
    [data-testid="stSidebar"] * {{
        color: {WHITE} !important;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: rgba(255, 255, 255, 0.25);
    }}
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] [data-baseweb="select"] * {{
        color: {TEXT} !important;
    }}

    /* Answer card */
    .answer {{
        background: {WHITE};
        border-radius: 12px;
        padding: 20px 24px;
        margin: 14px 0 18px 0;
        border: 1px solid #DCE4F0;
        border-left: 6px solid {RED};
        box-shadow: 0 2px 10px rgba(11, 42, 91, 0.12);
    }}
    .answer .title {{
        color: {RED};
        font-weight: 800;
        margin-bottom: 8px;
    }}

    /* Expander */
    .streamlit-expanderHeader, [data-testid="stExpander"] summary {{
        color: {NAVY};
        font-weight: 600;
    }}

    /* Footer */
    .footer {{
        text-align: center;
        background: {NAVY_DARK};
        color: #D6E2F5;
        border-top: 4px solid {RED};
        border-radius: 12px;
        padding: 16px;
        margin-top: 30px;
        font-size: 0.9rem;
    }}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎓 Istanbul Atlas University")
    st.markdown("**Advanced Artificial Intelligence**")
    st.divider()
    st.markdown("### 📌 How it works")
    st.markdown(
        """
1. 📄 Upload a PDF  
2. ⚙️ Process the document  
3. 💬 Ask your question  
4. 🔍 Get the most relevant answers
"""
    )
    st.divider()
    st.markdown("### 🧠 Tech Stack")
    st.markdown(
        """
- Streamlit  
- LangChain Text Splitter  
- Sentence Transformers  
- ChromaDB
"""
    )
    st.divider()
    st.markdown("### ⚙️ Answer Generator (LLM)")
    provider = st.selectbox(
        "Provider",
        ["Claude (Anthropic API)", "Ollama (free, local)"],
    )
    if provider.startswith("Claude"):
        api_key = st.text_input("Anthropic API Key", type="password")
        model_name = st.text_input("Model", value="claude-haiku-5-5")
    else:
        api_key = ""
        model_name = st.text_input("Ollama model", value="llama3.2")
    st.divider()
    st.caption("Developed by Shahid Khan")

# ---------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------
st.markdown(
    """
<div class="hero">
    <h1>🤖 AI Document Assistant</h1>
    <h3>RAG-Based Intelligent Document Question Answering System</h3>
    <span class="badge">RAG</span>
    <span class="badge">ChromaDB</span>
    <span class="badge">Embeddings</span>
    <div class="meta">
        <b>Developed by:</b> Shahid Khan &nbsp;|&nbsp;
        Advanced Artificial Intelligence Project &nbsp;|&nbsp;
        Istanbul Atlas University
    </div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------
# Resources
# ---------------------------------------------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def get_chroma_client():
    return chromadb.PersistentClient(path="./chroma_db")


SYSTEM_PROMPT = (
    "You are a helpful document assistant. Answer the user's question using ONLY "
    "the provided context from their document. If the answer is not in the context, "
    "say that you could not find it in the document. Be clear and concise, and "
    "reply in the same language as the question."
)


def generate_answer(question, context_chunks):
    """Generation step: send retrieved chunks + question to an LLM."""
    context = "\n\n---\n\n".join(context_chunks)
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    if provider.startswith("Claude"):
        if not api_key:
            raise ValueError("Please enter your Anthropic API key in the sidebar.")
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model_name,
                "max_tokens": 1024,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["content"][0]["text"]

    # Ollama (runs locally, free)
    r = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


# ---------------------------------------------------------------
# Step 1: Upload & process
# ---------------------------------------------------------------
st.markdown('<div class="section-title">📄 Step 1: Upload Your Document</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload your PDF document", type=["pdf"])

if uploaded_file is not None:

    st.success("PDF uploaded successfully!")

    if st.button("⚙️ Process Document", type="primary"):

        with st.spinner("Extracting PDF text..."):
            pdf_reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
            documents = []

            for page_number, page in enumerate(pdf_reader.pages, start=1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    documents.append(
                        Document(
                            page_content=page_text,
                            metadata={
                                "source": uploaded_file.name,
                                "page": page_number,
                            },
                        )
                    )

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        chunks = splitter.split_documents(documents)

        col1, col2 = st.columns(2)
        col1.metric("📑 Total pages", len(pdf_reader.pages))
        col2.metric("🧩 Total chunks", len(chunks))

        if not chunks:
            st.error("No readable text found in this PDF.")
            st.stop()

        with st.spinner("Generating embeddings..."):
            model = load_embedding_model()
            texts = [chunk.page_content for chunk in chunks]
            embeddings = model.encode(texts, show_progress_bar=False).tolist()

        with st.spinner("Saving vectors in ChromaDB..."):
            client = get_chroma_client()
            collection_name = "shahid_documents"

            existing = [c.name for c in client.list_collections()]
            if collection_name in existing:
                client.delete_collection(collection_name)

            collection = client.create_collection(
                name=collection_name,
                metadata={"description": "Shahid Khan RAG documents"},
            )

            collection.add(
                ids=[f"chunk_{i}" for i in range(len(chunks))],
                documents=texts,
                embeddings=embeddings,
                metadatas=[chunk.metadata for chunk in chunks],
            )

        st.session_state.collection_ready = True

        st.success("Embeddings generated and all vectors stored in ChromaDB!")
        st.metric("🗄️ Total vectors stored", len(chunks))
        st.caption("Vector database location: ./chroma_db")

        with st.expander("👀 View Text Chunks"):
            for i, chunk in enumerate(chunks[:5]):
                st.markdown(
                    f"""
<div class="card">
    <div class="rank">Chunk {i + 1}</div>
    {chunk.page_content}
    <div class="tags"><span>Page {chunk.metadata['page']}</span></div>
</div>
""",
                    unsafe_allow_html=True,
                )

# ---------------------------------------------------------------
# Step 2: Ask questions
# ---------------------------------------------------------------
st.divider()
st.markdown('<div class="section-title">💬 Step 2: Ask Your Question</div>', unsafe_allow_html=True)

if st.session_state.get("collection_ready", False):

    question = st.text_input(
        "Ask something about your PDF:",
        placeholder="e.g. What is the main topic of this document?",
    )

    if st.button("🔍 Search Relevant Information"):

        if question.strip():

            with st.spinner("Searching relevant information..."):
                model = load_embedding_model()
                query_embedding = model.encode([question]).tolist()[0]

                client = get_chroma_client()
                collection = client.get_collection("shahid_documents")

                results = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=5,
                )

            docs = results["documents"][0]

            with st.spinner("Generating answer..."):
                try:
                    answer = generate_answer(question, docs)
                    st.markdown(
                        '<div class="answer"><div class="title">🤖 Answer</div></div>',
                        unsafe_allow_html=True,
                    )
                    st.write(answer)
                except Exception as e:
                    st.error(f"Could not generate an answer: {e}")

            st.markdown("#### 📚 Sources used")

            for i, text in enumerate(docs):
                metadata = results["metadatas"][0][i]
                distance = results["distances"][0][i]

                st.markdown(
                    f"""
<div class="card">
    <div class="rank">🏅 Result {i + 1}</div>
    {text}
    <div class="tags">
        <span>📄 {metadata['source']}</span>
        <span>Page {metadata['page']}</span>
        <span>Distance {distance:.4f}</span>
    </div>
</div>
""",
                    unsafe_allow_html=True,
                )
        else:
            st.warning("Please enter a question.")

else:
    st.info("Please upload a PDF and click **Process Document** first.")

# ---------------------------------------------------------------
# Footer
# ---------------------------------------------------------------
st.markdown(
    """
<div class="footer">
    Developed by <b>Shahid Khan</b> &nbsp;|&nbsp; Advanced AI &nbsp;|&nbsp; Istanbul Atlas University
</div>
""",
    unsafe_allow_html=True,
)
