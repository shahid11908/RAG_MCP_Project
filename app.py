import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
import chromadb
import io
import os

# Application configuration
st.set_page_config(
    page_title="AI Document Assistant | Shahid Khan",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Document Assistant")
st.subheader("RAG-Based Intelligent Document Question Answering System")

st.markdown("""
**Developed by: Shahid Khan**

Advanced Artificial Intelligence Project  
Istanbul Atlas University
""")

st.divider()

# Load embedding model
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

# Initialize ChromaDB
@st.cache_resource
def get_chroma_client():
    return chromadb.PersistentClient(
        path="./chroma_db"
    )

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    st.success("PDF uploaded successfully!")

    if st.button("Process Document", type="primary"):

        with st.spinner("Extracting PDF text..."):

            pdf_reader = PdfReader(
                io.BytesIO(uploaded_file.getvalue())
            )

            documents = []

            for page_number, page in enumerate(
                pdf_reader.pages, start=1
            ):
                page_text = page.extract_text() or ""

                if page_text.strip():
                    documents.append(
                        Document(
                            page_content=page_text,
                            metadata={
                                "source": uploaded_file.name,
                                "page": page_number
                            }
                        )
                    )

        # Create chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150
        )

        chunks = splitter.split_documents(documents)

        st.write("Total pages:", len(pdf_reader.pages))
        st.write("Total chunks:", len(chunks))

        if not chunks:
            st.error("No readable text found in this PDF.")
            st.stop()

        # Generate embeddings
        with st.spinner("Generating embeddings..."):

            model = load_embedding_model()

            texts = [
                chunk.page_content for chunk in chunks
            ]

            embeddings = model.encode(
                texts,
                show_progress_bar=False
            ).tolist()

        # Store embeddings in ChromaDB
        with st.spinner("Saving vectors in ChromaDB..."):

            client = get_chroma_client()

            collection_name = "shahid_documents"

            existing = [
                c.name for c in client.list_collections()
            ]

            if collection_name in existing:
                client.delete_collection(
                    collection_name
                )

            collection = client.create_collection(
                name=collection_name,
                metadata={
                    "description": "Shahid Khan RAG documents"
                }
            )

            collection.add(
                ids=[
                    f"chunk_{i}" for i in range(len(chunks))
                ],
                documents=texts,
                embeddings=embeddings,
                metadatas=[
                    chunk.metadata for chunk in chunks
                ]
            )

        st.session_state.collection_ready = True

        st.success("Embeddings generated successfully!")
        st.success("All vectors stored in ChromaDB!")

        st.metric("Total vectors stored", len(chunks))

        st.write("Vector database location: ./chroma_db")

        with st.expander("View Text Chunks"):
            for i, chunk in enumerate(chunks[:5]):
                st.markdown(f"**Chunk {i + 1}**")
                st.write(chunk.page_content)
                st.caption(
                    f"Page: {chunk.metadata['page']}"
                )

# Question and retrieval section
st.divider()
st.subheader("💬 Ask Your Question")

if st.session_state.get("collection_ready", False):

    question = st.text_input(
        "Ask something about your PDF:"
    )

    if st.button("Search Relevant Information"):

        if question.strip():

            with st.spinner("Searching relevant information..."):

                model = load_embedding_model()

                query_embedding = model.encode(
                    [question]
                ).tolist()[0]

                client = get_chroma_client()

                collection = client.get_collection(
                    "shahid_documents"
                )

                results = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=3
                )

            st.success("Relevant information retrieved!")

            for i, text in enumerate(
                results["documents"][0]
            ):

                metadata = results["metadatas"][0][i]
                distance = results["distances"][0][i]

                st.markdown(f"### Result {i + 1}")
                st.write(text)

                st.caption(
                    f"Source: {metadata['source']} | "
                    f"Page: {metadata['page']} | "
                    f"Distance: {distance:.4f}"
                )

        else:
            st.warning("Please enter a question.")

else:
    st.info(
        "Please upload a PDF and click Process Document first."
    )

st.divider()

st.caption(
    "Developed by Shahid Khan | "
    "Advanced AI | Istanbul Atlas University"
)