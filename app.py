#   streamlit run app.py

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage

from retrieval.retriever import get_vectorstore, get_relevant_chunks, retrieve_with_scores
from ingest.embedders import wrap_bge_query
from config import CONFIG, EXPERIMENT_LABEL

st.set_page_config(
    page_title="RAG Knowledge Base",
    page_icon="🔍",
    layout="wide",
)

@st.cache_resource
def load_vectorstore():
    """Load Chroma vectorstore — cached across reruns."""
    return get_vectorstore()


@st.cache_resource
def load_llm():
    """Load LLM — cached across reruns."""
    return ChatOpenAI(
        model=CONFIG["llm_model"],
        temperature=CONFIG["llm_temperature"],
    )


vectorstore = load_vectorstore()
llm = load_llm()


with st.sidebar:
    st.title("🧪 Experiment")
    st.caption(EXPERIMENT_LABEL)

    st.divider()

    # Active config display
    st.subheader("Active Config")
    config_display = {
        "Strategy":    CONFIG["chunking_strategy"],
        "Chunk size":  f"{CONFIG['chunk_size']} chars",
        "Overlap":     f"{CONFIG['chunk_overlap']} chars",
        "Model":       CONFIG["embedding_model"],
        "Reranking":   "On" if CONFIG["rerank"] else "Off",
        "Top K":       CONFIG["top_k"],
        "LLM":         CONFIG["llm_model"],
        "Collection":  CONFIG["collection_name"],
    }
    for key, value in config_display.items():
        st.write(f"**{key}:** {value}")

    st.divider()

    # Chunk count
    chunk_count = vectorstore._collection.count()
    st.metric("Indexed chunks", f"{chunk_count:,}")

    st.divider()

    # Test queries — click to populate the chat input
    st.subheader("Test Queries")
    st.caption("Click to copy, then paste into chat")

    test_queries = [
        "what are the tradeoffs of different retrieval approaches?",
        "how do embedding models capture meaning?",
        "text-embedding-ada-002",
        "what goes wrong with basic RAG?",
        "compare ANN algorithms for vector search",
        "how does BM25 differ from semantic search?",
    ]

    for q in test_queries:
        st.code(q, language=None)

    st.divider()

    # Clear chat history
    if st.button("Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.session_state.retrieved_chunks = {}
        st.rerun()


st.title("📚 RAG Knowledge Base")
st.caption(
    f"Chatting over {chunk_count:,} chunks · "
    f"{CONFIG['chunking_strategy']} chunking · "
    f"{CONFIG['embedding_model']} embeddings"
)

# Initialise session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "retrieved_chunks" not in st.session_state:
    st.session_state.retrieved_chunks = {}


def _render_retrieved_chunks(chunks_with_scores: list[tuple]) -> None:
    """Render retrieved chunks in an expandable section."""
    with st.expander(
        f"📄 Retrieved {len(chunks_with_scores)} chunks — click to inspect",
        expanded=False
    ):
        for j, (doc, score) in enumerate(chunks_with_scores, start=1):
            meta = doc.metadata
            source = meta.get("source", "unknown")
            domain = meta.get("domain", source)
            chunk_idx = meta.get("chunk_index", "?")
            total = meta.get("total_chunks", "?")
            char_count = meta.get("char_count", "?")
            strategy = meta.get("chunking_strategy", "?")

            # Score colour — calibrated for text-embedding-3-small cosine similarity.
            # Short queries naturally produce lower scores (0.3-0.5 is normal).
            # What matters is relative ranking, not absolute value.
            if score >= 0.55:
                score_color = "green"
            elif score >= 0.35:
                score_color = "orange"
            else:
                score_color = "red"

            col1, col2 = st.columns([3, 1])

            with col1:
                st.markdown(
                    f"**Chunk {j}** · "
                    f"[{domain}]({source}) · "
                    f"Chunk {int(chunk_idx)+1}/{total} · "
                    f"{char_count} chars · "
                    f"Strategy: {strategy}"
                )

            with col2:
                st.markdown(
                    f"**:{score_color}[Score: {score:.4f}]**"
                )

            st.text_area(
                label=f"chunk_{j}_content",
                value=doc.page_content,
                height=120,
                disabled=True,
                label_visibility="collapsed",
                key=f"chunk_text_{id(doc)}_{j}"
            )

            if j < len(chunks_with_scores):
                st.divider()


for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.write(message["content"])

        if message["role"] == "assistant" and i in st.session_state.retrieved_chunks:
            chunks = st.session_state.retrieved_chunks[i]
            _render_retrieved_chunks(chunks)


def generate_answer(
    query: str,
    docs_with_scores: list[tuple],
) -> str:
    """
    Generate an answer using retrieved chunks as context.

    System prompt instructs the LLM to stay within the context —
    faithfulness constraint from Module 6.

    Args:
        query:            The user's question
        docs_with_scores: Retrieved (Document, score) tuples

    Returns:
        The LLM's answer as a string
    """
    # Assemble context from retrieved chunks
    context_parts = []
    for i, (doc, score) in enumerate(docs_with_scores, start=1):
        source = doc.metadata.get("source", "unknown")
        context_parts.append(
            f"[Source {i}: {source}]\n{doc.page_content}"
        )
    context = "\n\n---\n\n".join(context_parts)

    # Build conversation history for multi-turn context
    history = ""
    if len(st.session_state.messages) > 1:
        recent = st.session_state.messages[-4:-1]  # last 2 turns
        history = "\n".join(
            f"{m['role'].upper()}: {m['content']}"
            for m in recent
        )

    prompt = f"""You are a helpful assistant that answers questions about AI, 
machine learning, and retrieval-augmented generation.

Answer the question using ONLY the provided context below.
If the answer is not in the context, say "I couldn't find information 
about that in the indexed articles." Do not use your general knowledge.

Always cite which source your answer comes from.

{f"Recent conversation:{chr(10)}{history}{chr(10)}" if history else ""}

Context:
{context}

Question: {query}

Answer:"""

    response = llm.invoke(prompt)
    return response.content


if query := st.chat_input("Ask anything about your saved articles..."):

    # Add user message to history
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    # Display user message
    with st.chat_message("user"):
        st.write(query)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant chunks..."):
            # Get chunks with scores for display
            docs_with_scores = retrieve_with_scores(
                query=query,
                vectorstore=vectorstore,
                top_k=CONFIG["top_k"],
            )

            # Apply reranking if configured
            if CONFIG["rerank"]:
                from retrieval.retriever import rerank
                docs = [doc for doc, _ in docs_with_scores]
                reranked_docs = rerank(query, docs, CONFIG["rerank_top_n"])
                # Re-pair with scores for display
                score_map = {id(doc): score for doc, score in docs_with_scores}
                docs_with_scores = [
                    (doc, score_map.get(id(doc), 0.0))
                    for doc in reranked_docs
                ]
            else:
                # Take top_n without reranking
                top_n = CONFIG.get("rerank_top_n", 5)
                docs_with_scores = docs_with_scores[:top_n]

        with st.spinner("Generating answer..."):
            answer = generate_answer(query, docs_with_scores)

        # Display answer
        st.write(answer)

        # Display retrieved chunks inline
        _render_retrieved_chunks(docs_with_scores)

    # Save to session state
    msg_index = len(st.session_state.messages)
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
    st.session_state.retrieved_chunks[msg_index] = docs_with_scores