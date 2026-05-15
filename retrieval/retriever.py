# Two retrieval modes:
#   Basic:    vector search only (fast, no extra API cost)
#   Reranked: vector search → Cohere reranker (slower, more precise)

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_chroma import Chroma
from langchain_core.documents import Document

from ingest.embedders import get_embedding_model, wrap_bge_query
from config import CONFIG


def get_vectorstore() -> Chroma:
    embedding_model = get_embedding_model(CONFIG["embedding_model"])

    vectorstore = Chroma(
        collection_name=CONFIG["collection_name"],
        embedding_function=embedding_model,
        persist_directory=CONFIG["persist_dir"],
    )

    count = vectorstore._collection.count()

    if count == 0:
        print(
            f"\n[ERROR] Collection '{CONFIG['collection_name']}' is empty.\n"
            f"  Run ingestion first:  python ingest/pipeline.py\n"
        )
        raise SystemExit(1)

    print(f"  Loaded collection '{CONFIG['collection_name']}' "
          f"({count:,} vectors)")

    return vectorstore


def retrieve(
    query: str,
    vectorstore: Chroma,
    top_k: int = None,
) -> list[Document]:
    
    top_k = top_k or CONFIG["top_k"]

    # OpenAI models: query passed through unchanged
    # BGE models: prefix prepended before embedding
    wrapped_query = wrap_bge_query(query, CONFIG["embedding_model"])

    docs = vectorstore.similarity_search(
        query=wrapped_query,
        k=top_k,
    )

    return docs


def retrieve_with_scores(
    query: str,
    vectorstore: Chroma,
    top_k: int = None,
) -> list[tuple[Document, float]]:
    top_k = top_k or CONFIG["top_k"]
    wrapped_query = wrap_bge_query(query, CONFIG["embedding_model"])

    docs_and_scores = vectorstore.similarity_search_with_score(
        query=wrapped_query,
        k=top_k,
    )

    # Chroma returns distance (lower = better) —> convert to similarity
    # similarity = 1 - distance for cosine distance
    docs_and_similarities = [
        (doc, round(1 - score, 4))
        for doc, score in docs_and_scores
    ]

    return docs_and_similarities


def rerank(
    query: str,
    docs: list[Document],
    top_n: int = None,
) -> list[Document]:
    top_n = top_n or CONFIG["rerank_top_n"]

    try:
        from langchain_cohere import CohereRerank
        from langchain.retrievers import ContextualCompressionRetriever
    except ImportError:
        print(
            "\n[ERROR] langchain-cohere not installed.\n"
            "  pip install langchain-cohere\n"
            "  Or set rerank=False in config.py\n"
        )
        raise

    if not os.getenv("COHERE_API_KEY"):
        print(
            "\n[ERROR] COHERE_API_KEY not set.\n"
            "  Add it to .env or set rerank=False in config.py\n"
        )
        raise SystemExit(1)

    compressor = CohereRerank(
        model="rerank-english-v3.0",
        top_n=top_n,
    )

    # CohereRerank expects plain text strings
    texts = [doc.page_content for doc in docs]
    reranked = compressor.rerank(
        query=query,
        documents=texts,
    )

    # Map reranked results back to original Document objects
    reranked_docs = [docs[r.index] for r in reranked]
    return reranked_docs


def get_relevant_chunks(
    query: str,
    vectorstore: Chroma,
) -> list[Document]:
    
    candidates = retrieve(query, vectorstore, top_k=CONFIG["top_k"])

    if CONFIG["rerank"]:
        print(f"  Reranking {len(candidates)} candidates "
              f"→ top {CONFIG['rerank_top_n']}...")
        return rerank(query, candidates, top_n=CONFIG["rerank_top_n"])

    # No reranking — return top_n from vector search directly
    top_n = CONFIG.get("rerank_top_n", 5)
    return candidates[:top_n]



# testing 
def inspect_retrieval(
    query: str,
    vectorstore: Chroma,
    top_k: int = 10,
) -> None:
    print(f"\n{'='*60}")
    print(f"Query: '{query}'")
    print(f"Model: {CONFIG['embedding_model']} | "
          f"Collection: {CONFIG['collection_name']}")
    print(f"{'='*60}\n")

    docs_and_scores = retrieve_with_scores(query, vectorstore, top_k=top_k)

    for i, (doc, score) in enumerate(docs_and_scores, start=1):
        meta = doc.metadata
        preview = doc.page_content[:200].replace("\n", " ")

        print(f"[{i:02d}] Score: {score:.4f}")
        print(f"     Source: {meta.get('source', 'unknown')}")
        print(f"     Chunk:  {meta.get('chunk_index', '?')+1}"
              f"/{meta.get('total_chunks', '?')} "
              f"({meta.get('char_count', '?')} chars)")
        print(f"     Text:   {preview}...")
        print()



if __name__ == "__main__":

    print("\nLoading vectorstore...")
    vs = get_vectorstore()

    # Test queries covering different retrieval challenge types
    test_queries = [
        # Semantic — should favour dense embedding match
        "what are the tradeoffs between different retrieval approaches?",

        # Exact term — tests whether BM25 would help
        "text-embedding-ada-002",

        # Vague — tests whether HyDE would help
        "what goes wrong with basic RAG?",
    ]

    for query in test_queries:
        inspect_retrieval(query, vs, top_k=5)

    print("\nRetriever working correctly.")
    print("Next: run app.py to use it interactively")