# Flow:
#   1. Fetches all URLs defined in URLS list
#   2. Chunks each article using the strategy in config.py
#   3. Embeds each chunk using the model in config.py
#   4. Stores vectors + metadata in a Chroma collection


import sys
import os
import time

# make sure imports work when run from project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_chroma import Chroma
from langchain_core.documents import Document

from ingest.fetcher import fetch_articles, Article
from ingest.chunkers import get_chunker, inspect_chunks
from ingest.embedders import get_embedding_model
from config import CONFIG, EXPERIMENT_LABEL

# recommended URLs
URLS = [
    # Long, dense, well-structured
    "https://eugeneyan.com/writing/llm-experiments/",
    "https://lilianweng.github.io/posts/2019-01-31-lm/",

    # Conversational, uneven structure
    "https://simonwillison.net/2023/Oct/23/embeddings/",
    "https://simonwillison.net/2023/Aug/27/wordcamp-llms/",

    # Short, keyword-rich, exact terms
    "https://simonwillison.net/2023/Sep/4/llm-embeddings/",
    "https://simonwillison.net/2025/Apr/7/long-context-llm/",

    # Comparison / listicle style
    "https://www.zenml.io/blog/vector-databases-for-rag",
    "https://research.aimultiple.com/vector-database-for-rag/",
]



def run_ingestion(
    urls: list[str] = URLS,
    preview_chunks: bool = False,
) -> Chroma:
    
    start_time = time.time()

    print("\n" + "="*60)
    print("RAG Knowledge Base — Ingestion Pipeline")
    print("="*60)
    print(f"Experiment: {EXPERIMENT_LABEL}")
    print(f"Collection: {CONFIG['collection_name']}")
    print("="*60 + "\n")

    # Fetch Articles 
    print("\n[Step 1/4] Fetching articles...")
    articles = fetch_articles(urls)

    if not articles:
        print("[ERROR] No articles fetched. Check your URLs and network.")
        raise SystemExit(1)

    #chunking 
    print(f"\n[Step 2/4] Chunking with strategy='{CONFIG['chunking_strategy']}' "
          f"chunk_size={CONFIG['chunk_size']} "
          f"overlap={CONFIG['chunk_overlap']}...")

    chunker = get_chunker(
        strategy=CONFIG["chunking_strategy"],
        chunk_size=CONFIG["chunk_size"],
        chunk_overlap=CONFIG["chunk_overlap"],
    )

    all_documents = []

    for article in articles:
        chunks = chunker.split_text(article.content)

        # Optional: preview chunks for the first article
        if preview_chunks and article == articles[0]:
            inspect_chunks(
                text=article.content,
                strategy=CONFIG["chunking_strategy"],
                chunk_size=CONFIG["chunk_size"],
                chunk_overlap=CONFIG["chunk_overlap"],
            )

        # Wrap each chunk as a LangChain Document with metadata
        # Metadata is searchable and filterable in Chroma
        for i, chunk_text in enumerate(chunks):
            doc = Document(
                page_content=chunk_text,
                metadata={
                    "source": article.url,
                    "domain": article.domain,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "chunking_strategy": CONFIG["chunking_strategy"],
                    "chunk_size": CONFIG["chunk_size"],
                    "embedding_model": CONFIG["embedding_model"],
                    "char_count": len(chunk_text),
                    "word_count": len(chunk_text.split()),
                }
            )
            all_documents.append(doc)

        print(f"  {article.domain:<40} "
              f"{len(article.content):>8,} chars → {len(chunks):>4} chunks")

    total_chunks = len(all_documents)
    avg_chunk_size = sum(
        len(d.page_content) for d in all_documents
    ) // total_chunks

    print(f"\nTotal chunks: {total_chunks:,}")
    print(f"Avg chunk size: {avg_chunk_size:,} chars")

    #embedding 
    print(f"\n[Step 3/4] Loading embedding model '{CONFIG['embedding_model']}'...")
    embedding_model = get_embedding_model(CONFIG["embedding_model"])
    print(f"Model ready.")

    #Store in Chroma
    print(f"\n[Step 4/4] Embedding {total_chunks:,} chunks and storing "
          f"in collection '{CONFIG['collection_name']}'...")

    # Delete any existing collection first; prevents duplicate
    import chromadb
    _client = chromadb.PersistentClient(path=CONFIG["persist_dir"])
    try:
        _client.delete_collection(CONFIG["collection_name"])
        print(f"  Cleared existing collection '{CONFIG['collection_name']}'")
    except Exception:
        pass  # collection didn't exist yet

    vectorstore = Chroma.from_documents(
        documents=all_documents,
        embedding=embedding_model,
        collection_name=CONFIG["collection_name"],
        persist_directory=CONFIG["persist_dir"],
        collection_metadata={"hnsw:space": "cosine"},
    )

   
    # Summary
    elapsed = time.time() - start_time

    print(f"\n{'='*60}")
    print(f"Ingestion complete in {elapsed:.1f}s")
    print(f"{'='*60}")
    print(f"  Articles fetched:  {len(articles)}")
    print(f"  Total chunks:      {total_chunks:,}")
    print(f"  Avg chunk size:    {avg_chunk_size:,} chars")
    print(f"  Collection:        {CONFIG['collection_name']}")
    print(f"  Persist dir:       {CONFIG['persist_dir']}")
    print(f"\nNext steps:")
    print(f"  Run the app:   streamlit run app.py")
    print(f"  Run eval:      python eval/run_ragas.py")
    print(f"{'='*60}\n")

    return vectorstore


def inspect_collection(collection_name: str = None) -> None:
    collection_name = collection_name or CONFIG["collection_name"]

    embedding_model = get_embedding_model(CONFIG["embedding_model"])

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=CONFIG["persist_dir"],
    )

    count = vectorstore._collection.count()

    print(f"\nCollection: '{collection_name}'")
    print(f"  Total vectors: {count:,}")

    if count > 0:
        # Sample a few chunks to verify content
        sample = vectorstore._collection.get(limit=3)
        print(f"\n  Sample chunks:")
        for i, (doc, meta) in enumerate(
            zip(sample["documents"], sample["metadatas"])
        ):
            print(f"\n  [{i+1}] Source: {meta.get('source', 'unknown')}")
            print(f"       Chunk {meta.get('chunk_index')+1}"
                  f"/{meta.get('total_chunks')} "
                  f"({meta.get('char_count')} chars)")
            print(f"       Preview: {doc[:100]}...")




def list_collections() -> list[str]:
    import chromadb

    client = chromadb.PersistentClient(path=CONFIG["persist_dir"])
    collections = client.list_collections()

    print(f"\nCollections in '{CONFIG['persist_dir']}':")
    if not collections:
        print("  No collections found. Run ingestion first.")
    else:
        for col in collections:
            print(f"  - {col.name} ({col.count()} vectors)")

    return [col.name for col in collections]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="RAG Knowledge Base Ingestion Pipeline"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Print chunk previews for the first article"
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Inspect existing collection without re-ingesting"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all existing collections"
    )
    args = parser.parse_args()

    if args.list:
        list_collections()
    elif args.inspect:
        inspect_collection()
    else:
        run_ingestion(preview_chunks=args.preview)

"""
python ingest/pipeline.py

============================================================
RAG Knowledge Base — Ingestion Pipeline
============================================================
Experiment: strategy=recursive | chunk_size=500 | model=openai-small
Collection: recursive_500_openai-small
============================================================


[Step 1/4] Fetching articles...

Fetching 8 articles...

[1/8]
  Fetching: https://eugeneyan.com/writing/llm-experiments/
Could not extract content from: https://eugeneyan.com/writing/llm-experiments/
[2/8]
  Fetching: https://lilianweng.github.io/posts/2019-01-31-lm/
  [OK] lilianweng.github.io — 45,987 chars / 6,979 words
[3/8]
  Fetching: https://simonwillison.net/2023/Oct/23/embeddings/
Could not extract content from: https://simonwillison.net/2023/Oct/23/embeddings/
[4/8]
  Fetching: https://simonwillison.net/2023/Aug/27/wordcamp-llms/
Could not extract content from: https://simonwillison.net/2023/Aug/27/wordcamp-llms/
[5/8]
  Fetching: https://simonwillison.net/2023/Sep/4/llm-embeddings/
Could not extract content from: https://simonwillison.net/2023/Sep/4/llm-embeddings/
[6/8]
  Fetching: https://simonwillison.net/2025/Apr/7/long-context-llm/
Could not extract content from: https://simonwillison.net/2025/Apr/7/long-context-llm/
[7/8]
  Fetching: https://www.zenml.io/blog/vector-databases-for-rag
  [OK] www.zenml.io — 25,831 chars / 3,990 words
[8/8]
  Fetching: https://research.aimultiple.com/vector-database-for-rag/
  [OK] research.aimultiple.com — 15,440 chars / 2,193 words

==================================================
Fetched:  3 articles successfully
Failed:   5 articles

Failed URLs:
  - https://eugeneyan.com/writing/llm-experiments/
  - https://simonwillison.net/2023/Oct/23/embeddings/
  - https://simonwillison.net/2023/Aug/27/wordcamp-llms/
  - https://simonwillison.net/2023/Sep/4/llm-embeddings/
  - https://simonwillison.net/2025/Apr/7/long-context-llm/

Corpus stats:
Total characters: 87,258
Total words:      13,162
Avg article size: 29,086 chars
==================================================


[Step 2/4] Chunking with strategy='recursive' chunk_size=500 overlap=50...
  lilianweng.github.io                       45,987 chars →  126 chunks
  www.zenml.io                               25,831 chars →   67 chunks
  research.aimultiple.com                    15,440 chars →   39 chunks

  Total chunks:     232
  Avg chunk size:   380 chars

[Step 3/4] Loading embedding model 'openai-small'...
  Embedding model: openai-small
    Provider: OpenAI API
    Dims:     1536
  Model ready.

[Step 4/4] Embedding 232 chunks and storing in collection 'recursive_500_openai-small'...
  This may take a minute for large corpora...


============================================================
Ingestion complete in 11.6s
============================================================
  Articles fetched:  3
  Total chunks:      232
  Avg chunk size:    380 chars
  Collection:        recursive_500_openai-small
  Persist dir:       ./chroma_db

Next steps:
  Run the app:   streamlit run app.py
  Run eval:      python eval/run_ragas.py
============================================================
"""