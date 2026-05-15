# ============================================================
# Supported models:
#   "openai-small" — text-embedding-3-small (1536 dims, API)
#   "openai-large" — text-embedding-3-large (512 dims, API)
#   "bge-small"    — BAAI/bge-small-en-v1.5 (384 dims, local)
#   "bge-base"     — BAAI/bge-base-en-v1.5  (768 dims, local)
# ============================================================

import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

def get_openai_small() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
    )

def get_openai_large() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model="text-embedding-3-large",
        dimensions=512,   
    )


def get_bge_small() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,  
            "batch_size": 32,              
        },
    )

def get_bge_base() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 32,
        },
    )



def get_embedding_model(model_name: str):
    loaders = {
        "openai-small": get_openai_small,
        "openai-large": get_openai_large,
        "bge-small":    get_bge_small,
        "bge-base":     get_bge_base,
    }

    if model_name not in loaders:
        raise ValueError(
            f"Unknown embedding model: '{model_name}'. "
            f"Choose from: {list(loaders.keys())}"
        )

    return loaders[model_name]()




# need to prepend for BGE model
def wrap_bge_query(query: str, model_name: str) -> str:
    
    if model_name.startswith("bge"):
        return (
            "Represent this sentence for searching relevant passages: "
            + query
        )
    return query




if __name__ == "__main__":

    print("\n\nTesting openai-small...")
    model = get_embedding_model("openai-small")

    test_texts = [
        "RAG combines retrieval with language model generation.",
        "Vector databases store embeddings for similarity search.",
    ]

    embeddings = model.embed_documents(test_texts)
    query_embedding = model.embed_query("what is RAG?")

    print(f"\n  embed_documents: {len(embeddings)} vectors, "
          f"{len(embeddings[0])} dims each")
    print(f"  embed_query:     {len(query_embedding)} dims")
    print(f"  First 5 values:  {query_embedding[:5]}")

    print(f"\nopenai-small working correctly.")
    print(f"\nTo test BGE (no API cost):")
    print(f"  Change 'openai-small' to 'bge-base' in the test block above")
    print(f"  BGE downloads ~440MB on first use — subsequent runs are instant")