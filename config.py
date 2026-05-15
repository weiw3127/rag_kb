# Workflow:
#   1. Edit CONFIG 
#   2. Re-run ingestion:  python ingest/pipeline.py
#   3. Run the app:       streamlit run app.py
#   4. Run eval:          python eval/run_ragas.py
#   5. Record scores in EXPERIMENT_LOG at the bottom of this file
import os
from dotenv import load_dotenv

load_dotenv()

CONFIG = {
    "chunking_strategy": "recursive",
    "chunk_size": 500,
    "chunk_overlap": 50,
    "embedding_model": "openai-small",
    "top_k": 20,

    "rerank": False,
    "rerank_top_n": 5,         
    "llm_model": "gpt-4o-mini", 
    "llm_temperature": 0,        
    "persist_dir": "./chroma_db",
    "collection_name": "recursive_500_openai-small",
    "judge_model": "claude-sonnet-4-5"
}

EXPERIMENT_LABEL = (
    f"strategy={CONFIG['chunking_strategy']} | "
    f"chunk_size={CONFIG['chunk_size']} | "
    f"model={CONFIG['embedding_model']}"
)



PRESETS = {

    # Experiment 1 — Baseline (fixed chunking, small chunks)
    "exp1_fixed_small": {
        "chunking_strategy": "fixed",
        "chunk_size": 300,
        "chunk_overlap": 30,
        "embedding_model": "openai-small",
        "collection_name": "fixed_300_openai-small",
    },

    # Experiment 2 — Recursive, same size (compare with exp1)
    "exp2_recursive_small": {
        "chunking_strategy": "recursive",
        "chunk_size": 300,
        "chunk_overlap": 30,
        "embedding_model": "openai-small",
        "collection_name": "recursive_300_openai-small",
    },

    # Experiment 3 — Recursive, larger chunks
    "exp3_recursive_large": {
        "chunking_strategy": "recursive",
        "chunk_size": 800,
        "chunk_overlap": 80,
        "embedding_model": "openai-small",
        "collection_name": "recursive_800_openai-small",
    },

    # Experiment 4 — Swap embedding model (same chunking as exp3)
    "exp4_recursive_bge": {
        "chunking_strategy": "recursive",
        "chunk_size": 800,
        "chunk_overlap": 80,
        "embedding_model": "bge-base",
        "collection_name": "recursive_800_bge-base",
    },

    # Experiment 5 — Semantic chunking (costs extra API tokens)
    "exp5_semantic": {
        "chunking_strategy": "semantic",
        "chunk_size": 500,       
        "chunk_overlap": 50,     
        "embedding_model": "openai-small",
        "collection_name": "semantic_openai-small",
    },
}

# Experiment log 
EXPERIMENT_LOG = [
    # {
    #     "label":        "fixed_300_openai-small",
    #     "strategy":     "fixed",
    #     "chunk_size":   300,
    #     "model":        "openai-small",
    #     "faithfulness": None,     # fill in after running eval
    #     "answer_rel":   None,
    #     "ctx_precision": None,
    #     "ctx_recall":   None,
    #     "notes":        "baseline",
    # },
]

if __name__ == "__main__":
    print(f"\nActive config:")
    for key, value in CONFIG.items():
        print(f"  {key:<22} {value}")

    print(f"\nAvailable presets: {list(PRESETS.keys())}")
    print("\nTo switch experiments:")
    print("  1. Copy a preset dict from PRESETS into CONFIG")
    print("  2. Re-run: python ingest/pipeline.py")
    print("  3. Re-run: streamlit run app.py")