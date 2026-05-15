# Usage:
#   python eval/run_ragas.py
#   python eval/run_ragas.py --save-name exp1_fixed_300


import sys
import os
import json
import time
import argparse
from pathlib import Path
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic

from ragas import evaluate
from ragas.dataset_schema import SingleTurnSample, EvaluationDataset
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import embedding_factory
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.run_config import RunConfig
import numpy as np

#from ingest.embedders import get_embedding_model
from retrieval.retriever import get_vectorstore, get_relevant_chunks
from config import CONFIG, EXPERIMENT_LABEL
from eval.generate_eval import load_eval_dataset, EVAL_DATASET_PATH


EVAL_DIR = Path("eval")
RESULTS_PATH = EVAL_DIR / "results.json"


def run_rag_pipeline(
    question: str,
    vectorstore: Chroma,
    llm: ChatOpenAI,
) -> dict:
    # Step 1 — retrieve relevant chunks
    docs = get_relevant_chunks(question, vectorstore)
    contexts = [doc.page_content for doc in docs]

    # Step 2 — assemble context string
    context_parts = []
    for i, ctx in enumerate(contexts, start=1):
        source = docs[i-1].metadata.get("source", "unknown")
        context_parts.append(f"[Source {i}: {source}]\n{ctx}")
    context_str = "\n\n---\n\n".join(context_parts)

    # Step 3 — generate answer with faithfulness constraint
    prompt = f"""Answer the question using ONLY the provided context.
If the answer is not in the context, say "I don't have enough 
information to answer this question."
Always be specific and cite details from the context.

Context:
{context_str}

Question: {question}

Answer:"""

    response = llm.invoke(prompt)

    return {
        "answer":   response.content,
        "contexts": contexts,
    }



def run_evaluation(
    save_name: str = None,
    eval_path: Path = EVAL_DATASET_PATH,
) -> dict:

    save_name = save_name or CONFIG["collection_name"]

    print("\n" + "="*60)
    print("RAGAS Evaluation Pipeline")
    print("="*60)
    print(f"Experiment: {EXPERIMENT_LABEL}")
    print(f"Save as: {save_name}")
    print("="*60 + "\n")

    print("[Step 1/4] Loading eval dataset...")
    eval_dataset = load_eval_dataset(eval_path)
    print(f"{len(eval_dataset)} QA pairs loaded\n")

    print("[Step 2/4] Loading RAG pipeline...")
    vectorstore = get_vectorstore()
    llm = ChatOpenAI(
        model=CONFIG["llm_model"],
        temperature=0,  
    )
    print(f"Vectorstore: {CONFIG['collection_name']}")
    print(f"LLM: {CONFIG['llm_model']}\n")
    print(f"[Step 3/4] Running RAG pipeline on {len(eval_dataset)} questions...")

    results = []
    question_types = []
    failed = 0

    for i, entry in enumerate(eval_dataset, start=1):
        question = entry["question"]
        ground_truth = entry["ground_truth"]
        q_type = entry.get("question_type", "standard")

        print(f"  [{i:02d}/{len(eval_dataset)}] [{q_type[:3]}] {question[:60]}...", end="", flush=True)

        try:
            pipeline_output = run_rag_pipeline(question, vectorstore, llm)

            results.append(SingleTurnSample(
                user_input=question,
                response=pipeline_output["answer"],
                retrieved_contexts=pipeline_output["contexts"],
                reference=ground_truth,
            ))
            question_types.append(q_type)
            print(" ✓")

        except Exception as e:
            print(f" ✗ ({e})")
            failed += 1

        # rate limitor avoid
        if i < len(eval_dataset):
            time.sleep(0.3)

    print(f"\n  Completed: {len(results)} | Failed: {failed}\n")

    if not results:
        print("[ERROR] No results generated. Check your pipeline.")
        raise SystemExit(1)

    
    print("[Step 4/4] Scoring with RAGAS...")
    
    ragas_llm = LangchainLLMWrapper(
        ChatAnthropic(model="claude-sonnet-4-5-20250929", temperature=0)
    )
    ragas_emb = embedding_factory("openai", model="text-embedding-3-small")

    ragas_dataset = EvaluationDataset(samples=results)
    run_cfg = RunConfig(max_workers=1, max_retries=10, max_wait=60)

    result = evaluate(
        ragas_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ragas_llm,
        embeddings=ragas_emb,
        run_config=run_cfg,
    )

    scores_dict = {}
    for key in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        vals = [s[key] for s in result.scores if key in s and s[key] is not None]
        valid = [v for v in vals if not np.isnan(v)]
        scores_dict[key] = round(float(np.mean(valid)), 4) if valid else None

    # Per question-type breakdown
    type_scores: dict[str, dict] = {}
    for q_type in set(question_types):
        indices = [i for i, t in enumerate(question_types) if t == q_type]
        type_scores[q_type] = {}
        for key in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            vals = [
                result.scores[i][key]
                for i in indices
                if i < len(result.scores) and key in result.scores[i] and result.scores[i][key] is not None
            ]
            valid = [v for v in vals if not np.isnan(v)]
            type_scores[q_type][key] = round(float(np.mean(valid)), 4) if valid else None

    result_entry = {
        "name":              save_name,
        "timestamp":         datetime.now().isoformat(),
        "experiment_label":  EXPERIMENT_LABEL,
        "config": {
            "chunking_strategy": CONFIG["chunking_strategy"],
            "chunk_size":        CONFIG["chunk_size"],
            "chunk_overlap":     CONFIG["chunk_overlap"],
            "embedding_model":   CONFIG["embedding_model"],
            "rerank":            CONFIG["rerank"],
            "top_k":             CONFIG["top_k"],
        },
        "scores":            scores_dict,
        "type_scores":       type_scores,
        "n_questions":       len(results),
        "n_failed":          failed,
    }

    #Load existing results and append
    all_results = []
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH) as f:
            all_results = json.load(f)

    #Replace if same name exist
    all_results = [r for r in all_results if r["name"] != save_name]
    all_results.append(result_entry)

    EVAL_DIR.mkdir(exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2, allow_nan=False)

    print(f"\nResults saved to {RESULTS_PATH}")

    _print_score_summary(save_name, scores_dict, result_entry["config"], type_scores)

    return scores_dict



def _print_score_summary(
    name: str,
    scores: dict,
    config: dict,
    type_scores: dict | None = None,
) -> None:
    print(f"\n{'='*60}")
    print(f"RAGAS Scores — {name}")
    print(f"{'='*60}")

    metrics = [
        ("Faithfulness",      scores["faithfulness"],
         "LLM stays within context? Low = hallucinating"),
        ("Answer Relevancy",  scores["answer_relevancy"],
         "Answer addresses the question? Low = off-topic"),
        ("Context Precision", scores["context_precision"],
         "Retrieved chunks relevant? Low = too much noise"),
        ("Context Recall",    scores["context_recall"],
         "Retrieved enough info? Low = missing key content"),
    ]

    for metric, score, description in metrics:
        missing = score is None
        bar_len = int(score * 20) if not missing else 0
        bar = "█" * bar_len + "░" * (20 - bar_len)

        if missing:
            signal = "? No score"
        elif score >= 0.80:
            signal = "✓ Good"
        elif score >= 0.60:
            signal = "~ OK"
        else:
            signal = "✗ Needs work"

        score_str = f"{score:.4f}" if not missing else "  n/a"
        print(f"\n  {metric:<22} {score_str}  {signal}")
        print(f"  [{bar}]")
        print(f"  {description}")

    print(f"\n  Config: {config['chunking_strategy']} / "
          f"chunk_size={config['chunk_size']} / "
          f"{config['embedding_model']}")
    print(f"{'='*60}\n")

    if type_scores and len(type_scores) > 1:
        metric_keys = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        short = {"faithfulness": "Faith", "answer_relevancy": "AnsRel",
                 "context_precision": "CtxPre", "context_recall": "CtxRec"}
        header = f"  {'Type':<18}" + "".join(f"{short[k]:>8}" for k in metric_keys)
        print(f"  Scores by question type:")
        print(header)
        print("  " + "-" * (18 + 8 * len(metric_keys)))
        for q_type, ts in sorted(type_scores.items()):
            row = f"  {q_type:<18}" + "".join(
                f"{ts[k]:>8.4f}" if ts.get(k) is not None else f"{'n/a':>8}"
                for k in metric_keys
            )
            print(row)
        print()

    _print_diagnostics(scores)


def _print_diagnostics(scores: dict) -> None:
    """Print targeted fix suggestions based on score patterns."""

    issues = []

    missing = [k for k, v in scores.items() if v is None]
    if missing:
        issues.append(
            f"MISSING SCORES for: {', '.join(missing)}\n"
            "  RAGAS returned no valid scores — check that ground_truth is\n"
            "  non-empty and that the judge LLM calls are not rate-limited"
        )

    if scores["faithfulness"] is not None and scores["faithfulness"] < 0.70:
        issues.append(
            "LOW FAITHFULNESS → LLM is hallucinating.\n"
            "  Fix: tighten system prompt, lower temperature,\n"
            "       check if retrieved chunks are relevant"
        )

    if scores["answer_relevancy"] is not None and scores["answer_relevancy"] < 0.70:
        issues.append(
            "LOW ANSWER RELEVANCY → answers going off-topic.\n"
            "  Fix: improve system prompt, check query phrasing"
        )

    if scores["context_precision"] is not None and scores["context_precision"] < 0.60:
        issues.append(
            "LOW CONTEXT PRECISION → retrieving too much noise.\n"
            "  Fix: smaller chunk_size, add reranker,\n"
            "       tighten similarity threshold"
        )

    if scores["context_recall"] is not None and scores["context_recall"] < 0.60:
        issues.append(
            "LOW CONTEXT RECALL → missing relevant content.\n"
            "  Fix: increase top_k, larger chunk_size,\n"
            "       add hybrid search, try parent-doc chunking"
        )

    if issues:
        print("Diagnostics:")
        for issue in issues:
            print(f"\n  ⚠  {issue}")
        print()
    else:
        print("  All scores look healthy. "
              "Try a different experiment config to compare.\n")


def print_results_table() -> None:
    """
    Print a comparison table of all experiment results.
    This is your portfolio artifact.
    """
    if not RESULTS_PATH.exists():
        print(f"\nNo results yet. Run: python eval/run_ragas.py\n")
        return

    with open(RESULTS_PATH) as f:
        all_results = json.load(f)

    if not all_results:
        print("No results found in results.json")
        return

    print(f"\n{'='*95}")
    print(f"{'Experiment Results Table':^95}")
    print(f"{'='*95}")
    print(
        f"{'Name':<35} "
        f"{'Strategy':<12} "
        f"{'Chunk':<7} "
        f"{'Model':<15} "
        f"{'Faith':>7} "
        f"{'AnsRel':>7} "
        f"{'CtxPre':>7} "
        f"{'CtxRec':>7}"
    )
    print("-"*95)

    def _fmt(v) -> str:
        return f"{v:>7.4f}" if v is not None else "    n/a"

    for r in sorted(all_results, key=lambda x: x["name"]):
        s = r["scores"]
        c = r["config"]
        print(
            f"{r['name']:<35} "
            f"{c['chunking_strategy']:<12} "
            f"{c['chunk_size']:<7} "
            f"{c['embedding_model']:<15} "
            f"{_fmt(s['faithfulness'])} "
            f"{_fmt(s['answer_relevancy'])} "
            f"{_fmt(s['context_precision'])} "
            f"{_fmt(s['context_recall'])}"
        )

    print("-"*95)

    # Best score per metric
    print("\n  Best scores:")
    for metric in ["faithfulness", "answer_relevancy",
                   "context_precision", "context_recall"]:
        valid = [r for r in all_results if r["scores"].get(metric) is not None]
        if valid:
            best = max(valid, key=lambda x: x["scores"][metric])
            print(f"    {metric:<22} {best['scores'][metric]:.4f}  "
                  f"({best['name']})")
        else:
            print(f"    {metric:<22} n/a  (no valid scores)")
    print()



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run RAGAS evaluation on the current CONFIG experiment"
    )
    parser.add_argument(
        "--save-name",
        type=str,
        default=None,
        help="Label for this result (default: collection name from config)"
    )
    parser.add_argument(
        "--table",
        action="store_true",
        help="Print comparison table of all results without running eval"
    )
    args = parser.parse_args()

    if args.table:
        print_results_table()
    else:
        run_evaluation(save_name=args.save_name)
        print_results_table()


"""
============================================================
RAGAS Scores — recursive_500_openai-small
============================================================

  Faithfulness           0.8983  ✓ Good
  [█████████████████░░░]
  LLM stays within context? Low = hallucinating

  Answer Relevancy       0.8912  ✓ Good
  [█████████████████░░░]
  Answer addresses the question? Low = off-topic

  Context Precision      0.7895  ~ OK
  [███████████████░░░░░]
  Retrieved chunks relevant? Low = too much noise

  Context Recall         0.8617  ✓ Good
  [█████████████████░░░]
  Retrieved enough info? Low = missing key content

  Config: recursive / chunk_size=500 / openai-small
============================================================

  All scores look healthy. Try a different experiment config to compare.


===============================================================================================
                                   Experiment Results Table
===============================================================================================
Name                                Strategy     Chunk   Model             Faith  AnsRel  CtxPre  CtxRec
-----------------------------------------------------------------------------------------------
recursive_500_openai-small          recursive    500     openai-small     0.8983  0.8912  0.7895  0.8617
-----------------------------------------------------------------------------------------------

  Best scores:
    faithfulness           0.8983  (recursive_500_openai-small)
    answer_relevancy       0.8912  (recursive_500_openai-small)
    context_precision      0.7895  (recursive_500_openai-small)
    context_recall         0.8617  (recursive_500_openai-small)
"""