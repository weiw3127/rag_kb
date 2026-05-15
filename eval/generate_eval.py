# eval/generate_eval.py 2.0

# Output: eval/eval_dataset.json
# Usage:
#   python eval/generate_eval.py
#   python eval/generate_eval.py --n 50


import sys
import os
import json
import random
import argparse
import time
from pathlib import Path
from collections import Counter, defaultdict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_openai import ChatOpenAI

from ingest.fetcher import fetch_articles
from ingest.pipeline import URLS

EVAL_DIR = Path("eval")
EVAL_DATASET_PATH = EVAL_DIR / "eval_dataset.json"

DEFAULT_WINDOW_SIZE = 700
DEFAULT_STRIDE      = 560
DEFAULT_MIN_CHARS   = 300

N_UNANSWERABLE  = 5
N_MULTI_PASSAGE = 5


QA_GENERATION_PROMPT = """You are building an evaluation dataset for a RAG system.

Given the text passage below, generate ONE specific question that:
1. Can be answered DIRECTLY and COMPLETELY from this passage alone
2. Requires reading the passage carefully — not just keyword matching
3. Is the kind of question a real user would ask about this topic
4. Has a clear, factual answer — not opinion-based

Then provide the ground truth answer using ONLY information from the passage.

IMPORTANT: Return valid JSON only. No markdown, no backticks, no preamble.
Format:
{{"question": "your question here", "ground_truth": "your answer here"}}

Passage:
{passage}"""


MULTI_PASSAGE_PROMPT = """You are building an evaluation dataset for a RAG system.

Given TWO text passages from different sources, generate ONE question that:
1. REQUIRES information from BOTH passages to answer completely
2. Cannot be answered from either passage alone
3. Is the kind of comparative or synthesizing question a real user would ask
4. Has a clear, factual answer that draws on content from both passages

Then provide the ground truth answer that synthesizes content from BOTH passages.

IMPORTANT: Return valid JSON only. No markdown, no backticks, no preamble.
Format:
{{"question": "your question here", "ground_truth": "your synthesized answer here"}}

Passage A (from {source_a}):
{passage_a}

Passage B (from {source_b}):
{passage_b}"""


# These questions reference sources that are NOT in the ingested corpus; generated off line with same model 
# Usage: test whether the RAG system correctly declines to answer.
UNANSWERABLE_QUESTIONS = [
    {
        "question": "According to Pinecone's benchmarks, what is the recall@10 for their serverless tier at 1 million vectors?",
        "ground_truth": "This information is not available in the knowledge base.",
        "question_type": "unanswerable",
        "passage_text": "",
        "source": "",
        "domain": "",
        "passage_size": 0,
    },
    {
        "question": "What does the OpenAI Assistants API documentation recommend as the maximum file size for knowledge retrieval?",
        "ground_truth": "This information is not available in the knowledge base.",
        "question_type": "unanswerable",
        "passage_text": "",
        "source": "",
        "domain": "",
        "passage_size": 0,
    },
    {
        "question": "What is the default object versioning TTL in Weaviate's multi-tenant configuration?",
        "ground_truth": "This information is not available in the knowledge base.",
        "question_type": "unanswerable",
        "passage_text": "",
        "source": "",
        "domain": "",
        "passage_size": 0,
    },
    {
        "question": "According to Cohere's documentation, what is the maximum sequence length supported by their embed-v3 model?",
        "ground_truth": "This information is not available in the knowledge base.",
        "question_type": "unanswerable",
        "passage_text": "",
        "source": "",
        "domain": "",
        "passage_size": 0,
    },
    {
        "question": "What chunking strategy does Anthropic recommend in their Claude API documentation for processing long-form technical PDFs?",
        "ground_truth": "This information is not available in the knowledge base.",
        "question_type": "unanswerable",
        "passage_text": "",
        "source": "",
        "domain": "",
        "passage_size": 0,
    },
]


def sample_passages(
    articles: list,
    window_size: int = DEFAULT_WINDOW_SIZE,
    stride: int = DEFAULT_STRIDE,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[dict]:
    passages = []

    for article in articles:
        text = article.content
        pos = 0
        while pos < len(text):
            passage = text[pos : pos + window_size].strip()
            if len(passage) >= min_chars:
                passages.append({
                    "text":   passage,
                    "source": article.url,
                    "domain": article.domain,
                })
            pos += stride

    return passages

#Sample n passages proportionally to each domain's passage count.
def proportional_sample(all_passages: list[dict], n: int) -> list[dict]:
    by_domain: dict[str, list] = defaultdict(list)
    for p in all_passages:
        by_domain[p["domain"]].append(p)

    total = len(all_passages)
    sampled = []
    domains = list(by_domain.keys())
    remaining = n

    for i, domain in enumerate(domains):
        domain_passages = by_domain[domain]
        if i == len(domains) - 1:
            quota = remaining
        else:
            quota = max(1, round(n * len(domain_passages) / total))
            remaining -= quota
        quota = min(max(quota, 0), len(domain_passages))
        sampled.extend(random.sample(domain_passages, quota))

    return sampled


def generate_qa_pair(
    passage_text: str,
    llm: ChatOpenAI,
    retries: int = 2,
) -> dict | None:

    prompt = QA_GENERATION_PROMPT.format(passage=passage_text)

    for attempt in range(retries + 1):
        try:
            response = llm.invoke(prompt)
            content = response.content.strip()

            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()

            pair = json.loads(content)

            if "question" not in pair or "ground_truth" not in pair:
                raise ValueError("Missing required fields")

            if len(pair["question"]) < 15 or len(pair["ground_truth"]) < 20:
                raise ValueError("Question or answer too short")

            return pair

        except (json.JSONDecodeError, ValueError):
            if attempt < retries:
                time.sleep(1)
                continue
            return None

    return None


def generate_multi_passage_qa_pairs(
    all_passages: list[dict],
    llm: ChatOpenAI,
    n: int = N_MULTI_PASSAGE,
) -> list[dict]:
    """Generate QA pairs requiring synthesis from two different-domain passages."""
    by_domain: dict[str, list] = defaultdict(list)
    for p in all_passages:
        by_domain[p["domain"]].append(p)

    domains = list(by_domain.keys())
    if len(domains) < 2:
        print("  [WARNING] Need at least 2 domains for multi-passage QA. Skipping.")
        return []

    pairs = []
    attempts = 0
    max_attempts = n * 4

    while len(pairs) < n and attempts < max_attempts:
        attempts += 1
        d_a, d_b = random.sample(domains, 2)
        p_a = random.choice(by_domain[d_a])
        p_b = random.choice(by_domain[d_b])

        prompt = MULTI_PASSAGE_PROMPT.format(
            source_a=p_a["domain"],
            passage_a=p_a["text"],
            source_b=p_b["domain"],
            passage_b=p_b["text"],
        )

        try:
            response = llm.invoke(prompt)
            content = response.content.strip()

            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()

            pair = json.loads(content)

            if "question" not in pair or "ground_truth" not in pair:
                continue
            if len(pair["question"]) < 15 or len(pair["ground_truth"]) < 20:
                continue

            pairs.append({
                "question":      pair["question"],
                "ground_truth":  pair["ground_truth"],
                "passage_text":  f"[{p_a['domain']}] {p_a['text']}\n\n[{p_b['domain']}] {p_b['text']}",
                "source":        f"{p_a['source']} + {p_b['source']}",
                "domain":        f"{p_a['domain']} + {p_b['domain']}",
                "passage_size":  len(p_a["text"]) + len(p_b["text"]),
                "question_type": "multi_passage",
            })
            print(f"  [MP {len(pairs)}/{n}] ✓  Q: {pair['question'][:65]}...")

        except (json.JSONDecodeError, ValueError):
            continue

        time.sleep(0.5)

    if len(pairs) < n:
        print(f"  [WARNING] Only generated {len(pairs)}/{n} multi-passage pairs")

    return pairs


def generate_eval_dataset(
    n: int = 30,
    window_size: int = DEFAULT_WINDOW_SIZE,
    stride: int = DEFAULT_STRIDE,
    min_passage_chars: int = DEFAULT_MIN_CHARS,
    urls: list[str] = None,
) -> list[dict]:

    urls = urls or URLS

    print("\n" + "="*60)
    print("RAG Evaluation Dataset Generator")
    print("="*60)
    print(f"Target: {n} standard + {N_MULTI_PASSAGE} multi-passage + {N_UNANSWERABLE} unanswerable")
    print(f"Output: {EVAL_DATASET_PATH}")
    print("="*60 + "\n")

    print(f"[Step 1/4] Fetching {len(urls)} articles...")
    articles = fetch_articles(urls)

    if not articles:
        print("[ERROR] No articles fetched. Check URLs and network.")
        raise SystemExit(1)

    print(f"\n[Step 2/4] Extracting passage windows "
          f"(window={window_size}, stride={stride})...")

    all_passages = sample_passages(articles, window_size, stride, min_passage_chars)

    domain_counts = Counter(p["domain"] for p in all_passages)
    print(f"  Total passages extracted: {len(all_passages):,}")
    print(f"  From {len(articles)} articles:")
    for domain, count in sorted(domain_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"    {count:>4} passages  {domain}")

    if len(all_passages) < n:
        print(
            f"\n  [WARNING] Only {len(all_passages)} passages available "
            f"but {n} requested. Using all."
        )
        n = len(all_passages)

    # Proportional sampling: each domain contributes proportionally to its passage count
    random.seed(132)
    sampled = proportional_sample(all_passages, n)
    sampled_counts = Counter(p["domain"] for p in sampled)
    print(f"\n  Proportionally sampled: {len(sampled)} passages")
    for domain, count in sorted(sampled_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"    {count:>4} sampled   {domain}")

    llm = ChatOpenAI(model="gpt-4o", temperature=0.3)

    print(f"\n[Step 3/4] Generating {n} standard QA pairs with GPT-4o...")

    eval_dataset = []
    failed = 0

    for i, passage in enumerate(sampled, start=1):
        print(f"  [{i:02d}/{n}] {passage['domain']} ... ", end="", flush=True)

        pair = generate_qa_pair(passage["text"], llm)

        if pair:
            eval_dataset.append({
                "question":      pair["question"],
                "ground_truth":  pair["ground_truth"],
                "passage_text":  passage["text"],
                "source":        passage["source"],
                "domain":        passage["domain"],
                "passage_size":  len(passage["text"]),
                "question_type": "standard",
            })
            print(f"✓  Q: {pair['question'][:65]}...")
        else:
            failed += 1
            print("✗  Failed to generate")

        if i < n:
            time.sleep(0.5)

    print(f"\n[Step 4/4] Generating {N_MULTI_PASSAGE} multi-passage QA pairs...")
    multi_pairs = generate_multi_passage_qa_pairs(all_passages, llm, n=N_MULTI_PASSAGE)
    eval_dataset.extend(multi_pairs)

    print(f"\n  Adding {N_UNANSWERABLE} hardcoded unanswerable questions...")
    eval_dataset.extend(UNANSWERABLE_QUESTIONS)

    EVAL_DIR.mkdir(exist_ok=True)
    with open(EVAL_DATASET_PATH, "w") as f:
        json.dump(eval_dataset, f, indent=2)

    total = len(eval_dataset)
    by_type = Counter(e["question_type"] for e in eval_dataset)

    print(f"\n  Saved {total} pairs → {EVAL_DATASET_PATH}")
    print(f"    standard:      {by_type.get('standard', 0)}")
    print(f"    multi_passage: {by_type.get('multi_passage', 0)}")
    print(f"    unanswerable:  {by_type.get('unanswerable', 0)}")

    print(f"\n{'='*60}")
    print(f"Generation complete ({failed} standard pairs failed)")
    print(f"\nNext step: python eval/run_ragas.py")
    print(f"{'='*60}\n")

    return eval_dataset


def load_eval_dataset(path: Path = EVAL_DATASET_PATH) -> list[dict]:
    if not path.exists():
        print(
            f"\n[ERROR] Eval dataset not found at {path}\n"
        )
        raise FileNotFoundError(f"No eval dataset at {path}")

    with open(path) as f:
        dataset = json.load(f)

    print(f"Loaded {len(dataset)} QA pairs from {path}")
    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate chunk-agnostic eval dataset from raw articles"
    )
    parser.add_argument(
        "--n", type=int, default=30,
        help="Number of standard QA pairs to generate (default: 30)"
    )
    parser.add_argument(
        "--window-size", type=int, default=DEFAULT_WINDOW_SIZE,
        help=f"Passage window width in chars (default: {DEFAULT_WINDOW_SIZE})"
    )
    parser.add_argument(
        "--stride", type=int, default=DEFAULT_STRIDE,
        help=f"Step between windows in chars (default: {DEFAULT_STRIDE})"
    )

    args = parser.parse_args()
    generate_eval_dataset(
        n=args.n,
        window_size=args.window_size,
        stride=args.stride,
    )
