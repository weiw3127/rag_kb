from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

def get_fixed_chunker(chunk_size: int = 500, chunk_overlap: int = 50) -> CharacterTextSplitter:
    return CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator="\n",          
        length_function=len,      
        is_separator_regex=False
    )


def get_recursive_chunker(
    chunk_size: int = 500,
    chunk_overlap: int = 50
) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False
    )



def get_semantic_chunker(
    breakpoint_threshold_type: str = "percentile",
    breakpoint_threshold_amount: float = 95,
) -> SemanticChunker:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    return SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type=breakpoint_threshold_type,
        breakpoint_threshold_amount=breakpoint_threshold_amount,
    )


def get_chunker(
    strategy: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
):
    if strategy == "fixed":
        return get_fixed_chunker(chunk_size, chunk_overlap)

    elif strategy == "recursive":
        return get_recursive_chunker(chunk_size, chunk_overlap)

    elif strategy == "semantic":
        if chunk_size != 500 or chunk_overlap != 50:
            print(
                f"  [NOTE] Semantic chunker ignores chunk_size={chunk_size} "
                f"and chunk_overlap={chunk_overlap}. "
                f"Boundaries are set by similarity threshold instead."
            )
        return get_semantic_chunker()

    else:
        raise ValueError(f"Unknown chunking strategy: '{strategy}'. ")

def inspect_chunks(
    text: str,
    strategy: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    preview_chars: int = 120,
) -> list[str]:
    
    print(f"\n{'='*60}")
    print(f"Strategy:   {strategy}")
    print(f"Chunk size: {chunk_size} chars | Overlap: {chunk_overlap} chars")
    print(f"Input text: {len(text):,} chars / {len(text.split()):,} words")
    print(f"{'='*60}")

    chunker = get_chunker(strategy, chunk_size, chunk_overlap)
    chunks = chunker.split_text(text)

    char_counts = [len(c) for c in chunks]
    avg_size = sum(char_counts) // len(char_counts) if chunks else 0
    min_size = min(char_counts) if chunks else 0
    max_size = max(char_counts) if chunks else 0

    print(f"\nProduced {len(chunks)} chunks")
    print(f"avg size: {avg_size:,} chars")
    print(f"min size: {min_size:,} chars")
    print(f"max size: {max_size:,} chars")
    print(f"\nChunk previews (first {preview_chars} chars each):\n")

    for i, chunk in enumerate(chunks, start=1):
        preview = chunk[:preview_chars].replace("\n", " ")
        ellipsis = "..." if len(chunk) > preview_chars else ""
        print(f"  [{i:02d}] ({len(chunk):4d} chars) {preview}{ellipsis}")

    print(f"{'='*60}\n")
    return chunks


if __name__ == "__main__":
    sample = """
        Retrieval-Augmented Generation (RAG) is a technique that combines
        information retrieval with language model generation. Instead of
        relying solely on the model's training data, RAG fetches relevant
        documents at query time and uses them as context for the LLM.

        The retrieval component is responsible for finding relevant chunks
        from a document corpus. It typically uses vector similarity search,
        where both the query and the documents are embedded into a shared
        vector space. The most similar documents are retrieved and passed
        to the generation step.

        Chunking strategy determines how documents are split before embedding.
        Fixed chunking splits at every N characters regardless of sentence
        boundaries. Recursive chunking respects paragraph and sentence
        structure by trying coarser splits first. Semantic chunking detects
        topic shifts by comparing sentence embeddings directly.

        Evaluation of RAG systems requires measuring multiple dimensions.
        Faithfulness checks whether the answer is grounded in the retrieved
        context. Context recall measures whether the retrieved chunks contain
        all the information needed to answer the question correctly.
    """.strip()

    inspect_chunks(sample, strategy="fixed",     chunk_size=300, chunk_overlap=30)
    inspect_chunks(sample, strategy="recursive", chunk_size=300, chunk_overlap=30)

"""
============================================================
Strategy:   fixed
Chunk size: 300 chars | Overlap: 30 chars
Input text: 1,278 chars / 161 words
============================================================

Produced 5 chunks
avg size: 247 chars
min size: 138 chars
max size: 290 chars

Chunk previews (first 120 chars each):

  [01] ( 282 chars) Retrieval-Augmented Generation (RAG) is a technique that combines         information retrieval with language model gene...
  [02] ( 290 chars) The retrieval component is responsible for finding relevant chunks         from a document corpus. It typically uses vec...
  [03] ( 248 chars) to the generation step.         Chunking strategy determines how documents are split before embedding.         Fixed chu...
  [04] ( 281 chars) structure by trying coarser splits first. Semantic chunking detects         topic shifts by comparing sentence embedding...
  [05] ( 138 chars) context. Context recall measures whether the retrieved chunks contain         all the information needed to answer the q...
============================================================


============================================================
Strategy:   recursive
Chunk size: 300 chars | Overlap: 30 chars
Input text: 1,278 chars / 161 words
============================================================

Produced 6 chunks
avg size: 205 chars
min size: 23 chars
max size: 290 chars

Chunk previews (first 120 chars each):

  [01] ( 282 chars) Retrieval-Augmented Generation (RAG) is a technique that combines         information retrieval with language model gene...
  [02] ( 290 chars) The retrieval component is responsible for finding relevant chunks         from a document corpus. It typically uses vec...
  [03] (  23 chars) to the generation step.
  [04] ( 216 chars) Chunking strategy determines how documents are split before embedding.         Fixed chunking splits at every N characte...
  [05] ( 131 chars) structure by trying coarser splits first. Semantic chunking detects         topic shifts by comparing sentence embedding...
  [06] ( 288 chars) Evaluation of RAG systems requires measuring multiple dimensions.         Faithfulness checks whether the answer is grou...
============================================================
"""