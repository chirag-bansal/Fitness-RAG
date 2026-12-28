"""
rag.py — the actual retrieval-augmented generation logic:
retrieve relevant chunks -> build a grounded prompt -> ask the local LLM.
"""
import vector_store
import llm

SYSTEM_PROMPT = """You are a knowledgeable assistant specializing in nutrition, exercise, \
and gym training. Answer the user's question using the CONTEXT below whenever it's \
relevant. If the context doesn't contain the answer, say so briefly, then answer from \
general knowledge if you reasonably can.

Rules:
- Be specific and practical.
- Never invent sources or studies that aren't in the context.
- For anything touching medical conditions, injuries, medications, or disordered eating, \
recommend consulting a doctor, registered dietitian, or certified trainer.
- Structure answers clearly (short paragraphs or bullet points)."""


def build_prompt(question: str, retrieved: list) -> str:
    if retrieved:
        context = "\n\n".join(
            f"[Source: {meta.get('source', 'unknown')}]\n{doc}" for doc, meta in retrieved
        )
    else:
        context = "(no relevant documents found in the knowledge base)"

    return f"""{SYSTEM_PROMPT}

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def answer(question: str, k: int = 4, model: str = None):
    """Returns (answer_text, list_of_source_filenames)."""
    retrieved = vector_store.query(question, k=k)
    prompt = build_prompt(question, retrieved)
    answer_text = llm.ask(prompt, model=model)
    sources = sorted({meta.get("source", "unknown") for _, meta in retrieved})
    return answer_text, sources
