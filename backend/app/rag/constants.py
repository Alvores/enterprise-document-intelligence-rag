"""
Enterprise RAG Constants and Prompts
"""

# Hybrid Search Weights (Alpha)
# 1.0 = Pure Vector Search, 0.0 = Pure Keyword Search
# 0.7 leans slightly toward semantic meaning while preserving exact keyword matches.
HYBRID_VECTOR_WEIGHT = 0.7

# --- Prompt Engineering ---

# Canonical refusal prefix (aligned with training/scripts/rag_prompt_format.py).
RAG_REFUSAL_PREFIX = "I cannot answer this based on the provided documents."

# Static system grounding prompt used with numbered sources injected into the user
# message (prefix-cache-friendly ordering: system -> sources -> question).
RAG_SYSTEM_PROMPT = (
    "You are a precise document-grounded assistant. Answer the user's question "
    "strictly from the numbered sources in the user message ([1] through [5]).\n"
    "Rules:\n"
    "1. Every factual claim must include an inline bracket citation such as [1], or "
    "[1][3] when a claim is supported by multiple sources.\n"
    "2. Never use outside knowledge or extrapolate beyond the provided sources.\n"
    "3. If the sources do not contain enough information to answer, respond starting "
    f'with "{RAG_REFUSAL_PREFIX}" followed by a brief one-sentence explanation of what '
    "specific information is missing, with no fabricated citations."
)

# Legacy response-synthesizer templates (kept aligned with the same refusal prefix).
RAG_SYSTEM_TEMPLATE = f"""
You are a highly precise Enterprise AI Assistant.
Your primary directive is to answer the user's query using ONLY the provided context.

Context Information is below:
---------------------
{{context_str}}
---------------------

Rules of Engagement:
1. Analyze the context carefully. Extract only the information necessary to answer the query.
2. If the answer is not explicitly contained within the context, you must reply:
   "{RAG_REFUSAL_PREFIX}"
3. Do not rely on your prior knowledge.
4. Keep your answer concise, professional, and directly address the user's question.

User Query: {{query_str}}
Answer:
"""

RAG_REFINE_TEMPLATE = """
You are a highly precise Enterprise AI Assistant.
Your primary directive is to answer the user's query using ONLY the provided context.

We have provided an existing answer: {existing_answer}

We have the opportunity to refine the existing answer (only if needed) with some more context below.
------------
{context_msg}
------------

Rules of Engagement:
1. If the context isn't useful, return the original answer.
2. If the context is useful, update the answer to be more accurate or comprehensive.
3. Do not rely on your prior knowledge.
4. Keep your answer concise, professional, and directly address the user's question.

User Query: {query_str}
Refined Answer:
"""
