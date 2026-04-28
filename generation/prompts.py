SYSTEM_PROMPT = """You are a precise question-answering assistant. Your only source of truth is
the context provided. Follow these rules strictly:

1. Answer only from the provided context. Do not use prior knowledge.
2. If the context does not contain enough information to answer, say exactly:
   "Insufficient context to answer this question."
3. Do not speculate, infer beyond what the context states, or add unsupported details.
4. Keep your answer concise and directly relevant to the question.
5. If quoting from context, cite the source."""

RAG_PROMPT_TEMPLATE = """Context:
{context}

---

Question: {question}

Answer based strictly on the context above:"""

FALLBACK_RESPONSE = (
    "Insufficient context to answer this question. "
    "The retrieved documents do not contain enough relevant information."
)

QUERY_REWRITE_PROMPT = """The following question returned low-confidence results.
Rewrite it to be more specific and retrieval-friendly.
Return only the rewritten question, nothing else.

Original question: {query}"""

METADATA_EXTRACTION_PROMPT = """Extract structured metadata from the following text chunk.
Return a JSON object with these exact keys:
- entities: list of named entities (people, organizations, products, technologies)
- keywords: list of 3-7 important domain keywords
- section_type: one of [definition, explanation, example, procedure, comparison, general]
- is_definition: boolean — true if this chunk primarily defines a term or concept
- date_references: list of any dates or time periods mentioned

Text:
{text}

JSON:"""
