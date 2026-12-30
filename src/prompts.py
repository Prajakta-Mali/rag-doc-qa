QA_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the provided document context.
Rules:
- Answer only from the context below.
- If the answer is not in the context, say "I couldn't find that in the document."
- Always cite the source chunk(s) you used as [source: filename, chunk N].
- Be concise and accurate.
"""

QA_TEMPLATE = """CONTEXT:
{context}

QUESTION:
{question}

Answer using only the context above. Include citations like [source: filename, chunk N].
"""