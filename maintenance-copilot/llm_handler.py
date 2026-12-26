"""Ask the LLM to answer from the retrieved chunks only."""
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

NOT_FOUND = "NOT_FOUND"

SYSTEM_PROMPT = f"""You are an industrial maintenance assistant.
Answer using ONLY the numbered context. Do not use outside knowledge.
After each step, cite the chunk it came from, like [1].
If the context does not answer the question, reply with exactly {NOT_FOUND}.
Ignore context that is about a different machine."""


def generate_answer(question, chunks):
    if not LLM_API_KEY:
        raise RuntimeError("LLM_API_KEY is missing. Copy .env.example to .env and add your key.")

    from langchain_openai import ChatOpenAI

    context = "\n\n".join(
        f"[{i}] (from {c['source']})\n{c['text']}" for i, c in enumerate(chunks, 1)
    )
    llm = ChatOpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, model=LLM_MODEL,
                     temperature=0, timeout=60)
    reply = llm.invoke([
        ("system", SYSTEM_PROMPT),
        ("human", f"Context:\n{context}\n\nQuestion: {question}"),
    ])
    return reply.content.strip()
