"""The full question-answering flow."""
from config import MIN_SCORE, SAFETY_MIN_SCORE
from llm_handler import NOT_FOUND, generate_answer
from logger import write_log
from retriever import search, search_safety

REFUSAL = "The knowledge base does not have enough information to answer this."


def ask(question):
    chunks = search(question)
    safety = []
    status, answer = "refused", REFUSAL

    # Guard 1: nothing similar enough, so the LLM is never called.
    if chunks and chunks[0]["score"] >= MIN_SCORE:
        safety = [s for s in search_safety(question) if s["score"] >= SAFETY_MIN_SCORE]
        seen = {c["text"] for c in chunks}
        chunks += [s for s in safety if s["text"] not in seen]
        try:
            reply = generate_answer(question, chunks)
            # Guard 2: the LLM says the chunks do not answer the question.
            if NOT_FOUND not in reply:
                status, answer = "answered", reply
            else:
                safety = []
        except Exception as error:
            status, answer = "error", f"Could not generate an answer: {error}"

    result = {"question": question, "status": status, "answer": answer,
              "safety": safety, "chunks": chunks}
    write_log(result)
    return result
