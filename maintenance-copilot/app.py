"""Web UI:  streamlit run app.py"""
from collections import Counter

import streamlit as st

from logger import read_logs
from pipeline import ask
from vector_store import build_index, ensure_index

st.set_page_config(page_title="Maintenance Copilot", page_icon="🔧", layout="wide")
st.title("🔧 Maintenance Copilot")

ensure_index()
if st.sidebar.button("Rebuild index"):
    st.sidebar.success(f"Indexed {build_index()} chunks")

ask_tab, dashboard_tab = st.tabs(["Ask", "Dashboard"])

with ask_tab:
    with st.form("ask"):
        question = st.text_input("Describe the problem", placeholder="Why is my conveyor belt vibrating?")
        submitted = st.form_submit_button("Ask")
    if submitted and question.strip():
        with st.spinner("Searching the manuals..."):
            result = ask(question.strip())
        left, right = st.columns([3, 2])
        with left:
            if result["safety"]:
                st.warning("**Safety first**\n\n" + "\n\n".join(s["text"] for s in result["safety"]))
            if result["status"] == "answered":
                st.markdown(result["answer"])
            elif result["status"] == "refused":
                st.info(result["answer"])
            else:
                st.error(result["answer"])
        with right:
            st.subheader("Retrieved chunks")
            for i, c in enumerate(result["chunks"], 1):
                with st.expander(f"[{i}] {c['source']} · score {c['score']}"):
                    st.text(c["text"])

with dashboard_tab:
    logs = read_logs()
    total, answered, refused = st.columns(3)
    total.metric("Questions", len(logs))
    answered.metric("Answered", sum(e["status"] == "answered" for e in logs))
    refused.metric("Refused", sum(e["status"] == "refused" for e in logs))

    st.subheader("Documentation gaps")
    gaps = Counter(e["question"] for e in logs if e["status"] == "refused")
    if gaps:
        st.table([{"Question": q, "Times asked": n} for q, n in gaps.most_common()])
    else:
        st.write("None yet.")

    st.subheader("Most used documents")
    used = Counter(c["source"] for e in logs if e["status"] == "answered" for c in e["chunks"])
    if used:
        st.bar_chart(dict(used))
    else:
        st.write("No answers yet.")
