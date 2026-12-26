"""Web UI:  streamlit run app.py"""
from collections import Counter

import streamlit as st

from config import DOCUMENTS_DIR
from logger import read_logs
from pipeline import ask
from vector_store import build_index, ensure_index

PURPLE = "#4F44E0"
EXAMPLES = [
    "Why is my tractor engine overheating?",
    "Why is my irrigation pump giving low water flow?",
    "How do I clean a blocked sprayer nozzle?",
]


STYLE = """
<style>
.block-container {padding-top: 4rem; max-width: 1200px;}
[data-testid="stSidebar"] {background: #F6F6F8; border-right: 1px solid #E6E6EC;}
.topbar {background: #4F44E0; color: white; border-radius: 12px; padding: 18px 24px;
         display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 8px;}
.topbar .name {font-size: 1.5rem; font-weight: 700;}
.topbar .sub {opacity: .85; font-size: .9rem;}
.pill {background: rgba(255,255,255,.18); border-radius: 20px; padding: 5px 12px;
       font-size: .85rem; margin-left: 6px;}
[class*="st-key-card"] {background: white; border-radius: 12px;
                        box-shadow: 0 2px 8px rgba(30,30,60,.07);}
.stButton button, .stFormSubmitButton button {border-radius: 8px;}
.stButton button:hover {border-color: #4F44E0; color: #4F44E0;}
.stProgress > div > div > div > div {background-color: #7856FF;}
</style>
"""

st.set_page_config(page_title="Farm Maintenance Copilot", page_icon="🚜", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)
ensure_index()

# ---------- Sidebar ----------
with st.sidebar:
    st.subheader("📚 Knowledge base")
    for path in sorted(DOCUMENTS_DIR.glob("*.txt")):
        st.markdown(f"📄 {path.stem.replace('_', ' ').title()}")
    if st.button("🔄 Rebuild index", use_container_width=True):
        st.success(f"Indexed {build_index()} chunks")
    st.divider()
    st.subheader("How it works")
    st.markdown("1. Searches the documents\n2. Picks the closest parts\n3. Answers only from them")
    st.caption("Sample documents. Check the machine maker's manual before any repair.")

# ---------- Top bar ----------
st.markdown("""
<div class="topbar">
  <div>
    <div class="name">🚜 Farm Maintenance Copilot</div>
    <div class="sub">Answers about tractors, irrigation pumps and crop sprayers</div>
  </div>
  <div><span class="pill">Grounded in documents</span><span class="pill">Safety first</span></div>
</div>
""", unsafe_allow_html=True)

# Filled after a question is processed, so the numbers are up to date.
summary = st.container()

ask_tab, dashboard_tab = st.tabs(["💬 Ask", "📊 Dashboard"])

with ask_tab:
    clicked = None
    with st.container(border=True, key="card_ask"):
        with st.form("ask", border=False):
            typed = st.text_input("Describe the problem", placeholder="e.g. My tractor does not start")
            submitted = st.form_submit_button("Ask", type="primary")
        st.caption("Or try an example")
        for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
            if column.button(example, use_container_width=True):
                clicked = example

    question = clicked or (typed.strip() if submitted else "")
    if question:
        with st.spinner("Searching the manuals..."):
            st.session_state["result"] = ask(question)

    result = st.session_state.get("result")
    if result:
        st.subheader(result["question"])
        left, right = st.columns([3, 2], gap="large")

        with left:
            if result["safety"]:
                with st.container(border=True, key="card_safety"):
                    st.markdown("#### ⚠️ Safety first")
                    for item in result["safety"]:
                        st.warning(item["text"].replace("\n", "  \n"))
            with st.container(border=True, key="card_answer"):
                if result["status"] == "answered":
                    st.markdown("#### ✅ Answer")
                    st.markdown(result["answer"])
                elif result["status"] == "refused":
                    st.markdown("#### 🚫 Not in the manuals")
                    st.info(result["answer"])
                else:
                    st.error(result["answer"])

        with right:
            st.markdown("#### 🔍 Sources used" if result["status"] == "answered" else "#### 🔍 Closest matches")
            for number, chunk in enumerate(result["chunks"], 1):
                with st.container(border=True, key=f"card_source_{number}"):
                    st.markdown(f"**[{number}] {chunk['source']}**")
                    st.progress(min(max(chunk["score"], 0.0), 1.0), text=f"Similarity {chunk['score']:.2f}")
                    with st.expander("Show text"):
                        st.text(chunk["text"])

logs = read_logs()
counts = Counter(entry["status"] for entry in logs)

with summary:
    for column, key, label, value in zip(
        st.columns(3),
        ["asked", "answered", "refused"],
        ["Questions asked", "Answered", "Not in manuals"],
        [len(logs), counts["answered"], counts["refused"]],
    ):
        with column.container(border=True, key=f"card_{key}"):
            st.metric(label, value)

with dashboard_tab:
    left, right = st.columns(2, gap="large")
    with left.container(border=True, key="card_gaps"):
        st.markdown("#### 📝 Documentation gaps")
        st.caption("Questions the manuals could not answer")
        gaps = Counter(e["question"] for e in logs if e["status"] == "refused")
        if gaps:
            st.table([{"Question": q, "Times asked": n} for q, n in gaps.most_common()])
        else:
            st.write("None yet.")
    with right.container(border=True, key="card_used"):
        st.markdown("#### 📄 Most used documents")
        st.caption("Chunks used in answers, by file")
        used = Counter(c["source"] for e in logs if e["status"] == "answered" for c in e["chunks"])
        if used:
            st.bar_chart([{"Document": d, "Uses": n} for d, n in used.items()],
                         x="Document", y="Uses", horizontal=True, color=PURPLE)
        else:
            st.write("No answers yet.")