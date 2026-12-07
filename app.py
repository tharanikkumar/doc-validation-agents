"""Streamlit reviewer UI.   streamlit run app.py"""

import os

import streamlit as st

from docval.agents import ClaudeValidator, RuleValidator, build_chain
from docval.sources import CASES, ROOT, list_cases, load_case

st.set_page_config(page_title="Claim summary checker", layout="wide")
st.title("Claim summary checker")
st.caption("Checks every statement in an AI-written claim summary against the claim file.")

cases = list_cases()
case_id = st.sidebar.selectbox("Claim file", cases)
options = ["Rules (offline)"] + (["Claude"] if os.getenv("ANTHROPIC_API_KEY") else [])
choice = st.sidebar.radio("Validator", options)
with st.sidebar.expander("Claim file text"):
    st.markdown(load_case(case_id))

sample = ROOT / "data" / "summaries" / f"{case_id}.md"
summary = st.text_area("AI-written summary", sample.read_text() if sample.exists() else "", height=200)

if st.button("Check summary", type="primary") and summary.strip():
    validator = ClaudeValidator() if choice == "Claude" else RuleValidator()
    report = build_chain(validator).invoke({"case_id": case_id, "summary": summary})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", report["status"])
    c2.metric("Supported", report["counts"]["SUPPORTED"])
    c3.metric("Contradicted", report["counts"]["CONTRADICTED"])
    c4.metric("Not in file", report["counts"]["NOT_FOUND"])

    colour = {"SUPPORTED": "green", "CONTRADICTED": "red", "NOT_FOUND": "orange"}
    for v in report["verdicts"]:
        with st.container(border=True):
            st.markdown(f":{colour[v['label']]}[**{v['label'].replace('_', ' ')}**]  {v['claim']}")
            if v["label"] != "SUPPORTED":
                st.caption(v["reason"])
            with st.expander("Evidence"):
                for e in v["evidence"]:
                    st.write("•", e)
