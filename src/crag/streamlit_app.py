import streamlit as st

from crag.config import Settings
from crag.graph import build_crag_graph


@st.cache_resource
def get_crag_app():
    return build_crag_graph(Settings.from_env())


st.set_page_config(page_title="CRAG Assistant")
st.title("CRAG Assistant")
st.caption("Ask a question using your PDFs, with web search when needed.")

with st.form("question_form"):
    question = st.text_area(
        "Question",
        placeholder="What is machine learning?",
        height=100,
    )
    submitted = st.form_submit_button("Get answer", type="primary")

if submitted:
    if not question.strip():
        st.warning("Enter a question to continue.")
    else:
        with st.status("Loading the CRAG model and index...", expanded=True) as status:
            app = get_crag_app()
        status.update(label="Running CRAG...", state="running", expanded=True)

        answer_placeholder = st.empty()
        answer = ""
        verdict = ""
        reason = ""

        for event in app.stream(
            {"question": question.strip()},
            stream_mode="custom",
        ):
            if event["type"] == "progress":
                status.write(event["message"])
                verdict = event.get("verdict", verdict)
                reason = event.get("reason", reason)
            elif event["type"] == "answer_token":
                answer += event["content"]
                answer_placeholder.markdown(answer)

        status.update(label="Answer ready", state="complete", expanded=False)
        st.session_state["last_answer"] = answer
        st.session_state["last_verdict"] = verdict
        st.session_state["last_reason"] = reason

if not submitted and st.session_state.get("last_answer"):
    st.markdown(st.session_state["last_answer"])
    verdict = st.session_state.get("last_verdict")
    reason = st.session_state.get("last_reason")
    if verdict:
        st.caption(f"Verdict: {verdict}. {reason}")
