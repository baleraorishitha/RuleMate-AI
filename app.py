"""RuleMate AI web portal.  Start it with:  streamlit run app.py"""
import streamlit as st

import rag
import ui
from config import gemini_api_key, groq_api_key

st.set_page_config(page_title="RuleMate AI", page_icon=":material/menu_book:", layout="centered")
st.markdown(ui.CSS, unsafe_allow_html=True)

ASK, SCENARIO, COMPARE, ABOUT = "Ask RuleMate", "Scenario Simulator", "Compare Rules", "How it works"

# These are only questions. Every answer comes from the backend.
SUGGESTED = [
    "What is the minimum attendance needed to write the semester-end exam?",
    "How are marks split between Semester-In and Semester-End evaluation?",
    "What are the conditions for First Class with Distinction?",
    "Can I change my branch, and who is eligible?",
]
CATEGORIES = {
    ("Attendance", ":material/event_available:"): "What are the attendance requirements, condonation rules and waivers?",
    ("Grading", ":material/grade:"): "How do absolute and relative grading work?",
    ("Examinations", ":material/edit_note:"): "Who is eligible to appear for the semester-end examination?",
    ("Registration", ":material/app_registration:"): "What are the key guidelines for course registration?",
    ("Degrees", ":material/school:"): "What are the requirements for the award of the B.Tech. degree?",
    ("Malpractice", ":material/gavel:"): "What are the penalties for malpractice in examinations?",
}
SCENARIOS = {
    "Medical emergency": "I have 78% attendance due to a medical emergency. What do the regulations say?",
    "Failed a course": "I got an F grade in one course this semester. What are my options?",
    "Improving a grade": "My CGPA is 6.2 and I passed a theory course with a C grade. I want to improve it.",
}
COMPARISONS = [("Minor degree", "Double Major degree"), ("Betterment", "Supplementary exam"),
               ("Absolute grading", "Relative grading")]


@st.cache_resource(show_spinner="Loading the rulebook…")
def load_backend():
    """Build the index on first use, then keep the search models in memory."""
    import ingest
    ingest.ingest()
    return rag.get_retriever()


def lead(title: str, text: str):
    st.markdown(f'<div class="rm-hero"><h1 style="font-size:2rem">{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)


def ask(question: str):
    """Queue a question; the chat page answers it on the next run."""
    if question.strip():
        st.session_state.pending = question.strip()


def ask_page():
    history = st.session_state.setdefault("history", [])
    pending = st.session_state.pop("pending", None)

    if not history and not pending:
        st.markdown('<div class="rm-hero"><h1>Ask your rulebook.<br><em>Get the exact rule.</em></h1>'
                    '<p>RuleMate reads the official Y25 B.Tech. AI &amp; Data Science regulations and answers '
                    'in plain English, with the section and page behind every answer.</p></div>', unsafe_allow_html=True)
        with st.form("home", clear_on_submit=True):
            question = st.text_area("Your question", height=100, max_chars=rag.MAX_QUESTION_CHARS,
                                    placeholder="For example: What happens if my attendance is below 85%?")
            if st.form_submit_button("Ask RuleMate", icon=":material/send:") and question.strip():
                ask(question)
                st.rerun()
        st.markdown('<div class="rm-label">Popular questions</div>', unsafe_allow_html=True)
        for column_index, column in enumerate(st.columns(2)):
            for question in SUGGESTED[column_index::2]:
                column.button(question, width="stretch", on_click=ask, args=(question,))
        st.markdown('<div class="rm-label">Browse by topic</div>', unsafe_allow_html=True)
        columns = st.columns(3)
        for i, ((name, icon), question) in enumerate(CATEGORIES.items()):
            columns[i % 3].button(name, icon=icon, width="stretch", on_click=ask, args=(question,), help=question)
        return

    for i, turn in enumerate(history):
        with st.chat_message("user", avatar="user"):
            st.markdown(turn["question"].replace("$", r"\$"))
        with st.chat_message("assistant", avatar=":material/menu_book:"):
            ui.show_result(turn["result"], f"chat{i}")

    typed = st.chat_input("Ask another question", max_chars=rag.MAX_QUESTION_CHARS)
    question = pending or typed
    if question:
        with st.chat_message("user", avatar="user"):
            st.markdown(question.replace("$", r"\$"))
        with st.chat_message("assistant", avatar=":material/menu_book:"):
            with st.spinner("Searching the regulations and checking the evidence…"):
                result = rag.answer_question(question, history[-1]["question"] if history else "")
        history.append(dict(question=question, result=result))
        st.rerun()


def fill(**values):
    st.session_state.update(values)


def scenario_page():
    lead("Scenario Simulator", "Describe your situation. RuleMate finds the rules that apply, their conditions, "
         "and what still needs confirming. It does not decide your case.")
    columns = st.columns(len(SCENARIOS))
    for column, (name, text) in zip(columns, SCENARIOS.items()):
        column.button(name, width="stretch", on_click=fill, kwargs=dict(scenario_text=text), help=text)
    with st.form("scenario"):
        text = st.text_area("Your situation", key="scenario_text", height=130, max_chars=rag.MAX_QUESTION_CHARS,
                            placeholder="For example: I missed a mid-semester exam because I was in hospital.")
        submitted = st.form_submit_button("Find the rules", icon=":material/search:")
    if submitted:
        if not text.strip():
            st.info("Describe your situation first.")
            return
        with st.spinner("Matching your situation to the regulations…"):
            st.session_state.scenario_result = (text, rag.analyze_scenario(text))
    if "scenario_result" in st.session_state:
        asked, result = st.session_state.scenario_result
        with st.container(border=True):
            st.caption(f"Situation: {asked}")
            ui.show_result(result, "scenario")


def compare_page():
    lead("Compare Rules", "Pick two academic options. RuleMate looks up both and lays out the documented differences.")
    columns = st.columns(len(COMPARISONS))
    for column, (a, b) in zip(columns, COMPARISONS):
        column.button(f"{a} vs {b}", width="stretch", on_click=fill, kwargs=dict(compare_a=a, compare_b=b))
    with st.form("compare"):
        left, right = st.columns(2)
        first = left.text_input("First", key="compare_a", max_chars=200, placeholder="Minor degree")
        second = right.text_input("Second", key="compare_b", max_chars=200, placeholder="Double Major degree")
        submitted = st.form_submit_button("Compare", icon=":material/compare_arrows:")
    if submitted:
        if not first.strip() or not second.strip():
            st.info("Fill in both boxes to compare.")
            return
        with st.spinner("Finding the rules for both…"):
            st.session_state.compare_result = (f"{first} vs {second}", rag.compare_rules(first, second))
    if "compare_result" in st.session_state:
        asked, result = st.session_state.compare_result
        with st.container(border=True):
            st.caption(asked)
            ui.show_result(result, "compare")


def about_page(retriever):
    lead("How it works", "RuleMate looks up the rule first, then explains it.")
    st.markdown(f"""
1. **Read.** The regulations PDF ({retriever.info.get('pages')} pages) is split into {len(retriever.chunks)} passages. Tables stored as images are read with OCR.
2. **Search.** Your question is matched by meaning and by keywords, then a second model picks the best passages.
3. **Answer.** An AI model (Google Gemini, or Groq as the backup) writes an answer using only those passages.
4. **Check.** Each quote is searched for in the document. A quote that is not there is removed. If none remain, RuleMate says the information is not available.

**What the trust meter means**
""")
    for level, meaning in (("strong", "The whole question is answered and every quote was found in the document."),
                           ("partial", "Only part of the question is covered, a quote was rejected, or a figure needs checking."),
                           ("insufficient", "No verified rule supports an answer, so none is given.")):
        ui.trust_meter(level)
        st.caption(meaning)
    st.info("RuleMate explains the document. For decisions about your own case, confirm with your department or the Dean of Academics office.")


with st.sidebar:
    st.markdown(ui.LOGO, unsafe_allow_html=True)
    page = st.radio("Navigation", [ASK, SCENARIO, COMPARE, ABOUT], label_visibility="collapsed")
    if page == ASK and st.session_state.get("history"):
        st.button("New conversation", icon=":material/add:", width="stretch", on_click=fill, kwargs=dict(history=[]))
    if not (gemini_api_key() or groq_api_key()):
        st.warning("No AI key yet. Add a Groq or Gemini key to the .env file to get written answers.", icon=":material/key:")

try:
    backend = load_backend()
except Exception as exc:
    st.error(f"The rulebook could not be loaded: {exc}")
    st.stop()

if page == ASK:
    ask_page()
elif page == SCENARIO:
    scenario_page()
elif page == COMPARE:
    compare_page()
else:
    about_page(backend)
