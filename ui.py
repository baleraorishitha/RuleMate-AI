"""Look and feel of RuleMate AI: styles and reusable display pieces."""
import html
import re

import pymupdf
import streamlit as st

from config import PDF_PATH

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Sora:wght@600;700&display=swap');
.stApp { background: radial-gradient(900px 480px at 75% -10%, rgba(124,58,237,.22), transparent 70%), #0A0F24; }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 920px; padding-top: 2.6rem; padding-bottom: 7rem; }
h1, h2, h3, .rm-brand { font-family: 'Sora', 'Segoe UI', sans-serif !important; letter-spacing: -.02em; }

[data-testid="stSidebar"] { background: #0D1330; border-right: 1px solid #222B55; }
.rm-logo { display: flex; align-items: center; gap: .7rem; margin-bottom: 1.2rem; }
.rm-mark { width: 40px; height: 40px; border-radius: 11px; flex: none; display: grid; place-items: center;
  background: linear-gradient(140deg, #A78BFA, #6D28D9); }
.rm-brand { font-weight: 700; font-size: 1.08rem; color: #fff; line-height: 1.2; }
.rm-tag { color: #A9B1D6; font-size: .78rem; }
[data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [data-testid="stRadio"] > div { width: 100%; }
[data-testid="stSidebar"] [role="radiogroup"] > * { width: 100%; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .25rem; width: 100%; }
[data-testid="stSidebar"] [role="radiogroup"] label { width: 100%; padding: .55rem .75rem; border-radius: 10px; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #18204A; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: #2A2163; }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child:not(:last-child) { display: none; }

.rm-hero h1 { font-size: clamp(2rem, 5vw, 3rem); line-height: 1.12; color: #fff; padding: 0; margin: 0 0 .7rem; }
.rm-hero h1 em { font-style: normal; color: #B79CFF; }
.rm-hero p, .rm-lead { color: #B4BCE0; font-size: 1.04rem; max-width: 62ch; margin-bottom: 1.2rem; }
.rm-label { color: #B4BCE0; font-weight: 600; font-size: .92rem; margin: 1.3rem 0 .5rem; }

.stButton button, .stFormSubmitButton button { border-radius: 12px; border: 1px solid #2B3566; transition: border-color .15s, background .15s; }
.stButton button[kind="secondary"] { background: #121938; color: #DDE1F7; min-height: 3rem; }
.stButton button[kind="secondary"]:hover { border-color: #8B5CF6; background: #1A2250; color: #fff; }
.stButton button[kind="primary"], .stFormSubmitButton button { background: #7C3AED; border-color: #7C3AED; color: #fff; font-weight: 600; }
.stFormSubmitButton button:hover { background: #6D28D9; border-color: #A78BFA; color: #fff; }
.stButton button p { white-space: normal !important; overflow: visible !important; text-overflow: clip !important; line-height: 1.35; }
.stButton button div, .stButton button span { white-space: normal !important; }
[data-testid="stSidebar"] [data-testid="stElementContainer"] { width: 100% !important; }
button:focus-visible { outline: 2px solid #C4B5FD !important; outline-offset: 2px; }
[data-testid="stForm"] { background: #111838; border: 1px solid #2B3566; border-radius: 18px; padding: 1.1rem; }
[data-testid="stForm"] textarea, [data-testid="stForm"] input { font-size: 1.04rem; }

[data-testid="stChatMessage"] { background: #111838; border: 1px solid #232C58; border-radius: 16px; padding: 1rem 1.1rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: #221B52; border-color: #3B2F85; }
[data-testid="stExpander"] details { background: #0E1431; border: 1px solid #2B3566; border-radius: 12px; }

.rm-trust { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem .8rem; margin: .9rem 0 .7rem; font-size: .9rem; }
.rm-bars { display: inline-flex; gap: 4px; }
.rm-bars i { width: 26px; height: 7px; border-radius: 4px; background: #2B3566; }
.rm-trust b { color: #fff; } .rm-trust span.why { color: #A9B1D6; }
.strong .on { background: #34D399; } .partial .on { background: #FBBF24; } .insufficient .on { background: #F87171; }
.rm-excerpt { background: #171F47; border-radius: 10px; padding: .8rem 1rem; color: #E8EAF6; white-space: pre-wrap;
  line-height: 1.6; font-size: .94rem; overflow-wrap: anywhere; }
.rm-excerpt table { border-collapse: collapse; width: 100%; white-space: normal; }
.rm-excerpt td { border-bottom: 1px solid #2B3566; padding: .35rem .4rem; vertical-align: top; }
.rm-excerpt td:first-child { color: #B4BCE0; width: 45%; }
.rm-meta { color: #B4BCE0; font-size: .86rem; margin-bottom: .5rem; }
.rm-none { background: #2A1830; border: 1px solid #6B2F4B; border-radius: 12px; padding: .9rem 1rem; color: #FBD5DF; }
.rm-none small { display: block; color: #D3A9BA; margin-top: .3rem; font-size: .88rem; }
</style>
"""

LOGO = """<div class="rm-logo"><div class="rm-mark"><svg width="22" height="22" viewBox="0 0 24 24" fill="none"
 stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
 <path d="M4 5a2 2 0 0 1 2-2h13v15H6a2 2 0 0 0-2 2z"/><path d="M4 20a2 2 0 0 0 2 2h13v-4"/><path d="m8.5 10.5 2.2 2.2 4.3-4.4"/></svg></div>
 <div><div class="rm-brand">RULEMATE AI</div><div class="rm-tag">Your Academic Rules. Decoded.</div></div></div>"""

TRUST = {
    "strong": (3, "Strong evidence", "Every quote was matched to the regulations."),
    "partial": (2, "Partial evidence", "The regulations cover part of this, or a detail needs checking."),
    "insufficient": (1, "Insufficient evidence", "No supporting rule was found."),
}


def trust_meter(coverage: str):
    level, label, why = TRUST[coverage]
    bars = "".join(f'<i class="{"on" if i < level else ""}"></i>' for i in range(3))
    st.markdown(f'<div class="rm-trust {coverage}"><span class="rm-bars" aria-hidden="true">{bars}</span>'
                f'<b>{label}</b><span class="why">{why}</span></div>', unsafe_allow_html=True)


def excerpt_html(text: str) -> str:
    """Show plain rules as text and table rows as small tables. All text is escaped."""
    out = []
    for line in text.split("\n"):
        if " | " in line:
            rows = "".join(
                "<tr><td>{}</td><td>{}</td></tr>".format(*map(html.escape, cell.split(": ", 1)))
                if ": " in cell else f"<tr><td colspan=2>{html.escape(cell)}</td></tr>"
                for cell in line.split(" | "))
            out.append(f"<table>{rows}</table>")
        else:
            out.append(html.escape(line) + "\n")
    return f'<div class="rm-excerpt">{"".join(out).strip()}</div>'


@st.cache_data(show_spinner=False, max_entries=40)
def page_image(page: int, excerpt: str) -> bytes:
    """Render the original PDF page with the cited passage highlighted."""
    with pymupdf.open(PDF_PATH) as doc:
        pdf_page = doc[page - 1]
        lines = pdf_page.get_text("words")
        wanted = [re.sub(r"\W", "", w).lower() for w in excerpt.split()]
        wanted = [w for w in wanted if w]
        words = [(re.sub(r"\W", "", w[4]).lower(), w) for w in lines]
        words = [w for w in words if w[0]]
        # Longest run of consecutive words shared by the page and the excerpt.
        best, start, previous = 0, 0, {}
        for i, (token, _) in enumerate(words):
            current = {}
            for j, target in enumerate(wanted):
                if token == target:
                    current[j] = previous.get(j - 1, 0) + 1
                    if current[j] > best:
                        best, start = current[j], i - current[j] + 1
            previous = current
        if best >= 4:
            for _, w in words[start:start + best]:
                pdf_page.add_highlight_annot(pymupdf.Rect(w[:4]))
        return pdf_page.get_pixmap(dpi=110).tobytes("png")


def evidence_cards(sources: list[dict], key: str, title="Evidence Lens", open_first=True):
    st.markdown(f'<div class="rm-label">{title}</div>', unsafe_allow_html=True)
    for i, source in enumerate(sources):
        with st.expander(f"{source['section']}  ·  PDF page {source['page']}", expanded=open_first and i == 0,
                         icon=":material/article:"):
            st.markdown(f'<div class="rm-meta">Regulation section: <b>{html.escape(source["section"])}</b> · '
                        f'Original PDF page {source["page"]}</div>{excerpt_html(source["excerpt"])}',
                        unsafe_allow_html=True)
            if st.toggle("Show the original page", key=f"{key}-{i}"):
                st.image(page_image(source["page"], source["excerpt"]), width="stretch")


def show_result(result: dict, key: str):
    """Display one backend answer: text, trust meter, warnings and evidence."""
    if result.get("error"):
        st.warning(result["answer"], icon=":material/cloud_off:")
        if result.get("related"):
            st.caption("These are raw search results from the document, not an answer.")
            evidence_cards(result["related"], key, "Closest passages found", open_first=False)
        return
    if result["evidence_status"] == "insufficient":
        st.markdown(f'<div class="rm-none">{html.escape(result["answer"])}<small>RuleMate only answers from the '
                    'official document. Try rephrasing, or ask your department office.</small></div>', unsafe_allow_html=True)
        trust_meter("insufficient")
        return
    st.markdown(result["answer"].replace("$", r"\$"))
    trust_meter(result["evidence_coverage"])
    for note in result.get("notes", []):
        st.caption(f":material/info: {note}")
    evidence_cards(result["sources"], key)
