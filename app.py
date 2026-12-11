"""Resume Assistant: Streamlit UI + Groq API.

Paste a resume and a job description to get a match score, stronger bullets,
a cover letter and likely interview questions.
"""

import html
import json
import os
import re

import streamlit as st
from groq import Groq
from pypdf import PdfReader

st.set_page_config(page_title="Resume Assistant", page_icon="📄", layout="wide")

# ---------------------------------------------------------------- config ----
# Groq retires models from time to time. If one stops working, pick another in
# the sidebar ("Custom model ID") or edit this list. See console.groq.com/docs/models
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.6-27b"]
MAX_RESUME_CHARS = 9000   # keeps requests inside Groq's free-tier limits
MAX_JD_CHARS = 6000

RECRUITER = (
    "You are a senior recruiter and ATS specialist. Be honest and specific. "
    "Never invent experience, employers, dates or numbers the candidate did not provide."
)

# ------------------------------------------------------------------- style ----
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=DM+Sans:wght@400;500;600&display=swap');

@property --pct { syntax: '<number>'; inherits: false; initial-value: 0; }

:root {
  --bg: #0B1F2A;  --surface: #112B38;  --surface2: #17394A;  --line: #25505F;
  --text: #E9F2F3; --muted: #93B2BA;
  --amber: #FFB547; --mint: #5FE3B4;  --coral: #FF8A7A;
}

.stApp { background: var(--bg); color: var(--text); font-family: 'DM Sans', sans-serif; }
.stApp p, .stApp li, .stApp label { color: var(--text); }
[data-testid="stCaptionContainer"] p { color: var(--muted); }
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container { max-width: 1100px; padding-top: 2.6rem; padding-bottom: 4rem; }

.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
  font-family: 'Bricolage Grotesque', sans-serif; color: var(--text); letter-spacing: -0.01em;
}

/* hero */
.stApp .hero { margin-bottom: 2.2rem; }
.stApp .hero h1 {
  font-size: clamp(2.1rem, 4.4vw, 3.5rem); font-weight: 700; line-height: 1.04;
  margin: 0 0 .7rem; padding: 0;
}
.stApp .hero p { color: var(--muted); max-width: 56ch; font-size: 1.08rem; line-height: 1.55; }

/* sidebar */
[data-testid="stSidebar"] { background: #09171F; border-right: 1px solid var(--line); }

/* inputs */
.stTextArea textarea, .stTextInput input {
  background: var(--surface) !important; color: var(--text) !important;
  border-radius: 10px !important;
}
[data-baseweb="textarea"], [data-baseweb="base-input"], [data-baseweb="select"] > div {
  background: var(--surface) !important; border-color: var(--line) !important; border-radius: 10px !important;
}
[data-baseweb="select"] * { color: var(--text) !important; }
[data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul {
  background: var(--surface2) !important;
}
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { color: var(--text) !important; }
[data-testid="stFileUploaderDropzone"] {
  background: var(--surface); border: 1px dashed var(--line); border-radius: 12px;
}
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small { color: var(--muted); }
[data-testid="stFileUploaderDropzone"] button {
  background: var(--surface2); color: var(--text); border: 1px solid var(--line);
}

/* buttons */
.stButton > button, .stDownloadButton > button {
  border-radius: 10px; border: 1px solid var(--line); background: var(--surface2);
  color: var(--text); font-weight: 600; padding: .55rem 1.2rem;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--amber); color: var(--amber); }
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background: var(--amber); border-color: var(--amber); color: #0B1F2A;
}
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
  background: #FFC46B; border-color: #FFC46B; color: #0B1F2A;
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible { outline: 2px solid var(--amber); outline-offset: 2px; }

/* tabs */
button[data-baseweb="tab"] { color: var(--muted); }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--amber); }
[data-baseweb="tab-highlight"] { background-color: var(--amber) !important; }
[data-baseweb="tab-border"] { background-color: var(--line) !important; }

/* the one memorable thing: the match ring */
.stApp .ring {
  width: 176px; height: 176px; border-radius: 50%; display: grid; place-items: center;
  background: conic-gradient(var(--amber) calc(var(--pct) * 1%), var(--surface2) 0);
  animation: fill 1.4s cubic-bezier(.2, .7, .2, 1) both;
}
@keyframes fill { from { --pct: 0; } }
.stApp .ring-in {
  width: 144px; height: 144px; border-radius: 50%; background: var(--bg);
  display: flex; flex-direction: column; align-items: center; justify-content: center;
}
.stApp .ring-in b { font: 700 3.1rem/1 'Bricolage Grotesque', sans-serif; color: var(--text); }
.stApp .ring-in span { color: var(--muted); font-size: .85rem; margin-top: .25rem; }
@media (prefers-reduced-motion: reduce) { .stApp .ring { animation: none; } }

.stApp p.verdict { font-size: 1.25rem; line-height: 1.45; margin: .2rem 0 1.1rem; }
.stApp p.mini { color: var(--muted); font-size: .9rem; margin: .3rem 0 .4rem; }
.chip {
  display: inline-block; padding: .28rem .75rem; margin: 0 .4rem .4rem 0;
  border-radius: 999px; font-size: .86rem; border: 1px solid;
}
.chip.ok   { color: var(--mint);  border-color: rgba(95,227,180,.45);  background: rgba(95,227,180,.08); }
.chip.miss { color: var(--coral); border-color: rgba(255,138,122,.5);  background: rgba(255,138,122,.08); }

.stApp .paper {
  background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
  padding: 1.5rem 1.7rem; line-height: 1.7; max-width: 72ch; margin-bottom: 1rem;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------- helpers ----
def secret_key() -> str:
    """API key stored in Streamlit secrets or an environment variable (never in the code)."""
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


def read_upload(file) -> str:
    if file.name.lower().endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    return file.getvalue().decode("utf-8", errors="ignore").strip()


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def to_score(value) -> int:
    try:
        return max(0, min(100, int(float(re.sub(r"[^\d.]", "", str(value))))))
    except ValueError:
        return 0


def ask(client, model, system, user, json_mode=False, temperature=0.4, max_tokens=3500) -> str:
    params = dict(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        max_completion_tokens=max_tokens,
    )
    if model.startswith("openai/gpt-oss"):
        params["extra_body"] = {"reasoning_effort": "low"}  # faster, cheaper answers
    if json_mode:
        try:
            res = client.chat.completions.create(**params, response_format={"type": "json_object"})
        except Exception:  # some models don't support JSON mode; retry without it
            res = client.chat.completions.create(**params)
    else:
        res = client.chat.completions.create(**params)
    return strip_thinking(res.choices[0].message.content or "")


def chips(items, kind: str) -> str:
    return "".join(f'<span class="chip {kind}">{html.escape(str(i))}</span>' for i in (items or []))


def bullets(items) -> str:
    return "\n".join(f"- {i}" for i in (items or [])) or "- Nothing flagged."


# ----------------------------------------------------------------- sidebar ----
with st.sidebar:
    st.markdown("### Settings")
    typed_key = st.text_input("Groq API key", type="password", placeholder="gsk_...")
    saved_key = secret_key()
    api_key = typed_key.strip() or saved_key
    if saved_key and not typed_key:
        st.caption("Using the key saved in this app's secrets.")
    else:
        st.caption("Get a free key at [console.groq.com/keys](https://console.groq.com/keys).")
    model_choice = st.selectbox("Model", MODELS)
    custom_model = st.text_input("Custom model ID", placeholder="Optional",
                                 help="Use this if Groq renames or retires a model.")
    model = custom_model.strip() or model_choice
    st.divider()
    st.caption("Your text is sent to Groq to generate results. This app does not save it.")

client = Groq(api_key=api_key) if api_key else None

# -------------------------------------------------------------------- hero ----
st.markdown(
    '<div class="hero"><h1>Make your resume fit the job.</h1>'
    "<p>Paste a resume and a job description. You get a match score, stronger bullets, "
    "a cover letter and the questions you are likely to be asked.</p></div>",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ inputs ----
col_a, col_b = st.columns(2, gap="large")

with col_a:
    st.markdown("### Your resume")
    upload = st.file_uploader("Upload a resume", type=["pdf", "txt", "md"], label_visibility="collapsed")
    pasted = st.text_area("Or paste it here", height=300, placeholder="Paste your resume text...")
    resume = ""
    if upload is not None:
        try:
            resume = read_upload(upload)
            st.caption(f"Read {len(resume.split()):,} words from {upload.name}.")
        except Exception:
            st.error("Could not read that file. Paste the text instead.")
    resume = resume or pasted.strip()

with col_b:
    st.markdown("### The job")
    t1, t2 = st.columns(2)
    job_title = t1.text_input("Job title (optional)")
    company = t2.text_input("Company (optional)")
    jd = st.text_area("Paste the job description", height=300,
                      placeholder="Paste the full job description...").strip()

target = " at ".join(x for x in [job_title.strip(), company.strip()] if x) or "the role in the job description"
context = f"TARGET ROLE: {target}\n\nRESUME:\n{resume[:MAX_RESUME_CHARS]}\n\nJOB DESCRIPTION:\n{jd[:MAX_JD_CHARS]}"


def run(key: str, spinner_text: str, user_prompt: str, **kwargs) -> None:
    """Call Groq and keep the answer in session state so it survives reruns."""
    if not resume or not jd:
        st.warning("Add your resume and the job description first.")
        return
    if client is None:
        st.error("Add your Groq API key in the sidebar.")
        return
    with st.spinner(spinner_text):
        try:
            st.session_state[key] = ask(client, model, RECRUITER, user_prompt, **kwargs)
        except Exception as exc:
            st.error(f"Groq request failed: {exc}")


st.write("")
if st.button("Analyze my resume", type="primary"):
    for old in ("analysis", "rewrite", "cover", "prep"):
        st.session_state.pop(old, None)
    run(
        "analysis_raw",
        "Reading your resume against the job...",
        "Compare the resume to the job description and reply with a JSON object only. Keys: "
        "score (integer 0-100 for how well the resume shows the skills, experience and keywords the job asks for), "
        "verdict (one honest sentence), "
        "matched_keywords (up to 12 strings found in both), "
        "missing_keywords (up to 12 important strings from the job missing in the resume), "
        "strengths (3 short strings), gaps (3 short strings), "
        "quick_wins (3 concrete edits to make to the resume).\n\n" + context,
        json_mode=True, temperature=0.2,
    )
    raw = st.session_state.pop("analysis_raw", None)
    if raw:
        try:
            st.session_state["analysis"] = parse_json(raw)
        except Exception:
            st.error("The model's reply could not be read. Try again or pick another model.")

# ----------------------------------------------------------------- results ----
data = st.session_state.get("analysis")
if data:
    st.write("")
    score = to_score(data.get("score", 0))
    left, right = st.columns([1, 2.6], gap="large")
    with left:
        st.markdown(
            f'<div class="ring" style="--pct:{score}"><div class="ring-in">'
            f"<b>{score}</b><span>out of 100</span></div></div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(f'<p class="verdict">{html.escape(str(data.get("verdict", "")))}</p>', unsafe_allow_html=True)
        st.markdown('<p class="mini">Keywords you already cover</p>' + chips(data.get("matched_keywords"), "ok"),
                    unsafe_allow_html=True)
        st.markdown('<p class="mini">Keywords to work in</p>' + chips(data.get("missing_keywords"), "miss"),
                    unsafe_allow_html=True)

    st.write("")
    tab_match, tab_rewrite, tab_cover, tab_prep = st.tabs(
        ["Match details", "Rewrite bullets", "Cover letter", "Interview prep"]
    )

    with tab_match:
        c1, c2, c3 = st.columns(3, gap="large")
        c1.markdown("#### Strengths\n" + bullets(data.get("strengths")))
        c2.markdown("#### Gaps\n" + bullets(data.get("gaps")))
        c3.markdown("#### Quick wins\n" + bullets(data.get("quick_wins")))

    with tab_rewrite:
        st.caption("Picks the weakest bullets in your resume and shows a stronger version. "
                   "Replace placeholders like [X%] with your real numbers.")
        if st.button("Rewrite my bullets"):
            run("rewrite", "Rewriting your bullets...",
                "Pick the 6 weakest or most generic bullet points in the resume for this role. For each, show "
                "**Before** (the original) and **After** (a stronger version: action verb, outcome, and the job's "
                "keywords where they honestly fit). If a number would help but is not in the resume, use a "
                "placeholder such as [X%]. Do not invent facts. Markdown only.\n\n" + context)
        if st.session_state.get("rewrite"):
            st.markdown(st.session_state["rewrite"])

    with tab_cover:
        k1, k2 = st.columns([1, 1.4])
        name = k1.text_input("Your name (optional)")
        tone = k2.radio("Tone", ["Professional", "Warm", "Direct"], horizontal=True)
        if st.button("Write cover letter"):
            run("cover", "Writing your cover letter...",
                f"Write a cover letter for {target}. Tone: {tone}. Three short paragraphs, under 250 words. "
                "Use only facts from the resume and connect two or three real achievements to what the job asks for. "
                f"Sign off as {name.strip() or '[Your name]'}. Plain text only, no markdown, letter text only.\n\n"
                + context, temperature=0.6)
        letter = st.session_state.get("cover")
        if letter:
            st.markdown(f'<div class="paper">{html.escape(letter).replace(chr(10), "<br>")}</div>',
                        unsafe_allow_html=True)
            st.download_button("Download as .txt", letter, file_name="cover_letter.txt")

    with tab_prep:
        st.caption("Questions you are likely to face, with a hint on answering each from your own experience.")
        if st.button("Generate interview questions"):
            run("prep", "Preparing interview questions...",
                "List 8 questions an interviewer for this role is likely to ask this candidate: a mix of "
                "role-specific, behavioral, and two that probe the gaps between the resume and the job. "
                "For each, put the question in bold and add a one-to-two line tip on how to answer using real "
                "experience from the resume. Markdown only.\n\n" + context, temperature=0.5)
        if st.session_state.get("prep"):
            st.markdown(st.session_state["prep"])
