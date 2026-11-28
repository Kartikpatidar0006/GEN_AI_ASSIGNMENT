# Run locally: streamlit run app.py
# Folder layout:
#   app.py
#   lab_outputs/study_tip_gpt2/   (model folder exported from the capstone notebook)
import html
import json
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "lab_outputs" / "study_tip_gpt2"
SUMMARY_PATH = BASE_DIR / "lab_outputs" / "evaluation_summary.json"


@st.cache_resource
def load_model(folder: str):
    tok = AutoTokenizer.from_pretrained(folder)
    net = AutoModelForCausalLM.from_pretrained(folder).eval()
    return tok, net


def load_summary() -> dict | None:
    if SUMMARY_PATH.exists():
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return None


def generate_study_tip(topic_text: str) -> str:
    tokenizer, model = load_model(str(MODEL_DIR))
    inputs = tokenizer(
        "Topic: " + topic_text + "\nStudy tip:",
        return_tensors="pt",
    )
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=45,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(
        output[0, inputs.input_ids.shape[1] :],
        skip_special_tokens=True,
    ).strip()


st.set_page_config(
    page_title="Study Tip Generator | ETMMGA304 Capstone",
    page_icon="📘",
    layout="centered",
)

st.markdown(
    """
    <style>
      .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
      }
      .block-container {
        max-width: 860px;
        padding-top: 2rem;
        padding-bottom: 3rem;
      }
      .hero-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
        border: 1.5px solid #BFDBFE;
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 20px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
      }
      .hero-badge {
        display: inline-block;
        background: #DBEAFE;
        color: #1E40AF;
        font-size: 0.88rem;
        font-weight: 800;
        letter-spacing: 0.4px;
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 10px;
      }
      .hero-title {
        font-size: 2.5rem;
        font-weight: 900;
        color: #0F172A;
        margin: 0 0 8px 0;
        line-height: 1.15;
      }
      .hero-sub {
        font-size: 1.12rem;
        font-weight: 600;
        color: #334155;
        margin: 0;
        line-height: 1.5;
      }
      .steps-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin-bottom: 22px;
      }
      .step-box {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
      }
      .step-num {
        font-size: 0.85rem;
        font-weight: 800;
        color: #1D4ED8;
        text-transform: uppercase;
        margin-bottom: 4px;
      }
      .step-title {
        font-size: 1.05rem;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 4px;
      }
      .step-desc {
        font-size: 0.92rem;
        font-weight: 500;
        color: #475569;
        line-height: 1.4;
      }
      .section-label {
        font-size: 1.15rem;
        font-weight: 800;
        color: #0F172A;
        margin: 8px 0 6px 0;
      }
      .tip-card {
        background: #FFFFFF;
        border: 1.5px solid #93C5FD;
        border-left: 7px solid #1D4ED8;
        border-radius: 14px;
        padding: 22px 24px;
        margin: 14px 0 10px 0;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.10);
      }
      .tip-meta {
        font-size: 0.9rem;
        font-weight: 800;
        color: #1D4ED8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 8px;
      }
      .tip-text {
        font-size: 1.45rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.45;
        margin: 0 0 12px 0;
      }
      .prompt-pill {
        display: inline-block;
        background: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 6px 10px;
        font-family: Consolas, monospace;
        font-size: 0.88rem;
        font-weight: 600;
        color: #334155;
      }
      .review-banner {
        background: #FFFBEB;
        border: 1px solid #FCD34D;
        border-radius: 10px;
        padding: 10px 14px;
        font-size: 0.98rem;
        font-weight: 700;
        color: #92400E;
        margin-top: 8px;
        margin-bottom: 16px;
      }
      div[data-testid="stTextInput"] label p {
        font-size: 1.15rem !important;
        font-weight: 800 !important;
        color: #0F172A !important;
      }
      div[data-testid="stTextInput"] input {
        font-size: 1.12rem !important;
        font-weight: 600 !important;
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 2px solid #94A3B8 !important;
        border-radius: 10px !important;
        padding: 12px 14px !important;
      }
      div[data-testid="stTextInput"] input:focus {
        border-color: #1D4ED8 !important;
      }
      div.stButton > button {
        font-size: 1.05rem !important;
        font-weight: 800 !important;
        border-radius: 10px !important;
        padding: 0.55rem 1.25rem !important;
      }
      @media (max-width: 700px) {
        .steps-grid { grid-template-columns: 1fr; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# Hero Banner
st.markdown(
    """
    <div class="hero-card">
      <div class="hero-badge">ETMMGA304 CAPSTONE • FINE-TUNED GPT-2</div>
      <h1 class="hero-title">Study Tip Generator</h1>
      <p class="hero-sub">
        Type any beginner Computer Science or Math topic to generate one short, actionable study tip.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("AI-generated study tips for instructor review.")

if not (MODEL_DIR / "config.json").exists():
    st.error("Run the fine-tuning step and place the exported model beside this app.")
    st.stop()

# How It Works Guide
st.markdown(
    """
    <div class="steps-grid">
      <div class="step-box">
        <div class="step-num">Step 1 • Input</div>
        <div class="step-title">Choose a Topic</div>
        <div class="step-desc">Type any subject below or click a quick sample topic button.</div>
      </div>
      <div class="step-box">
        <div class="step-num">Step 2 • Local GPT-2</div>
        <div class="step-title">Generate Study Tip</div>
        <div class="step-desc">Runs our last-block fine-tuned GPT-2 locally using greedy decoding.</div>
      </div>
      <div class="step-box">
        <div class="step-num">Step 3 • Safeguard</div>
        <div class="step-title">Instructor Review</div>
        <div class="step-desc">Verify clarity and domain accuracy before sharing with students.</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "topic_input" not in st.session_state:
    st.session_state["topic_input"] = ""

st.markdown('<div class="section-label">Quick Sample Topics (Click to Fill & Run)</div>', unsafe_allow_html=True)
sample_topics = [
    ("Pythagoras theorem", "Pythagoras theorem (Strong)"),
    ("vectors", "vectors (Held-out)"),
    ("Python loops", "Python loops (Trained)"),
    ("recursion", "recursion (Weak Case)"),
]
cols = st.columns(len(sample_topics))
clicked_sample = None
for col, (sample_val, sample_label) in zip(cols, sample_topics):
    if col.button(sample_label, use_container_width=True):
        st.session_state["topic_input"] = sample_val
        clicked_sample = sample_val

topic = st.text_input(
    "Enter a study topic",
    key="topic_input",
    max_chars=120,
    placeholder="e.g., Pythagoras theorem, vectors, SQL joins, binary search",
)

generate_clicked = st.button("Generate Study Tip", type="primary", use_container_width=True)

if generate_clicked or clicked_sample is not None:
    if not topic.strip():
        st.warning("Enter a study topic first.")
        st.stop()

    clean_topic = topic.strip()
    with st.spinner("Generating study tip locally with GPT-2..."):
        tip = generate_study_tip(clean_topic)

    display_tip = tip or "No text was generated. Try a more specific topic."
    safe_topic = html.escape(clean_topic)
    safe_tip = html.escape(display_tip)

    st.markdown(
        f"""
        <div class="tip-card">
          <div class="tip-meta">Generated Study Tip • Topic: {safe_topic}</div>
          <p class="tip-text">{safe_tip}</p>
          <div class="prompt-pill">Prompt: Topic: {safe_topic} &rarr; Study tip:</div>
        </div>
        <div class="review-banner">
          ⚠️ AI-generated text. Review before sharing with students.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("AI-generated text. Review before sharing with students.")

summary = load_summary()
if summary:
    st.markdown('<div class="section-label">Model Benchmark Snapshot (10 Held-Out Topics)</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Base GPT-2", f"{summary['base']['mean_total_out_of_6']:.2f} / 6")
    m2.metric("Adapted GPT-2", f"{summary['adapted']['mean_total_out_of_6']:.2f} / 6", delta=f"+{summary['delta_mean_total']:.2f}")
    m3.metric("Readability", f"{summary['adapted']['mean_readability']:.2f} / 2", delta=f"+{summary['adapted']['mean_readability'] - summary['base']['mean_readability']:.2f}")
    m4.metric("Held-Out Wins", f"{summary['topic_outcomes']['adapted_better']} / {summary['held_out_topics']}")

with st.expander("Disclosure, Conditions for Use & Demonstration Checks"):
    st.markdown(
        """
**Model & Adaptation Summary:** `openai-community/gpt2` (`124M`) with only the final Transformer block (`transformer.h[-1]`) fine-tuned on **24 student-authored topic–tip pairs** (`5` epochs, `lr=5e-5`, greedy decoding `do_sample=False`, `max_new_tokens=45`).

**Conditions for Use (Mandatory):**
- **Instructor-in-the-loop only:** An educator must verify factual accuracy, domain sense, and usefulness before sharing any tip with students.
- **Known Limitations:** Small-scale adaptation improves concise formatting (`Readability: 0.30 -> 1.50/2`), but ambiguous terms (e.g., *derivatives*, *binary search*) or complex topics (*recursion*, *database normalization*) can yield off-topic or repetitive text.
- **Privacy:** Runs 100% locally with zero external API calls. Never enter personal or student-identifiable data into the prompt.

**Demonstration Checks:**
1. Click **Generate Study Tip** with an empty box -> shows input warning.
2. Click **Pythagoras theorem** or **vectors** -> shows clear, readable beginner tips.
3. Click **recursion** -> shows a weak generic output (`2/6`) illustrating why instructor review is required.
        """.strip()
    )
