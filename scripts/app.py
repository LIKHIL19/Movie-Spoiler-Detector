import base64
from pathlib import Path

import streamlit as st
from streamlit_autorefresh import st_autorefresh
from predictor import predict_review


# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Movie Spoiler Detector",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# BACKGROUND IMAGE SETTINGS
# Use your real local image path here.
#
# IMPORTANT:
# - On Windows, "Downloads" is more common than "Download"
# - Supported extensions: .png, .jpg, .jpeg, .webp
#
# Examples:
# BACKGROUND_IMAGE_PATH = r"C:\Users\mopur\Downloads\840ff3a52891f83e67b511bc09bd4bc8.jpg"
# BACKGROUND_IMAGE_PATH = r"D:\random_folder\cinematic_blue_background.png"
#
# If the file is not found or cannot be read, the app falls back
# to the blue gradient background automatically.
# =========================================================
BACKGROUND_IMAGE_PATH = r"C:\PROJECTS\Movie Spoiler Detector\movie-spoiler-detector\movie spoiler project background image.jpg"
# Optional: set to True if you want to see image path debug details in the UI
SHOW_BG_DEBUG_IN_APP = False


# =========================================================
# QUOTES
# =========================================================
# =========================================================
# QUOTES
# =========================================================
QUOTES = [
    "Some reviews do not discuss the movie. They give it away.",
    "One sentence can ruin a twist you waited two hours for.",
    "A spoiler does not ask for permission.",
    "Read reviews carefully. Some of them reveal too much.",
    "The danger is not the movie. It is the review.",
]

if "quote_index" not in st.session_state:
    st.session_state["quote_index"] = 0

# Auto-rotate only before a result is shown
if st.session_state.get("last_result") is None:
    refresh_count = st_autorefresh(interval=5000, key="quote_refresh")
    st.session_state["quote_index"] = refresh_count % len(QUOTES)

current_quote = QUOTES[st.session_state["quote_index"]]


# =========================================================
# HELPERS
# =========================================================
def get_image_base64(image_path: str):
    """
    Returns (data_uri, debug_info)
    data_uri -> base64 data URI or None
    debug_info -> dictionary with details for debugging
    """
    path = Path(image_path)

    debug_info = {
        "raw_path": image_path,
        "absolute_path": str(path.resolve(strict=False)),
        "exists": path.exists(),
        "is_file": path.is_file(),
        "suffix": path.suffix.lower(),
        "status": "",
        "error": "",
    }

    if not path.exists():
        debug_info["status"] = "File does not exist"
        return None, debug_info

    if not path.is_file():
        debug_info["status"] = "Path exists but is not a file"
        return None, debug_info

    suffix = path.suffix.lower()
    if suffix not in [".png", ".jpg", ".jpeg", ".webp"]:
        debug_info["status"] = "Unsupported extension"
        return None, debug_info

    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }

    try:
        with open(path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        debug_info["status"] = "Loaded successfully"
        return f"data:{mime_map[suffix]};base64,{encoded}", debug_info
    except Exception as e:
        debug_info["status"] = "Failed while reading file"
        debug_info["error"] = str(e)
        return None, debug_info


def get_result_theme(predicted_label: str, risk_level: str):
    if predicted_label == "Spoiler":
        if risk_level == "High Spoiler Risk":
            return {
                "banner_bg": "linear-gradient(135deg, rgba(13, 25, 45, 0.96) 0%, rgba(180, 52, 31, 0.92) 100%)",
                "headline": "Spoiler Detected",
            }
        return {
            "banner_bg": "linear-gradient(135deg, rgba(8, 27, 54, 0.96) 0%, rgba(245, 158, 11, 0.88) 100%)",
            "headline": "Possible Spoiler",
        }

    return {
        "banner_bg": "linear-gradient(135deg, rgba(5, 35, 74, 0.96) 0%, rgba(17, 147, 136, 0.88) 100%)",
        "headline": "Likely Safe",
    }


def metric_card(title: str, value: str, subtext: str = ""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            {f'<div class="metric-subtext">{subtext}</div>' if subtext else ''}
        </div>
        """,
        unsafe_allow_html=True
    )


def build_explanation(result: dict) -> str:
    predicted_label = result.get("predicted_label", "")
    risk_level = result.get("risk_level", "")
    terms = [item["term"] for item in result.get("top_spoiler_terms", [])[:4]]

    if predicted_label == "Spoiler":
        if terms:
            joined = ", ".join(terms)
            return (
                f"The model flagged this review because it found terms or phrases "
                f"that commonly appear in spoiler-like plot revelations, such as: {joined}."
            )
        return (
            "The model found wording patterns that often indicate plot revelation, "
            "twists, endings, or hidden story details."
        )

    if risk_level == "Possibly Spoiler":
        return (
            "This review is not strongly spoiler-heavy, but it contains some language "
            "that hints at important story information."
        )

    if terms:
        joined = ", ".join(terms)
        return (
            f"This review was classified as likely safe. Some notable terms were detected "
            f"({joined}), but not strongly enough to cross the spoiler decision boundary."
        )

    return (
        "This review was classified as likely safe because the wording does not strongly "
        "match spoiler-oriented patterns learned by the model."
    )


# =========================================================
# SESSION STATE
# =========================================================
if "review_input" not in st.session_state:
    st.session_state["review_input"] = ""

if "last_result" not in st.session_state:
    st.session_state["last_result"] = None

if "quote_index" not in st.session_state:
    st.session_state["quote_index"] = 0


# =========================================================
# BACKGROUND LOADING
# =========================================================
bg_data_uri, bg_debug = get_image_base64(BACKGROUND_IMAGE_PATH)

if bg_data_uri:
    background_css = f"""
    .stApp {{
        background:
            linear-gradient(180deg, rgba(2, 8, 23, 0.84) 0%, rgba(3, 14, 31, 0.90) 35%, rgba(2, 8, 23, 0.96) 100%),
            url("{bg_data_uri}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
        color: #e5eefc;
    }}
    """
else:
    background_css = """
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(59, 130, 246, 0.22) 0%, rgba(2, 8, 23, 0.00) 28%),
            radial-gradient(circle at top right, rgba(34, 211, 238, 0.12) 0%, rgba(2, 8, 23, 0.00) 25%),
            linear-gradient(180deg, #020817 0%, #061226 55%, #020817 100%);
        background-attachment: fixed;
        color: #e5eefc;
    }
    """


# =========================================================
# STYLES
# =========================================================
st.markdown(
    f"""
    <style>
        {background_css}

        html, body, [class*="css"] {{
            font-family: "Inter", "Segoe UI", sans-serif;
        }}

        .block-container {{
            max-width: 1320px;
            padding-top: 1.2rem;
            padding-bottom: 2.5rem;
        }}

        [data-testid="stHeader"] {{
            background: rgba(0, 0, 0, 0);
        }}

        [data-testid="stToolbar"] {{
            right: 1rem;
        }}

        .topbar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.4rem 0 1.2rem 0;
            margin-bottom: 0.5rem;
        }}

        .brand-wrap {{
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }}

        .brand-icon {{
            width: 44px;
            height: 44px;
            border-radius: 14px;
            background: linear-gradient(135deg, rgba(59,130,246,0.95), rgba(34,211,238,0.78));
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.25rem;
            box-shadow: 0 10px 24px rgba(14, 165, 233, 0.24);
        }}

        .brand-title {{
            font-size: 1.2rem;
            font-weight: 800;
            color: #f8fbff;
            letter-spacing: -0.3px;
        }}

        .brand-sub {{
            font-size: 0.86rem;
            color: #9fb3d9;
            margin-top: 0.12rem;
        }}

        .top-pill {{
            padding: 0.55rem 0.95rem;
            border-radius: 999px;
            background: rgba(8, 23, 46, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
            color: #d8e8ff;
            font-size: 0.84rem;
            font-weight: 600;
            backdrop-filter: blur(10px);
        }}

        .hero-wrap {{
            margin-top: 0.2rem;
            margin-bottom: 1.4rem;
        }}

        .hero-panel {{
            background:
                linear-gradient(135deg, rgba(8, 20, 40, 0.76) 0%, rgba(8, 24, 48, 0.56) 100%);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 28px;
            padding: 2.1rem 2rem 1.6rem 2rem;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.30);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
        }}

        .hero-quote-wrap {{
            position: relative;
            padding: 0.4rem 0.1rem 0.2rem 0.1rem;
            margin-bottom: 1.2rem;
        }}

        .hero-quote-mark {{
            font-size: 4.8rem;
            line-height: 1;
            font-weight: 900;
            color: rgba(96, 165, 250, 0.18);
            margin-bottom: -1.6rem;
            user-select: none;
        }}

        .hero-quote {{
            max-width: 920px;
            font-size: 3rem;
            line-height: 1.12;
            font-weight: 900;
            color: #ffffff;
            letter-spacing: -1px;
            margin-bottom: 1rem;
        }}

        .hero-quote-author {{
            font-size: 1rem;
            color: #9fb3d9;
            line-height: 1.7;
            font-weight: 600;
        }}

        .quote-controls {{
            margin-top: 0.3rem;
            margin-bottom: 0.6rem;
        }}

        .section-title {{
            font-size: 1.18rem;
            font-weight: 800;
            color: #ffffff;
            margin-bottom: 0.8rem;
            letter-spacing: -0.3px;
        }}

        .glass-card {{
            background: rgba(10, 25, 47, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 22px;
            padding: 1.2rem;
            box-shadow: 0 18px 45px rgba(0, 0, 0, 0.28);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
        }}

        .result-banner {{
            border-radius: 26px;
            padding: 1.4rem 1.55rem;
            color: white;
            box-shadow: 0 16px 38px rgba(0, 0, 0, 0.30);
            border: 1px solid rgba(255,255,255,0.08);
            margin-bottom: 1rem;
        }}

        .result-label {{
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 1.4px;
            opacity: 0.9;
            margin-bottom: 0.45rem;
            font-weight: 700;
        }}

        .result-headline {{
            font-size: 2rem;
            font-weight: 900;
            line-height: 1.1;
            margin-bottom: 0.35rem;
            letter-spacing: -0.6px;
        }}

        .result-subtext {{
            font-size: 1rem;
            color: rgba(255,255,255,0.9);
            line-height: 1.6;
        }}

        .metric-card {{
            background: rgba(245, 250, 255, 0.92);
            color: #0f172a;
            border-radius: 20px;
            padding: 1.1rem 1rem;
            min-height: 116px;
            text-align: center;
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.20);
        }}

        .metric-title {{
            font-size: 0.9rem;
            color: #5f6f89;
            margin-bottom: 0.45rem;
            font-weight: 700;
        }}

        .metric-value {{
            font-size: 1.55rem;
            font-weight: 900;
            line-height: 1.15;
            color: #0f172a;
        }}

        .metric-subtext {{
            margin-top: 0.3rem;
            font-size: 0.82rem;
            color: #64748b;
        }}

        .highlight-box {{
            background: rgba(7, 20, 39, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 20px;
            padding: 1.35rem;
            color: #f8fbff;
            line-height: 2;
            font-size: 1.05rem;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.03);
        }}

        .term-chip {{
            display: inline-block;
            background: linear-gradient(135deg, #ffb347 0%, #ff7a45 100%);
            color: #111827;
            padding: 0.55rem 0.95rem;
            border-radius: 999px;
            font-weight: 800;
            font-size: 0.92rem;
            margin-right: 0.55rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 8px 18px rgba(255, 153, 51, 0.18);
        }}

        .side-note {{
            color: #bcd0f0;
            font-size: 0.95rem;
            line-height: 1.8;
        }}

        .muted-note {{
            color: #95a8c8;
            font-size: 0.88rem;
            line-height: 1.7;
        }}

        .empty-state {{
            text-align: center;
            padding: 1.8rem 1.2rem;
            color: #c9daf4;
        }}

        .empty-title {{
            font-size: 1.3rem;
            font-weight: 800;
            color: #ffffff;
            margin-bottom: 0.45rem;
        }}

        .empty-sub {{
            color: #9fb3d9;
            font-size: 0.98rem;
            line-height: 1.7;
            max-width: 650px;
            margin: 0 auto;
        }}

        .bg-debug {{
            margin-bottom: 1rem;
            background: rgba(10, 25, 47, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            color: #d8e8ff;
            font-size: 0.9rem;
            line-height: 1.8;
        }}

        .bg-debug strong {{
            color: #ffffff;
        }}

        div[data-testid="stTextArea"] textarea {{
            background: rgba(5, 15, 30, 0.70) !important;
            color: #f8fbff !important;
            border-radius: 18px !important;
            border: 1px solid rgba(148, 163, 184, 0.16) !important;
            font-size: 1rem !important;
            line-height: 1.7 !important;
            padding: 1rem !important;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.02) !important;
        }}

        div[data-testid="stTextArea"] label {{
            color: #dbeafe !important;
            font-weight: 700 !important;
            font-size: 0.98rem !important;
        }}

        .stButton > button {{
            border-radius: 16px !important;
            font-weight: 800 !important;
            padding: 0.88rem 1rem !important;
            transition: all 0.25s ease !important;
            border: 1px solid rgba(148, 163, 184, 0.16) !important;
        }}

        div[data-testid="stHorizontalBlock"] .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #2563eb 0%, #0ea5e9 100%) !important;
            color: white !important;
            box-shadow: 0 10px 24px rgba(37, 99, 235, 0.30) !important;
        }}

        div[data-testid="stHorizontalBlock"] .stButton > button[kind="primary"]:hover {{
            transform: translateY(-1px);
            box-shadow: 0 14px 30px rgba(37, 99, 235, 0.36) !important;
        }}

        .stButton > button:not([kind="primary"]) {{
            background: rgba(8, 20, 40, 0.70) !important;
            color: #e5eefc !important;
        }}

        .stButton > button:not([kind="primary"]):hover {{
            border-color: rgba(96, 165, 250, 0.35) !important;
            color: #ffffff !important;
        }}

        .note-footer {{
            margin-top: 0.8rem;
            color: #8fa6c9;
            font-size: 0.84rem;
            line-height: 1.6;
        }}

        .spacer-sm {{
            height: 0.3rem;
        }}

        .spacer-md {{
            height: 0.8rem;
        }}

        @media (max-width: 900px) {{
            .hero-quote {{
                font-size: 2.1rem;
                line-height: 1.18;
            }}

            .topbar {{
                flex-direction: column;
                align-items: flex-start;
                gap: 0.8rem;
            }}
        }}
    </style>
    """,
    unsafe_allow_html=True
)

# =========================================================
# HEADER
# =========================================================
st.markdown(
    """
    <div class="topbar">
        <div class="brand-wrap">
            <div class="brand-icon">🎬</div>
            <div>
                <div class="brand-title">Movie Spoiler Detector</div>
                <div class="brand-sub">Cinematic spoiler screening with explainable highlights</div>
            </div>
        </div>
        <div class="top-pill">ML + Explainability</div>
    </div>
    """,
    unsafe_allow_html=True
)

# =========================================================
# OPTIONAL DEBUG PANEL
# =========================================================
if SHOW_BG_DEBUG_IN_APP:
    st.markdown(
        f"""
        <div class="bg-debug">
            <strong>Background debug</strong><br>
            Raw path: {bg_debug['raw_path']}<br>
            Absolute path: {bg_debug['absolute_path']}<br>
            Exists: {bg_debug['exists']}<br>
            Is file: {bg_debug['is_file']}<br>
            Suffix: {bg_debug['suffix']}<br>
            Status: {bg_debug['status']}<br>
            Error: {bg_debug['error'] if bg_debug['error'] else 'None'}
        </div>
        """,
        unsafe_allow_html=True
    )

# =========================================================
# HERO SECTION
# =========================================================
current_quote = QUOTES[st.session_state["quote_index"]]

st.markdown('<div class="hero-wrap">', unsafe_allow_html=True)
st.markdown(
    f"""
    <div class="hero-panel">
        <div class="hero-quote-wrap">
            <div class="hero-quote-mark">“</div>
            <div class="hero-quote">{current_quote}</div>
            <div class="hero-quote-author">Spoiler-aware review screening</div>
        </div>
    """,
    unsafe_allow_html=True
)

user_input = st.text_area(
    "Paste review text",
    key="review_input",
    height=240,
    placeholder="Paste a movie review here..."
)

col_btn1, col_btn2 = st.columns([4, 1.3])

with col_btn1:
    analyze = st.button("Analyze Review", use_container_width=True, type="primary")

with col_btn2:
    clear = st.button("Clear", use_container_width=True)

if clear:
    st.session_state["review_input"] = ""
    st.session_state["last_result"] = None
    st.rerun()

st.markdown("</div>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# PREDICTION
# =========================================================
if analyze:
    with st.spinner("Analyzing review..."):
        result = predict_review(user_input, model_dir="models")
        st.session_state["last_result"] = result

result = st.session_state["last_result"]

# =========================================================
# RESULT UI
# =========================================================
if result:
    if not result.get("success", False):
        st.error(result.get("error", "Something went wrong during prediction."))
    else:
        prediction = result["predicted_label"]
        confidence = result["confidence"]
        spoiler_prob = result["spoiler_probability"]
        risk_level = result["risk_level"]
        message = result["message"]

        theme = get_result_theme(prediction, risk_level)
        explanation_text = build_explanation(result)

        st.markdown(
            f"""
            <div class="result-banner" style="background: {theme['banner_bg']};">
                <div class="result-label">Prediction</div>
                <div class="result-headline">{theme['headline']}</div>
                <div class="result-subtext">{message}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Confidence", f"{confidence * 100:.2f}%")
        with c2:
            metric_card("Spoiler Probability", f"{spoiler_prob * 100:.2f}%")
        with c3:
            metric_card("Risk Level", risk_level)

        st.markdown('<div class="spacer-md"></div>', unsafe_allow_html=True)

        left, right = st.columns([2.2, 1])

        with left:
            st.markdown('<div class="section-title">Highlighted Review</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="highlight-box">{result["highlighted_review_html"]}</div>',
                unsafe_allow_html=True
            )
            st.markdown(
                '<div class="note-footer">Highlights show the terms that contributed most to the prediction.</div>',
                unsafe_allow_html=True
            )

        with right:
            st.markdown('<div class="section-title">Top Indicators</div>', unsafe_allow_html=True)

            top_terms = result.get("top_spoiler_terms", [])
            if top_terms:
                chip_html = ""
                for item in top_terms[:8]:
                    chip_html += f'<div class="term-chip">{item["term"]}</div>'
                st.markdown(f'<div class="glass-card">{chip_html}</div>', unsafe_allow_html=True)
            else:
                st.markdown(
                    """
                    <div class="glass-card">
                        <div class="muted-note">No strong spoiler-driving indicators were found for this review.</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown('<div class="spacer-sm"></div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Why it was flagged</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="glass-card">
                    <div class="side-note">{explanation_text}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

else:
    st.markdown(
        """
        <div class="glass-card empty-state">
            <div class="empty-title">Paste a movie review to analyze spoiler risk</div>
            <div class="empty-sub">
                The model will estimate spoiler probability and highlight the words or phrases
                that contributed most to its decision.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )