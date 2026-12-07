"""TobGrade AI: real tobacco leaf image predictions with a trained MobileNetV2."""
from __future__ import annotations

import csv
import io
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st

from tobgrade_core import (
    GRADE_INFO, CLASS_NAMES, fingerprint, open_leaf_photo,
    parse_predictions, read_classes, read_gate_settings, gate_decision,
)

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "models" / "best_model.keras"
CLASSES_FILE = ROOT / "models" / "classes.json"
GATE_FILE = ROOT / "models" / "tobacco_gate.keras"
GATE_SETTINGS_FILE = ROOT / "models" / "gate_config.json"
REFERENCE_DATASET = "https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/TTPLFT"

st.set_page_config(
    page_title="TobGrade AI | Tobacco Leaf Quality",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { max-width: 1120px; padding-top: 1.6rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { background: #F1F5F0; border-right: 1px solid #DFE7DA; }
    [data-testid="stSidebar"] * { color: #263D31; }
    .tg-hero {
        border-radius: 20px; padding: 2.4rem 2.6rem; margin-bottom: 1.3rem;
        background: linear-gradient(120deg, #143B2C 5%, #245C42 67%, #417C59 100%);
        box-shadow: 0 12px 30px rgba(16, 52, 34, 0.12);
    }
    .tg-kicker { color: #CFDFAD; font-weight: 700; font-size: .8rem; letter-spacing: .13em; text-transform: uppercase; }
    .tg-hero h1 { color: #FFFFFF; margin: .7rem 0 .8rem; font-size: clamp(1.8rem, 4vw, 3.1rem); line-height: 1.14; }
    .tg-hero p { color: #E1EFE5; font-size: 1.07rem; max-width: 720px; margin-bottom: 0; }
    .tg-card { background: #FFFFFF; border: 1px solid #DDE8DD; border-radius: 16px; padding: 1.25rem; min-height: 156px; margin: .25rem 0 1rem; }
    .tg-card-label { color: #5D876B; font-size: .77rem; font-weight: 800; letter-spacing: .1em; text-transform: uppercase; }
    .tg-card-title { color: #1E4732; font-size: 1.17rem; font-weight: 750; margin: .45rem 0; }
    .tg-card-description { color: #596B60; line-height: 1.45; font-size: .94rem; }
    .tg-result { background: #F0F7EF; border: 1px solid #BBD9BE; border-radius: 17px; padding: 1.5rem; margin: .3rem 0 1.2rem; }
    .tg-result .tg-grade { color: #194E32; font-size: 3rem; font-weight: 800; margin: 0; line-height: 1.1; }
    .tg-result .tg-result-name { color: #47634F; font-size: 1.07rem; }
    .tg-eyebrow { color: #467457; font-size: .75rem; text-transform: uppercase; letter-spacing: .13em; font-weight: 800; }
    div.stButton > button[kind="primary"] { background: #246044; border: 1px solid #246044; }
    div.stButton > button[kind="primary"]:hover { background: #1B4935; border-color: #1B4935; }
    @media (max-width: 720px) { .tg-hero { padding: 1.7rem 1.3rem; } .tg-card { min-height: 0; } }
</style>
""", unsafe_allow_html=True)


def files_ready() -> bool:
    return MODEL_FILE.is_file() and CLASSES_FILE.is_file()


def verification_ready() -> bool:
    return GATE_FILE.is_file() and GATE_SETTINGS_FILE.is_file()


@st.cache_resource(show_spinner="Loading tobacco image verifier...")
def load_gate_model(model_path: str, file_modified_ns: int):
    import tensorflow as tf
    return tf.keras.models.load_model(model_path, compile=False)


def verify_tobacco(photo):
    """A separately trained binary detector. NOT the 3-class grade classifier."""
    import tensorflow as tf
    config = read_gate_settings(GATE_SETTINGS_FILE)
    gate = load_gate_model(str(GATE_FILE), GATE_FILE.stat().st_mtime_ns)
    tensor = tf.convert_to_tensor(np.asarray(photo, dtype=np.float32))
    resized = tf.image.resize(tensor, (224, 224), method="bilinear")
    probabilities = gate.predict(tf.expand_dims(resized, axis=0), verbose=0)
    return gate_decision(probabilities, config["threshold"])



@st.cache_resource(show_spinner="Loading your trained MobileNetV2 model...")
def load_saved_model(model_path: str, file_modified_ns: int):
    """Cache exact trained Colab model; mtime invalidates the cache after replacement."""
    import tensorflow as tf
    return tf.keras.models.load_model(model_path, compile=False)


def predict_leaf(photo):
    """Match the exact image pipeline from Colab: RGB, resize to 224, values 0..255.

    The saved Colab model already contains Rescaling(1/127.5, offset=-1),
    so adding /255 preprocessing here would be incorrect.
    """
    import tensorflow as tf

    classes = read_classes(CLASSES_FILE)
    model = load_saved_model(str(MODEL_FILE), MODEL_FILE.stat().st_mtime_ns)
    tensor = tf.convert_to_tensor(np.asarray(photo, dtype=np.float32))
    resized = tf.image.resize(tensor, (224, 224), method="bilinear")
    batch = tf.expand_dims(resized, axis=0)
    raw = model.predict(batch, verbose=0)
    return parse_predictions(raw, classes)


def hero(tag: str, title: str, description: str):
    st.markdown(
        f'<div class="tg-hero"><div class="tg-kicker">{tag}</div>'
        f'<h1>{title}</h1><p>{description}</p></div>',
        unsafe_allow_html=True,
    )


def tile(label: str, title: str, description: str):
    st.markdown(
        f'<div class="tg-card"><div class="tg-card-label">{label}</div>'
        f'<div class="tg-card-title">{title}</div>'
        f'<div class="tg-card-description">{description}</div></div>',
        unsafe_allow_html=True,
    )


def go_to(page: str):
    # Streamlit executes on_click callbacks before rendering widgets on rerun.
    # This avoids changing the navigation radio widget's state after creation.
    st.session_state["navigation"] = page


def sidebar() -> str:
    with st.sidebar:
        st.markdown("## 🌿 TobGrade AI")
        st.caption("Tobacco Leaf Quality Classification")
        st.divider()
        page = st.radio(
            "Go to",
            ["Home", "Classify Leaf", "Prediction History", "Model Dashboard", "About"],
            key="navigation",
        )
        st.divider()
        st.markdown("**Model status**")
        if files_ready():
            st.success("Grading model found")
        else:
            st.warning("Grading model missing")
        if verification_ready():
            st.success("Tobacco-only verification enabled")
        else:
            st.error("Verification not installed: grading locked")
        st.caption("Academic prototype • Tanzanian grading labels")
        return page


def home():
    hero(
        "TOBGRADE · AGRICULTURAL AI",
        "Tobacco leaf grading, supported by machine learning.",
        "Upload a photo of a cured tobacco leaf and receive a grade prediction from your trained MobileNetV2 model.",
    )
    st.subheader("How it works")
    col1, col2, col3 = st.columns(3)
    with col1:
        tile("01 — UPLOAD", "📷 Take a photo", "Select a JPG or PNG photo of a cured tobacco leaf for verification.")
    with col2:
        tile("02 — VERIFY", "🛡️ Check the image", "A separate detector checks if the photo appears to show a tobacco leaf.")
    with col3:
        tile("03 — GRADE", "📊 Classify accepted leaves", "Only images that pass verification can receive L1L, L2L, or L3L.")
    st.button(
        "Start Leaf Classification",
        type="primary",
        on_click=go_to,
        args=("Classify Leaf",),
    )
    st.divider()
    st.subheader("Supported grades")
    cols = st.columns(3)
    for col, grade in zip(cols, CLASS_NAMES):
        with col:
            tile(grade, GRADE_INFO[grade]["name"], GRADE_INFO[grade]["description"])
    st.info("Grades follow the source dataset's grading categories; this prototype does not issue official Philippine tobacco grades or prices.")


def classify():
    hero("TOBACCO-ONLY IMAGE CHECK", "Analyze a tobacco leaf.", "Upload a clear photo. A separate verifier first checks whether it looks like tobacco; only accepted images receive a grade.")
    upload = st.file_uploader("Tobacco leaf image", type=["jpg", "jpeg", "png"], help="Maximum file size: 12 MB. Prefer one cured tobacco leaf in good lighting.")
    if upload is None:
        st.info("Upload a photo above to start. Your original 7,464 training images are NOT needed for regular predictions.")
        if not files_ready():
            st.warning("Add `best_model.keras` and `classes.json` to the `models` folder first.")
        st.session_state.pop("current_upload_hash", None)
        st.session_state.pop("current_result", None)
        return

    data = upload.getvalue()
    photo_hash = fingerprint(data)
    if st.session_state.get("current_upload_hash") != photo_hash:
        st.session_state["current_upload_hash"] = photo_hash
        st.session_state.pop("current_result", None)

    try:
        photo = open_leaf_photo(data)
    except ValueError as exc:
        st.error(str(exc))
        return

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.image(photo, caption="Uploaded image (not yet verified as tobacco)", use_container_width=True)
        st.caption(f"Image size: {photo.width} × {photo.height} pixels")
    with right:
        st.subheader("Classification result")
        if not files_ready() or not verification_ready():
            st.error("Grading is locked until BOTH the grading model and tobacco-only verifier are installed.")
            if not files_ready():
                st.code("models/best_model.keras\nmodels/classes.json", language="text")
            if not verification_ready():
                st.code("models/tobacco_gate.keras\nmodels/gate_config.json", language="text")
                st.info("Train the independent tobacco/not-tobacco gate using the included Google Colab notebook. A confidence threshold on L1L/L2L/L3L alone cannot reliably detect unrelated photos.")
            st.button("Verify and Analyze Leaf", disabled=True, type="primary", use_container_width=True)
            return

        if st.button("Verify and Analyze Leaf", type="primary", use_container_width=True):
            st.session_state.pop("current_result", None)
            try:
                with st.spinner("Checking whether your photo is tobacco..."):
                    verification = verify_tobacco(photo)
                if not verification["accepted"]:
                    st.session_state["current_result"] = {
                        "status": "rejected",
                        "tobacco_score": verification["tobacco_score"],
                    }
                else:
                    with st.spinner("Classifying the verified leaf..."):
                        result = predict_leaf(photo)
                    result["status"] = "accepted"
                    result["tobacco_score"] = verification["tobacco_score"]
                    st.session_state["current_result"] = result
                    st.session_state.setdefault("history", []).append({
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "file": upload.name,
                        "grade": result["grade"],
                        "confidence": result["confidence"],
                        **result["scores"],
                    })
            except Exception as exc:
                st.error("Cannot verify or classify this image. Check the tobacco gate and grading model files.")
                with st.expander("Technical error details"):
                    st.code(str(exc))

        result = st.session_state.get("current_result")
        if result and result.get("status") == "rejected":
            st.error("REJECTED — The system could not verify this as a tobacco leaf. No grade was assigned.")
            st.caption("Tobacco-verification score: {:.1%}. Try a clear photo of one cured tobacco leaf.".format(result["tobacco_score"]))
            st.warning("This is an experimental verifier; false acceptance and false rejection are possible, especially for similar-looking leaves.")
            return
        if result and result.get("status") == "accepted":
            st.success("Tobacco-only verification passed (experimental).")
            st.caption("Verifier tobacco score: {:.1%} — this is not a certainty or a grade accuracy measure.".format(result["tobacco_score"]))
            grade = result["grade"]
            info = GRADE_INFO[grade]
            st.markdown(
                f'<div class="tg-result"><div class="tg-eyebrow">Predicted tobacco grade</div>'
                f'<div class="tg-grade">{grade}</div>'
                f'<div class="tg-result-name">{info["name"]}</div></div>',
                unsafe_allow_html=True,
            )
            st.metric("Model confidence for this prediction", f"{result['confidence']:.1%}")
            st.markdown("**Probabilities for each grade**")
            for name, score in sorted(result["scores"].items(), key=lambda x: x[1], reverse=True):
                st.write(f"**{name}** — {score:.1%}")
                st.progress(min(1.0, max(0.0, score)))
            st.caption(info["description"])
            st.warning(
                "Research prototype only. The original MobileNetV2 achieved 55.29% test accuracy; "
                "the improved version achieved 61.39% validation accuracy (not an independent test result). "
                "Verification and grade confidence are NOT guarantees. Consult a qualified tobacco grader."
            )


def history_page():
    hero("YOUR SESSION", "Prediction history.", "Review classifications made during this browser session. Nothing is automatically stored in a database.")
    rows = st.session_state.get("history", [])
    if not rows:
        st.info("No predictions yet. Use Classify Leaf to analyze your first photo.")
        return
    display_rows = [
        {"Time": x["time"], "File": x["file"], "Predicted grade": x["grade"], "Confidence": f"{x['confidence']:.1%}"}
        for x in rows
    ]
    st.dataframe(display_rows[::-1], use_container_width=True, hide_index=True)
    csv_buffer = io.StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=["time", "file", "grade", "confidence", "L1L", "L2L", "L3L"])
    writer.writeheader()
    writer.writerows(rows)
    col1, col2 = st.columns(2)
    with col1:
        st.download_button("Download History (CSV)", csv_buffer.getvalue().encode("utf-8"), file_name="tobgrade_history.csv", mime="text/csv", use_container_width=True)
    with col2:
        if st.button("Clear Session History", use_container_width=True):
            st.session_state["history"] = []
            st.rerun()
    st.caption("History only persists while this Streamlit session remains active. Images are not saved.")


def dashboard():
    hero("MODEL TRANSPARENCY", "TobGrade model dashboard.", "Actual evaluation results from your Google Colab training and testing outputs.")
    a, b, c = st.columns(3)
    a.metric("Dataset images", "7,464")
    b.metric("Validation images", "746")
    c.metric("Test images", "747")
    st.subheader("Model comparison")
    c1, c2, c3 = st.columns(3)
    c1.metric("CNN validation accuracy", "50.54%")
    c2.metric("MobileNetV2 validation accuracy", "56.03%")
    c3.metric("Original MobileNetV2 test accuracy", "55.29%")
    st.metric("Fine-tuned MobileNetV2 validation accuracy", "61.39%")
    st.caption("The improved model has not been independently evaluated on a fresh test set.")
    st.info("Non-tobacco rejection is provided by an independently trained gate (`tobacco_gate.keras`) and requires its own validation. Results depend on the diversity of non-tobacco training photos.")
    st.caption("Validation results compare models. The 55.29% is a separate held-out test result, not directly the same measurement as validation accuracy.")
    st.subheader("MobileNetV2 final test recall")
    st.write("L1L — 63.5%")
    st.progress(0.635)
    st.write("L2L — 42.5%")
    st.progress(0.425)
    st.write("L3L — 57.9%")
    st.progress(0.579)
    st.caption("Recall: fraction of actual leaves from a class that the model identified correctly.")
    st.warning("The model is an educational proof of concept, not sufficiently accurate for commercial tobacco grading or pricing.")
    st.markdown(f"[View source tobacco leaf dataset]({REFERENCE_DATASET})")


def about():
    hero("ABOUT THE PROJECT", "About TobGrade AI.", "A Computer Engineering machine learning software project for preliminary tobacco leaf grade classification.")
    st.subheader("Project architecture")
    st.markdown(
        "**Model training:** Google Colab → TensorFlow CNN & MobileNetV2 → evaluate → save `.keras` model.\n\n"
        "**Website inference:** VS Code + Streamlit → upload → separate tobacco-vs-not-tobacco verification → if accepted, trained MobileNetV2 grading → probability display."
    )
    st.subheader("Files required for live inference")
    st.code("TobGrade_Website/\n├── app.py\n├── tobgrade_core.py\n├── requirements.txt\n└── models/\n    ├── best_model.keras\n    ├── classes.json\n    ├── tobacco_gate.keras\n    └── gate_config.json", language="text")
    st.info("Copy the grading model, classes.json, and independently trained gate model/config from Google Drive → Final Tob Grade → TobGrade_Deployment into the models folder.")
    st.markdown("**Grading scope:** The classes follow a Tanzanian Virginia flue-cured tobacco leaf dataset. Actual Philippine grading and market price are not determined by this app.")


if "history" not in st.session_state:
    st.session_state["history"] = []

page = sidebar()
if page == "Home":
    home()
elif page == "Classify Leaf":
    classify()
elif page == "Prediction History":
    history_page()
elif page == "Model Dashboard":
    dashboard()
else:
    about()
