import io
import json
import os

import streamlit as st
from PIL import Image

from asev_memory import add_condition, add_medical_data, load_conditions
from lab_feedback_memory import add_lab_feedback, list_lab_feedback, predict_from_lab_feedback
from lab_report_analysis import LAB_REFERENCE_RANGES, analyze_lab_report
from lab_report_parser import get_ocr_backend_status, missing_parameters, parse_uploaded_report
from medical_db import get_medical_info
from medical_recognition import (
    get_image_memory_overview,
    predict_condition_details,
    teach_condition_images,
)
from medical_report import generate_medical_report
from utils import is_blank
from symptom_disease_model import model_available
from voice_symptom_analysis import add_symptom_feedback, analyze_voice_symptoms, list_symptom_feedback, transcribe_audio

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

st.set_page_config(page_title="ASEv Multimodal Medical AI", page_icon=":stethoscope:", layout="wide")

st.markdown(
    """
        <style>
    :root {
        --bg: #0b1220;
        --bg-2: #111a2d;
        --card: #141f36;
        --ink: #e7eefc;
        --sub: #a9b8d3;
        --line: #2a3958;
        --accent: #22d3ee;
        --accent-2: #3b82f6;
        --warn: #fbbf24;
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(180deg, var(--bg), var(--bg-2));
        color: var(--ink);
    }

    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background: #0f172a; border-right: 1px solid var(--line); }

    h1, h2, h3, h4, h5, h6,
    p, span, label, li,
    [data-testid="stMarkdownContainer"],
    [data-testid="stCaptionContainer"] {
        color: var(--ink) !important;
    }

    .hero {
        border: 1px solid var(--line);
        border-radius: 18px;
        background: linear-gradient(145deg, #131d31, #0f1728);
        padding: 1rem 1.2rem;
        box-shadow: 0 16px 32px rgba(0, 0, 0, 0.35);
    }

    .chip {
        display: inline-block;
        margin-right: 0.35rem;
        margin-top: 0.25rem;
        background: rgba(34, 211, 238, 0.12);
        color: #7ee8ff;
        border: 1px solid rgba(34, 211, 238, 0.35);
        border-radius: 999px;
        padding: 0.22rem 0.6rem;
        font-size: 0.78rem;
        font-weight: 600;
    }

    .card {
        border: 1px solid var(--line);
        border-radius: 16px;
        background: var(--card);
        padding: 0.9rem;
    }

    .warn {
        border-left: 4px solid #f59e0b;
        background: rgba(245, 158, 11, 0.14);
        color: #ffd78a;
        border-radius: 8px;
        padding: 0.65rem 0.8rem;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #0f1a2e !important;
        border: 2px dashed #3b82f6 !important;
    }

    [data-testid="stFileUploaderDropzone"] * {
        color: #dbeafe !important;
    }

    [data-testid="stNumberInput"] label p,
    [data-testid="stTextInput"] label p,
    [data-testid="stTextArea"] label p,
    [data-testid="stSelectbox"] label p,
    [data-testid="stFileUploader"] label p,
    [data-testid="stRadio"] label p {
        color: #dbeafe !important;
        font-weight: 600;
    }

    [data-baseweb="input"],
    [data-baseweb="textarea"] {
        background: #0f1b31 !important;
        border: 1px solid #30476f !important;
        border-radius: 10px !important;
    }

    [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea {
        color: #eaf2ff !important;
        background: #0f1b31 !important;
    }

    [data-baseweb="input"] button {
        color: #dbeafe !important;
        background: #1f2b46 !important;
    }

    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button,
    [data-testid="stFormSubmitButton"] button {
        background: #2563eb !important;
        color: #f8fbff !important;
        border: 1px solid #2563eb !important;
    }

    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] * {
        color: #dbeafe !important;
        background-color: transparent !important;
    }

    [data-testid="stJson"] * {
        color: #dbeafe !important;
    }

    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    [data-testid="stAlert"] * {
        color: #eaf2ff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LAB_FIELDS = list(LAB_REFERENCE_RANGES.keys())

LAB_DEFAULTS = {
    field: (
        float(rule["min"])
        if float(rule["min"]) == float(rule["max"])
        else round((float(rule["min"]) + float(rule["max"])) / 2.0, 4)
    )
    for field, rule in LAB_REFERENCE_RANGES.items()
}

for field, default in LAB_DEFAULTS.items():
    key = f"lab_{field}"
    if key not in st.session_state:
        st.session_state[key] = default


def render_learning_form(section_key: str):
    with st.expander("Teach ASEv (feedback learning)"):
        with st.form(f"learning_form_{section_key}"):
            condition_name = st.text_input("Condition Name")
            description = st.text_area("Description", height=90)
            severity = st.selectbox("Severity", ["Low", "Moderate", "High"])
            treatment = st.text_area("Treatment", height=90)
            submit = st.form_submit_button("Save to ASEv Memory", use_container_width=True)

        if submit:
            if any(is_blank(v) for v in [condition_name, description, severity, treatment]):
                st.error("All fields are required.")
            else:
                add_condition(condition_name)
                add_medical_data(condition_name, description, severity, treatment)
                st.success("ASEv memory updated.")


with st.sidebar:
    st.markdown("## Diagnosis Type")
    diagnosis_type = st.radio(
        "Select analysis module",
        [
            "Medical Image Analysis",
            "Blood / Urine Test Analysis",
            "Voice Symptom Analysis",
        ],
    )
    st.markdown("---")
    st.markdown("### System")
    st.caption("Model: CLIP ViT-B/32")
    st.caption("Architecture: ASEv Learning")
    st.caption("For educational use only")

st.markdown(
    """
    <div class="hero">
      <h1 style="margin:0; color:#eaf2ff;">ASEv Multimodal Medical AI Assistant</h1>
      <p style="margin:0.4rem 0 0.35rem 0; color:#b8c7e4;">
        Analyze images, interpret lab reports, and map voice-described symptoms in one adaptive workflow.
      </p>
      <span class="chip">Image Diagnosis</span>
      <span class="chip">Lab Rule Engine</span>
      <span class="chip">Voice Symptom Mapping</span>
      <span class="chip">Continuous ASEv Learning</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

IMAGE_CONFIDENCE_THRESHOLD = 0.65
IMAGE_LEARNED_CONFIDENCE_THRESHOLD = 0.30
IMAGE_PROTOTYPE_SCORE_THRESHOLD = 0.80

if diagnosis_type == "Medical Image Analysis":
    st.subheader("Module 1: Medical Image Diagnosis")
    st.caption(
        f"Final diagnosis is shown only when confidence is >= {IMAGE_CONFIDENCE_THRESHOLD:.2f}. "
        "Low-confidence outputs are treated as unknown and sent to ASEV feedback."
    )

    uploaded_file = st.file_uploader(
        "Upload MRI / X-ray image",
        type=["png", "jpg", "jpeg", "bmp", "tiff"],
    )

    if uploaded_file:
        image_bytes = uploaded_file.getvalue()
        image_sig = f"{uploaded_file.name}:{len(image_bytes)}"

        if st.session_state.get("m1_image_sig") != image_sig:
            st.session_state["m1_image_sig"] = image_sig
            st.session_state["m1_prediction"] = None

        image = Image.open(io.BytesIO(image_bytes))

        left, right = st.columns([1.05, 1.3], gap="large")

        with left:
            st.image(image, use_container_width=True)
            st.markdown(
                "<div class='warn'>AI output must be validated by a licensed physician.</div>",
                unsafe_allow_html=True,
            )

        with right:
            if st.button("Run Image Diagnosis", type="primary", use_container_width=True):
                with st.spinner("Analyzing image..."):
                    try:
                        prediction = predict_condition_details(image_bytes, top_k=3)
                        st.session_state["m1_prediction"] = prediction
                    except Exception as exc:
                        st.error(f"Analysis failed: {exc}")
                        st.stop()

            prediction = st.session_state.get("m1_prediction")
            if prediction:
                condition = prediction["condition"]
                confidence = float(prediction["confidence"])
                top = (prediction.get("top_matches") or [{}])[0]
                candidate = str(top.get("condition", condition or "Unknown")).strip().lower()
                prototype_score = float(top.get("prototype_score", 0.0))
                learned_image_conditions = {
                    str(row.get("condition", "")).strip().lower()
                    for row in get_image_memory_overview()
                    if str(row.get("condition", "")).strip()
                }
                is_learned_candidate = candidate in learned_image_conditions
                adaptive_threshold = (
                    IMAGE_LEARNED_CONFIDENCE_THRESHOLD if is_learned_candidate else IMAGE_CONFIDENCE_THRESHOLD
                )
                confident = (
                    not prediction.get("unaware")
                    and condition != "Unknown Condition"
                    and (
                        confidence >= adaptive_threshold
                        or prediction.get("source") == "prototype_override"
                        or (is_learned_candidate and prototype_score >= IMAGE_PROTOTYPE_SCORE_THRESHOLD)
                    )
                )

                st.markdown("### Prediction")
                st.progress(min(max(confidence, 0.0), 1.0))
                st.metric("Model Confidence", f"{confidence:.2f}")

                if confident:
                    st.write(f"Condition: **{condition}**")
                    info = get_medical_info(condition)
                    if info:
                        st.info(f"Treatment: {info.get('treatment', 'N/A')}")
                    if is_learned_candidate and adaptive_threshold < IMAGE_CONFIDENCE_THRESHOLD:
                        st.caption(
                            f"ASEV learned-class adaptive threshold applied: {adaptive_threshold:.2f}"
                        )
                else:
                    candidate_score = float(top.get("score", 0.0))
                    st.warning(
                        "Model confidence is below threshold. "
                        f"Top candidate '{top.get('condition', 'Unknown')}' ({candidate_score:.2f}) is not shown as final diagnosis."
                    )

        st.markdown("### ASEV Feedback (Image)")
        st.caption("If prediction is low-confidence or wrong, save the correct condition here.")
        with st.form("m1_feedback_form"):
            true_condition = st.text_input("Correct Condition Name")
            treatment = st.text_area("Treatment (optional)", height=90)
            extra_images = st.file_uploader(
                "Additional labeled images (optional)",
                type=["png", "jpg", "jpeg", "bmp", "tiff"],
                accept_multiple_files=True,
                key="m1_extra_images",
            )
            submit_feedback = st.form_submit_button("Update ASEV Knowledge", use_container_width=True)

        if submit_feedback:
            if is_blank(true_condition):
                st.error("Correct condition name is required.")
            else:
                try:
                    payload = [image_bytes]
                    if extra_images:
                        payload.extend([f.getvalue() for f in extra_images])

                    train_result = teach_condition_images(true_condition, payload)
                    add_condition(true_condition)

                    if (treatment or "").strip():
                        add_medical_data(
                            true_condition,
                            description=f"ASEV image feedback for {true_condition}",
                            severity="Moderate",
                            treatment=treatment,
                        )

                    st.success(
                        f"ASEV updated: {train_result['condition']} (+{train_result['samples_added']} images)."
                    )
                    st.session_state["m1_prediction"] = predict_condition_details(image_bytes, top_k=3)
                except Exception as exc:
                    st.error(f"Feedback update failed: {exc}")

elif diagnosis_type == "Blood / Urine Test Analysis":
    st.subheader("Module 2: Blood & Urine Test Analysis")
    ocr_status = get_ocr_backend_status()
    st.caption(
        f"OCR runtime status -> pytesseract: {ocr_status['pytesseract']}, easyocr: {ocr_status['easyocr']}"
    )
    st.caption("Upload a report (TXT/CSV/PDF/Image) and click extract to auto-fill values.")

    if "lab_parse_result" not in st.session_state:
        st.session_state["lab_parse_result"] = None
    if "lab_report_sig" not in st.session_state:
        st.session_state["lab_report_sig"] = ""

    report_file = st.file_uploader(
        "Upload blood/urine report",
        type=["txt", "csv", "pdf", "png", "jpg", "jpeg", "bmp", "tiff"],
        key="lab_report_upload",
    )

    if report_file:
        report_bytes = report_file.getvalue()
        report_sig = f"{report_file.name}:{len(report_bytes)}"
        if st.session_state["lab_report_sig"] != report_sig:
            st.session_state["lab_report_sig"] = report_sig
            st.session_state["lab_parse_result"] = None

        if st.button("Extract Values from Report", type="primary", use_container_width=True):
            with st.spinner("Extracting values from report..."):
                report_text, extracted_values, parse_error = parse_uploaded_report(
                    report_file.name,
                    report_bytes,
                )

            st.session_state["lab_parse_result"] = {
                "text": report_text,
                "values": extracted_values,
                "error": parse_error,
            }

            if extracted_values:
                for field, value in extracted_values.items():
                    st.session_state[f"lab_{field}"] = value

        parse_result = st.session_state.get("lab_parse_result")
        if parse_result is None:
            st.info("Click 'Extract Values from Report' after upload.")
        else:
            parse_error = parse_result["error"]
            extracted_values = parse_result["values"]
            report_text = parse_result["text"]

            if parse_error:
                st.warning(parse_error)

            if extracted_values:
                st.success(f"Extracted {len(extracted_values)} parameters from uploaded report.")
                missing = missing_parameters(extracted_values, LAB_FIELDS)
                if missing:
                    st.info(f"Fill remaining fields manually: {', '.join(missing)}")

                with st.expander("Extracted values", expanded=True):
                    st.json(extracted_values)

            if report_text:
                with st.expander("Report text preview"):
                    st.text(report_text[:3000])

    if "lab_last_analysis" not in st.session_state:
        st.session_state["lab_last_analysis"] = None

    with st.form("lab_form"):
        st.markdown("#### Optional Patient Context")
        meta_col1, meta_col2 = st.columns(2)
        with meta_col1:
            lab_age = st.number_input("Age (years)", min_value=0.0, step=1.0, value=30.0)
        with meta_col2:
            lab_sex = st.selectbox("Sex", ["Unknown", "Female", "Male", "Other"])

        st.markdown("#### Lab Parameters")
        col1, col2 = st.columns(2)
        values: dict[str, float] = {}
        for idx, field in enumerate(LAB_FIELDS):
            rule = LAB_REFERENCE_RANGES[field]
            label = f"{rule.get('label', field.replace('_', ' ').title())} ({rule['unit']})"
            span = float(rule["max"]) - float(rule["min"])
            if span >= 1000:
                step = 100.0
            elif span >= 100:
                step = 10.0
            elif span >= 10:
                step = 1.0
            else:
                step = 0.1

            target_col = col1 if idx % 2 == 0 else col2
            with target_col:
                values[field] = st.number_input(
                    label,
                    min_value=0.0,
                    step=step,
                    key=f"lab_{field}",
                )

        analyze = st.form_submit_button("Analyze Lab Report", type="primary", use_container_width=True)

    if analyze:
        result = analyze_lab_report(values)
        result["meta"] = {"age": float(lab_age), "sex": lab_sex}
        st.session_state["lab_last_analysis"] = result

    lab_result = st.session_state.get("lab_last_analysis")
    if lab_result:
        st.markdown("### Parameter Findings")
        for row in lab_result["findings"]:
            label = row.get("label") or row["parameter"].replace("_", " ").title()
            if row["status"] == "Normal":
                st.success(f"{label}: {row['status']} ({row['value']} {row.get('unit','')})")
            elif row["status"] in {"High", "Low"}:
                st.warning(f"{label}: {row['status']} -> {row['warning']}")
            else:
                st.info(f"{label}: {row['warning']}")

        learned_predictions = predict_from_lab_feedback(lab_result["findings"], top_k=3)

        st.markdown("### Possible Conditions (Rule-Based)")
        for cond in lab_result["possible_conditions"]:
            st.write(f"- {cond}")

        st.markdown("### ASEV Learned Lab Conditions (Separate Memory)")
        if learned_predictions:
            for row in learned_predictions:
                st.write(
                    f"- {row['disease']} (score: {row['match_score']:.2f}) | treatment: {row['treatment']}"
                )
                if row.get("matched_signature"):
                    st.caption(f"Matched pattern: {', '.join(row['matched_signature'])}")
        else:
            st.caption("No learned lab pattern match yet.")

        st.markdown("### Recommendations")
        for rec in lab_result["recommendations"]:
            st.write(f"- {rec}")

        with st.expander("Teach ASEV Lab Pattern (separate from Image/Voice)", expanded=False):
            with st.form("lab_feedback_form"):
                disease_name = st.text_input("Disease/Condition Name")
                treatment = st.text_area("Treatment", height=90)
                note = st.text_area("Clinical Notes (optional)", height=70)
                save_lab_feedback = st.form_submit_button("Save Lab Pattern", use_container_width=True)

            if save_lab_feedback:
                if is_blank(disease_name):
                    st.error("Disease/Condition name is required.")
                else:
                    save_result = add_lab_feedback(
                        lab_result["findings"],
                        disease=disease_name,
                        treatment=treatment,
                        note=note,
                    )
                    if save_result.get("saved"):
                        st.success("Lab ASEV memory updated.")
                        st.json(save_result)
                    else:
                        st.error(save_result.get("error", "Could not save lab memory."))

        with st.expander("Reference Ranges"):
            for name, rule in LAB_REFERENCE_RANGES.items():
                st.write(
                    f"- {rule.get('label', name)} [{name}]: {rule['min']} to {rule['max']} ({rule['unit']})"
                )

    with st.expander("ASEV Lab Memory", expanded=False):
        lab_memory_rows = list_lab_feedback()
        if lab_memory_rows:
            st.caption(f"Stored lab patterns: {len(lab_memory_rows)}")
            st.dataframe(lab_memory_rows, use_container_width=True)
        else:
            st.caption("No lab patterns learned yet.")
elif diagnosis_type == "Voice Symptom Analysis":
    st.subheader("Module 3: Voice-Based Symptom Detection")
    st.caption("Symptom NLP model: " + ("trained" if model_available() else "not trained"))

    mode = st.radio(
        "Input mode",
        ["Record in App", "Upload Audio", "Type Symptoms"],
        horizontal=True,
    )

    if "voice_last_transcript" not in st.session_state:
        st.session_state["voice_last_transcript"] = ""

    transcript = st.session_state.pop("voice_autorun_transcript", "")
    if not transcript:
        transcript = st.session_state.get("voice_last_transcript", "")

    if mode == "Record in App":
        st.caption("Record symptom voice directly in browser, then click analyze.")
        if hasattr(st, "audio_input"):
            recorded_audio = st.audio_input("Record symptom voice")
            if recorded_audio:
                audio_mime = getattr(recorded_audio, "type", "audio/wav") or "audio/wav"
                st.audio(recorded_audio, format=audio_mime)

                if st.button("Transcribe Recorded Audio", type="primary", use_container_width=True):
                    recorded_suffix = ".wav"
                    if hasattr(recorded_audio, "name") and "." in recorded_audio.name:
                        recorded_suffix = "." + recorded_audio.name.split(".")[-1].lower()

                    text, error = transcribe_audio(recorded_audio.getvalue(), suffix=recorded_suffix)
                    if error:
                        st.error(error)
                        fallback_text = st.text_area(
                            "Type transcript manually",
                            key="voice_fallback_manual_recorded",
                        )
                        if st.button("Use Typed Transcript", use_container_width=True):
                            transcript = fallback_text
                            st.session_state["voice_last_transcript"] = fallback_text
                    else:
                        transcript = text
                        st.session_state["voice_last_transcript"] = text
        else:
            st.warning("Your Streamlit version does not support in-app recording. Use Upload Audio mode.")

    elif mode == "Upload Audio":
        audio_file = st.file_uploader(
            "Upload symptom audio (.wav, .aiff, .flac)",
            type=["wav", "aiff", "flac"],
        )
        if audio_file:
            uploaded_mime = getattr(audio_file, "type", "audio/wav") or "audio/wav"
            st.audio(audio_file, format=uploaded_mime)

        if audio_file and st.button("Transcribe Uploaded Audio", type="primary", use_container_width=True):
            text, error = transcribe_audio(
                audio_file.getvalue(),
                suffix=f".{audio_file.name.split('.')[-1].lower()}",
            )
            if error:
                st.error(error)
                st.info("You can switch to 'Type Symptoms' if speech transcription is unavailable.")
                fallback_text = st.text_area(
                    "Type transcript manually",
                    key="voice_fallback_manual_upload",
                )
                if st.button("Use Typed Transcript (Upload)", use_container_width=True):
                    transcript = fallback_text
                    st.session_state["voice_last_transcript"] = fallback_text
            else:
                transcript = text
                st.session_state["voice_last_transcript"] = text

    else:
        manual_text = st.text_area(
            "Describe symptoms",
            value="I have fever, headache and body pain",
            height=120,
        )

        if st.button("Analyze Typed Symptoms", type="primary", use_container_width=True):
            transcript = manual_text
            st.session_state["voice_last_transcript"] = manual_text

    if transcript:
        st.session_state["voice_last_transcript"] = transcript
        result = analyze_voice_symptoms(transcript)
        st.caption(f"Prediction confidence: {result.get('prediction_confidence', 'unknown')}")

        st.markdown("### Likely Diseases & Treatment")
        likely_diseases = result.get("likely_diseases", [])

        if likely_diseases:
            for idx, item in enumerate(likely_diseases, start=1):
                st.markdown(f"**{idx}. {item['condition']}**")
                st.write(f"Treatment: {item.get('treatment', 'Consult a physician for treatment guidance.')}")
                matched_terms = item.get("matched_terms", [])
                if matched_terms:
                    st.caption(f"Matched symptom terms: {', '.join(matched_terms)}")
                st.caption(f"Match score: {item.get('match_score', 0.0):.2f} | source: {item.get('source', 'unknown')}")
                st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)
        else:
            st.warning("No likely disease found from current symptom text.")

        if result.get("needs_feedback"):
            st.warning(result.get("feedback_prompt", "Unknown symptom detected. Please provide feedback."))
            st.caption("Required: fill both `Symptom to save` and `Disease name`, then click `Save Symptom Feedback`.")
            with st.form("voice_new_symptom_feedback"):
                fb_symptom = st.text_input("Symptom to save", value=transcript)
                fb_disease = st.text_input("Disease name")
                fb_treatment = st.text_area("Treatment", height=90)
                save_feedback = st.form_submit_button("Save Symptom Feedback", use_container_width=True)

            if save_feedback:
                if any(is_blank(v) for v in [fb_symptom, fb_disease]):
                    st.error("Symptom and disease are required.")
                else:
                    save_res = add_symptom_feedback(fb_symptom, fb_disease, fb_treatment)
                    if save_res.get("saved"):
                        add_condition(fb_disease)
                        if (fb_treatment or "").strip():
                            add_medical_data(
                                fb_disease,
                                description=f"User-provided mapping for symptom: {fb_symptom}",
                                severity="Moderate",
                                treatment=fb_treatment,
                            )
                        verify_result = analyze_voice_symptoms(fb_symptom)
                        st.success("Feedback saved and verified.")
                        st.write(f"Verified top disease: {verify_result.get('likely_diseases', [{}])[0].get('condition', 'none')}")
                        st.session_state["voice_autorun_transcript"] = fb_symptom
                        st.rerun()
                    else:
                        st.error(save_res.get("error", "Unable to save symptom feedback."))

    with st.expander("Add Symptom Mapping (Manual)", expanded=False):
        st.caption("Use this to directly teach ASEV symptom -> disease -> treatment.")
        with st.form("voice_manual_symptom_form"):
            manual_symptom = st.text_input("Symptom", value=st.session_state.get("voice_last_transcript", ""))
            manual_disease = st.text_input("Disease")
            manual_treatment = st.text_area("Treatment", height=90)
            manual_save = st.form_submit_button("Save Mapping", use_container_width=True)

        if manual_save:
            if any(is_blank(v) for v in [manual_symptom, manual_disease]):
                st.error("Symptom and disease are required.")
            else:
                save_res = add_symptom_feedback(manual_symptom, manual_disease, manual_treatment)
                if save_res.get("saved"):
                    add_condition(manual_disease)
                    if (manual_treatment or "").strip():
                        add_medical_data(
                            manual_disease,
                            description=f"User-provided mapping for symptom: {manual_symptom}",
                            severity="Moderate",
                            treatment=manual_treatment,
                        )
                    st.success("Mapping saved. Re-analyzing now.")
                    st.session_state["voice_autorun_transcript"] = manual_symptom
                    st.rerun()
                else:
                    st.error(save_res.get("error", "Unable to save symptom mapping."))

    with st.expander("ASEV Symptom Memory", expanded=False):
        memory_rows = list_symptom_feedback()
        if memory_rows:
            st.caption(f"Stored mappings: {len(memory_rows)}")
            st.dataframe(memory_rows, use_container_width=True)
        else:
            st.caption("No symptom feedback saved yet.")

st.markdown("---")
st.markdown("### ASEv Learned Conditions")
conditions = load_conditions()
if conditions:
    st.write(", ".join(conditions))
else:
    st.caption("No learned conditions yet.")


















