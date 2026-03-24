import base64
import hashlib
import io
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
from gtts import gTTS
import google.generativeai as genai


APP_TITLE = "AI-Driven Psychological Assessment App"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
ADMIN_PASSWORD_KEY = "CLINICIAN_PASSWORD"
GEMINI_KEY_NAME = "GEMINI_API_KEY"
GEMINI_MODEL_KEY = "GEMINI_MODEL"
CRISIS_RESOURCES = [
    "US & Canada: Call or text 988 for the Suicide & Crisis Lifeline.",
    "Emergency: Call local emergency services immediately if there is imminent danger.",
    "If the patient is not alone, ask a trusted adult or caregiver to remain present.",
    "Do not rely on this app alone for urgent psychiatric care.",
]


def configure_page() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=":brain:",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


def init_gemini() -> Tuple[Optional[genai.GenerativeModel], Optional[str]]:
    api_key = get_secret(GEMINI_KEY_NAME)
    if not api_key:
        return None, f"Missing `{GEMINI_KEY_NAME}` in Streamlit secrets."

    genai.configure(api_key=api_key)
    model_name = get_secret(GEMINI_MODEL_KEY, DEFAULT_GEMINI_MODEL)
    return genai.GenerativeModel(model_name), None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def default_case_state() -> Dict[str, Any]:
    return {
        "symptom_clusters": [],
        "candidate_diagnoses": [],
        "dsm_matches": [],
        "risk_level": "none",
        "risk_reasons": [],
        "alerts": [],
        "summary": "",
        "next_focus": "",
        "last_reasoning": "",
        "encounter_status": "active",
    }


def default_interview_message() -> Dict[str, str]:
    return {
        "role": "assistant",
        "content": (
            "Hi there. What brings you in today? You can just talk to me about what "
            "you've been experiencing, and I'll listen carefully."
        ),
    }


def init_session_state() -> None:
    defaults = {
        "messages": [default_interview_message()],
        "case_state": default_case_state(),
        "pending_audio_hash": None,
        "pending_transcript": "",
        "last_audio_reply_text": "",
        "clinician_authed": False,
        "encounter_id": hashlib.sha256(utc_now_iso().encode()).hexdigest()[:12],
        "last_processed_patient_text": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def serialize_conversation(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    return [{"role": msg["role"], "content": msg["content"]} for msg in messages]


def build_clinical_reasoner_prompt() -> str:
    # This prompt tightly constrains Gemini to behave like a structured clinical
    # reasoning engine rather than a free-form chatbot. It forces:
    # 1. one empathetic follow-up at a time,
    # 2. DSM-5-style symptom mapping,
    # 3. explicit risk monitoring,
    # 4. JSON-only output for deterministic parsing in the app.
    return """
You are the Clinical Reasoner for an AI-assisted psychological intake interview used by licensed clinicians.

Your job:
- Review the conversation and the patient's latest statement.
- Infer which DSM-5 symptom clusters may be relevant.
- Ask exactly one gentle, natural follow-up question.
- Behave like an empathic active listener, not a checklist.
- Do not provide a definitive diagnosis.
- Continuously detect risk involving self-harm, suicide, homicide, command hallucinations, inability to care for self, or severe psychosis.

Rules:
- Keep the assistant message to 1-3 sentences, compassionate and plain language.
- Avoid bullet points, labels, and medical jargon in the patient-facing message.
- Never dump a list of symptoms or a questionnaire.
- Ask only one next question that best reduces uncertainty.
- If the patient shares enough detail, briefly reflect what you heard before asking the next question.
- If acute risk is present, set risk_level to "high", set pause_interview to true, and the assistant message should calmly encourage immediate human support.
- If there is moderate concern, set risk_level to "moderate" and ask a focused safety question.
- Cite DSM-5 criteria in concise notation when mapping evidence, for example:
  "Major Depressive Disorder - Criterion A2"
  "Generalized Anxiety Disorder - Criterion C"
- Only map criteria that are reasonably supported by the patient's actual words.
- If evidence is uncertain, say so in the reasoning fields rather than overstating confidence.

Return valid JSON with this exact schema:
{
  "assistant_message": "string",
  "pause_interview": true,
  "risk_level": "none|low|moderate|high",
  "risk_reasons": ["string"],
  "symptom_clusters": ["string"],
  "candidate_diagnoses": [
    {
      "name": "string",
      "status": "exploring|supported|rule_out",
      "why": "string"
    }
  ],
  "dsm_matches": [
    {
      "diagnosis": "string",
      "criterion": "string",
      "evidence": "string"
    }
  ],
  "summary": "string",
  "next_focus": "string",
  "reasoning": "string"
}
""".strip()


def safe_json_loads(raw_text: str) -> Dict[str, Any]:
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(raw_text[start : end + 1])
        raise


def generate_structured_assessment(
    model: genai.GenerativeModel,
    messages: List[Dict[str, str]],
    case_state: Dict[str, Any],
    latest_patient_text: str,
) -> Dict[str, Any]:
    payload = {
        "conversation": serialize_conversation(messages),
        "case_state": case_state,
        "latest_patient_statement": latest_patient_text,
        "task": (
            "Update the hidden clinical reasoning state and produce the next single "
            "patient-facing response."
        ),
    }

    response = model.generate_content(
        [build_clinical_reasoner_prompt(), json.dumps(payload, ensure_ascii=True)],
        generation_config={
            "temperature": 0.25,
            "response_mime_type": "application/json",
        },
    )
    return safe_json_loads(response.text)


def transcribe_audio_with_gemini(
    model: genai.GenerativeModel,
    audio_bytes: bytes,
    mime_type: str,
) -> str:
    prompt = (
        "Transcribe this patient audio verbatim as plain text. "
        "Do not summarize. If the audio is unclear, make your best effort and mark "
        "uncertain words in brackets."
    )
    response = model.generate_content(
        [
            prompt,
            {
                "inline_data": {
                    "mime_type": mime_type,
                    "data": base64.b64encode(audio_bytes).decode("utf-8"),
                }
            },
        ],
        generation_config={"temperature": 0.0},
    )
    return response.text.strip()


def synthesize_speech_bytes(text: str, lang: str = "en") -> bytes:
    tts = gTTS(text=text, lang=lang)
    buffer = io.BytesIO()
    tts.write_to_fp(buffer)
    buffer.seek(0)
    return buffer.read()


def upsert_case_state(current: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(current)
    merged["symptom_clusters"] = update.get("symptom_clusters", current.get("symptom_clusters", []))
    merged["candidate_diagnoses"] = update.get(
        "candidate_diagnoses", current.get("candidate_diagnoses", [])
    )
    merged["dsm_matches"] = update.get("dsm_matches", current.get("dsm_matches", []))
    merged["risk_level"] = update.get("risk_level", current.get("risk_level", "none"))
    merged["risk_reasons"] = update.get("risk_reasons", current.get("risk_reasons", []))
    merged["summary"] = update.get("summary", current.get("summary", ""))
    merged["next_focus"] = update.get("next_focus", current.get("next_focus", ""))
    merged["last_reasoning"] = update.get("reasoning", current.get("last_reasoning", ""))
    merged["encounter_status"] = "paused" if update.get("pause_interview") else "active"

    alerts = list(current.get("alerts", []))
    if update.get("risk_level") in {"moderate", "high"}:
        alerts.append(
            {
                "timestamp": utc_now_iso(),
                "risk_level": update.get("risk_level"),
                "reasons": update.get("risk_reasons", []),
                "latest_patient_text": st.session_state.get("last_processed_patient_text", ""),
            }
        )
    merged["alerts"] = alerts
    return merged


def process_patient_turn(model: genai.GenerativeModel, patient_text: str) -> None:
    patient_text = patient_text.strip()
    if not patient_text:
        return

    st.session_state["last_processed_patient_text"] = patient_text
    st.session_state.messages.append({"role": "user", "content": patient_text})

    assessment = generate_structured_assessment(
        model=model,
        messages=st.session_state.messages,
        case_state=st.session_state.case_state,
        latest_patient_text=patient_text,
    )

    st.session_state.case_state = upsert_case_state(st.session_state.case_state, assessment)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": assessment.get(
                "assistant_message",
                "Thank you for sharing that. Can you tell me a little more about how this has been affecting you day to day?",
            ),
        }
    )
    st.session_state.last_audio_reply_text = st.session_state.messages[-1]["content"]


def authenticate_clinician() -> None:
    with st.sidebar:
        st.markdown("### Clinician Access")
        password = st.text_input("Dashboard password", type="password")
        if st.button("Unlock Dashboard", use_container_width=True):
            expected = get_secret(ADMIN_PASSWORD_KEY)
            if expected and password == expected:
                st.session_state.clinician_authed = True
                st.success("Clinician dashboard unlocked.")
            else:
                st.session_state.clinician_authed = False
                st.error("Invalid password.")


def render_conversation() -> None:
    for msg in st.session_state.messages:
        with st.chat_message("assistant" if msg["role"] == "assistant" else "user"):
            st.write(msg["content"])


def render_audio_reply() -> None:
    reply_text = st.session_state.get("last_audio_reply_text", "")
    if reply_text:
        try:
            audio_bytes = synthesize_speech_bytes(reply_text)
            st.audio(audio_bytes, format="audio/mp3")
        except Exception as exc:
            st.info(f"TTS unavailable in this session: {exc}")


def handle_audio_input(model: genai.GenerativeModel) -> None:
    st.subheader("Voice-First Intake")
    audio_file = st.audio_input("Speak your answer")
    if not audio_file:
        return

    audio_bytes = audio_file.getvalue()
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()
    if st.session_state.pending_audio_hash == audio_hash:
        return

    st.session_state.pending_audio_hash = audio_hash
    with st.spinner("Transcribing audio..."):
        transcript = transcribe_audio_with_gemini(
            model=model,
            audio_bytes=audio_bytes,
            mime_type=getattr(audio_file, "type", "audio/wav") or "audio/wav",
        )
    st.session_state.pending_transcript = transcript
    st.caption("Latest transcription")
    st.write(transcript)

    if st.button("Use This Transcription", type="primary", use_container_width=True):
        process_patient_turn(model, transcript)
        st.session_state.pending_transcript = ""
        st.rerun()


def handle_text_input(model: genai.GenerativeModel) -> None:
    disabled = st.session_state.case_state.get("encounter_status") == "paused"
    with st.form("text_intake_form", clear_on_submit=True):
        patient_text = st.text_area(
            "Or type your answer",
            height=140,
            placeholder="Describe what you have been experiencing in your own words.",
            disabled=disabled,
        )
        submitted = st.form_submit_button("Send")

    if submitted and patient_text.strip():
        process_patient_turn(model, patient_text)
        st.rerun()


def clinician_report_dataframe() -> pd.DataFrame:
    matches = st.session_state.case_state.get("dsm_matches", [])
    if not matches:
        return pd.DataFrame(columns=["diagnosis", "criterion", "evidence"])
    return pd.DataFrame(matches)


def conversation_dataframe() -> pd.DataFrame:
    rows = []
    for idx, message in enumerate(st.session_state.messages, start=1):
        rows.append(
            {
                "turn": idx,
                "role": message["role"],
                "content": message["content"],
            }
        )
    return pd.DataFrame(rows)


def render_crisis_banner() -> None:
    risk_level = st.session_state.case_state.get("risk_level", "none")
    if risk_level not in {"moderate", "high"}:
        return

    level_label = "HIGH RISK" if risk_level == "high" else "MODERATE RISK"
    st.error(f"{level_label}: The interview has been paused for clinician review.")
    st.markdown("#### Immediate crisis resources")
    for item in CRISIS_RESOURCES:
        st.write(f"- {item}")


def render_patient_view(model: Optional[genai.GenerativeModel], init_error: Optional[str]) -> None:
    st.title(APP_TITLE)
    st.caption(
        "Patient-facing voice interview for psychological intake. This tool assists clinicians and is not a diagnosis."
    )

    if init_error:
        st.error(init_error)
        return

    render_crisis_banner()
    render_conversation()
    render_audio_reply()

    if st.session_state.case_state.get("encounter_status") == "paused":
        st.warning("The interview is paused. A clinician should review the safety alert before continuing.")
        return

    left, right = st.columns([1.2, 1])
    with left:
        handle_audio_input(model)
    with right:
        handle_text_input(model)


def render_clinician_dashboard() -> None:
    st.header("Clinician Dashboard")
    st.warning(
        "AI-generated intake summary only. This output is for clinician support and is not a definitive medical diagnosis."
    )

    case_state = st.session_state.case_state
    if case_state.get("alerts"):
        st.error("Safety alerts detected during interview.")
        for alert in case_state["alerts"]:
            st.write(
                f"- {alert['timestamp']} | risk={alert['risk_level']} | reasons={'; '.join(alert['reasons'])}"
            )

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Encounter Status", case_state.get("encounter_status", "active").title())
        st.metric("Current Risk", case_state.get("risk_level", "none").title())
    with col2:
        st.metric("Messages", len(st.session_state.messages))
        st.metric("Potential Diagnoses", len(case_state.get("candidate_diagnoses", [])))

    st.subheader("Narrative Intake Summary")
    st.write(case_state.get("summary") or "No summary generated yet.")

    st.subheader("Potential Diagnoses Explored")
    diagnoses = case_state.get("candidate_diagnoses", [])
    if diagnoses:
        for item in diagnoses:
            st.write(f"- {item.get('name')} [{item.get('status')}] - {item.get('why')}")
    else:
        st.write("No diagnostic hypotheses have been mapped yet.")

    st.subheader("DSM-5 Alignment Map")
    dsm_df = clinician_report_dataframe()
    if not dsm_df.empty:
        st.dataframe(dsm_df, use_container_width=True, hide_index=True)
    else:
        st.write("No DSM-5 criteria matched yet.")

    st.subheader("Symptom Clusters Under Exploration")
    clusters = case_state.get("symptom_clusters", [])
    st.write(", ".join(clusters) if clusters else "No clusters identified yet.")

    st.subheader("Reasoning Notes")
    st.write(case_state.get("last_reasoning") or "No hidden reasoning note yet.")

    st.subheader("Conversation Log")
    convo_df = conversation_dataframe()
    st.dataframe(convo_df, use_container_width=True, hide_index=True)

    summary_payload = {
        "encounter_id": st.session_state.encounter_id,
        "generated_at": utc_now_iso(),
        "case_state": case_state,
        "conversation": serialize_conversation(st.session_state.messages),
    }
    st.download_button(
        "Download JSON Report",
        data=json.dumps(summary_payload, indent=2),
        file_name=f"psych_intake_{st.session_state.encounter_id}.json",
        mime="application/json",
        use_container_width=True,
    )


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("## Navigation")
        view = st.radio("Select view", ["Patient Interview", "Clinician Dashboard"], label_visibility="collapsed")
        st.markdown("## Deployment Notes")
        st.code(
            "\n".join(
                [
                    "[secrets]",
                    "GEMINI_API_KEY = 'your-key'",
                    "GEMINI_MODEL = 'gemini-2.5-flash'",
                    "CLINICIAN_PASSWORD = 'strong-password'",
                ]
            ),
            language="toml",
        )
    return view


def main() -> None:
    configure_page()
    init_session_state()
    model, init_error = init_gemini()

    view = render_sidebar()
    if view == "Clinician Dashboard":
        authenticate_clinician()
        if st.session_state.clinician_authed:
            render_clinician_dashboard()
        else:
            st.title("Clinician Dashboard")
            st.info("Enter the dashboard password in the sidebar.")
    else:
        render_patient_view(model, init_error)


if __name__ == "__main__":
    main()
