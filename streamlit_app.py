from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import streamlit as st

from lung_rag_diagnosis.config import AppConfig, ModelConfig, RAGConfig
from lung_rag_diagnosis.predictor import LungSoundPredictor
from lung_rag_diagnosis.rag import EvidenceRetriever, build_retrieval_query
from lung_rag_diagnosis.report import generate_report


st.set_page_config(
    page_title="Explainable Lung Sound Diagnosis",
    layout="wide",
)


st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; max-width: 1220px;}
    .metric-row {display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.75rem;}
    .status-pill {
        display: inline-flex; align-items: center; gap: .4rem;
        border: 1px solid #d9e2e7; border-radius: 999px; padding: .2rem .65rem;
        color: #24343d; background: #f8fafb; font-size: .82rem;
    }
    .evidence-card {
        border: 1px solid #dde5e9; border-radius: 8px; padding: .8rem .9rem;
        margin-bottom: .7rem; background: #fbfcfd;
    }
    .evidence-card small {color: #53616a;}
    .probability-label {font-size: .88rem; color: #293942; margin-bottom: .18rem;}
    .section-note {color: #53616a; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_predictor(checkpoint_path: str):
    return LungSoundPredictor(model_config=ModelConfig(checkpoint_path=Path(checkpoint_path)))


@st.cache_resource
def get_retriever(kb_path: str, use_openai_embeddings: bool):
    return EvidenceRetriever(
        config=RAGConfig(
            knowledge_base_path=Path(kb_path),
            use_openai_embeddings=use_openai_embeddings,
        )
    )


def write_probability_bars(probabilities: dict[str, float]) -> None:
    for label, value in sorted(probabilities.items(), key=lambda item: item[1], reverse=True):
        st.markdown(f"<div class='probability-label'>{label}: {value:.1%}</div>", unsafe_allow_html=True)
        st.progress(min(max(float(value), 0.0), 1.0))


def write_mfcc_heatmap(mfcc_preview: list[list[float]]) -> None:
    if not mfcc_preview:
        st.info("MFCC preview unavailable.")
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        st.info("Install matplotlib to render the MFCC heatmap.")
        return

    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.imshow(mfcc_preview, aspect="auto", origin="lower", cmap="magma")
    ax.set_xlabel("Frame")
    ax.set_ylabel("MFCC")
    ax.tick_params(labelsize=8)
    st.pyplot(fig, clear_figure=True)


def uploaded_audio_bytes():
    upload_tab, record_tab = st.tabs(["Upload", "Record"])
    with upload_tab:
        uploaded = st.file_uploader(
            "Respiratory sound file",
            type=["wav", "mp3", "flac", "ogg", "m4a"],
            label_visibility="visible",
        )
        if uploaded is not None:
            return uploaded.getvalue(), Path(uploaded.name).suffix or ".wav"

    with record_tab:
        if hasattr(st, "audio_input"):
            recording = st.audio_input("Record respiratory sound")
            if recording is not None:
                return recording.getvalue(), ".wav"
        else:
            st.caption("Recording requires a newer Streamlit version.")
    return None, None


def main() -> None:
    config = AppConfig()
    st.title("Explainable RAG-Augmented Lung Disease Diagnosis")
    st.markdown(
        "<span class='status-pill'>Bi-LSTM attention</span> "
        "<span class='status-pill'>MFCC</span> "
        "<span class='status-pill'>Curated RAG evidence</span>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Runtime")
        checkpoint_path = st.text_input("Checkpoint", str(config.model.checkpoint_path))
        kb_path = st.text_input("Knowledge base", str(config.rag.knowledge_base_path))
        use_openai_embeddings = st.toggle("OpenAI embeddings", value=True)
        use_openai_generation = st.toggle("OpenAI report", value=True)
        generation_model = st.text_input("Generation model", config.rag.generation_model)

    left, right = st.columns([0.42, 0.58], gap="large")
    with left:
        st.subheader("Audio")
        audio_bytes, suffix = uploaded_audio_bytes()
        if audio_bytes:
            st.audio(audio_bytes)
        run = st.button("Analyze", type="primary", use_container_width=True, disabled=not audio_bytes)

    with right:
        st.subheader("Result")
        result_container = st.container()

    if not run or not audio_bytes:
        with result_container:
            st.info("Upload or record an audio sample to run the model.")
        return

    with tempfile.NamedTemporaryFile(suffix=suffix or ".wav", delete=True) as tmp:
        tmp.write(audio_bytes)
        tmp.flush()

        try:
            predictor = get_predictor(checkpoint_path)
            prediction = predictor.predict_file(tmp.name)
            rag_config = RAGConfig(
                knowledge_base_path=Path(kb_path),
                generation_model=generation_model,
                use_openai_embeddings=use_openai_embeddings,
                use_openai_generation=use_openai_generation,
            )
            retriever = get_retriever(kb_path, use_openai_embeddings)
            query = build_retrieval_query(prediction)
            evidence = retriever.search(query, predicted_disease=prediction.predicted_disease)
            report = generate_report(prediction, evidence, rag_config)
        except Exception as exc:
            st.error(str(exc))
            return

    with result_container:
        metric_cols = st.columns(3)
        metric_cols[0].metric("Predicted disease", prediction.predicted_disease)
        metric_cols[1].metric("Confidence", f"{prediction.confidence:.1%}")
        metric_cols[2].metric("Segments", prediction.audio_features.get("segment_count", 0))

        st.divider()
        st.subheader("Class Probabilities")
        write_probability_bars(prediction.class_probabilities)

    viz_left, viz_right = st.columns(2, gap="large")
    with viz_left:
        st.subheader("Waveform")
        if prediction.waveform_preview:
            st.line_chart(prediction.waveform_preview, height=220)
        else:
            st.info("Waveform preview unavailable.")
    with viz_right:
        st.subheader("MFCC Preview")
        write_mfcc_heatmap(prediction.mfcc_preview)

    report_col, evidence_col = st.columns([0.52, 0.48], gap="large")
    with report_col:
        st.subheader("Decision-Support Report")
        st.write(report.narrative)
        st.markdown("**Important audio features**")
        for item in report.important_audio_features:
            st.write(f"- {item}")
        st.markdown("**Possible symptoms to check clinically**")
        for item in report.possible_symptoms:
            st.write(f"- {item}")
        st.markdown("**Recommended next clinical step**")
        st.write(report.recommended_next_step)
        st.warning(report.disclaimer)

    with evidence_col:
        st.subheader("Retrieved Evidence")
        st.caption(f"Retrieval mode: {retriever.last_mode}. Report: {report.generated_by}.")
        for item in evidence:
            st.markdown(
                f"""
                <div class="evidence-card">
                    <strong>{item.source_title}</strong><br/>
                    <small>{item.disease} | score {item.similarity_score:.3f}</small>
                    <p>{item.text}</p>
                    <a href="{item.source_url}" target="_blank">Source</a>
                </div>
                """,
                unsafe_allow_html=True,
            )

    payload = {
        "prediction": asdict(prediction),
        "evidence": [asdict(item) for item in evidence],
        "report": asdict(report),
        "retrieval_mode": retriever.last_mode,
    }
    st.download_button(
        "Download JSON",
        data=json.dumps(payload, indent=2),
        file_name="lung_sound_diagnosis_report.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
