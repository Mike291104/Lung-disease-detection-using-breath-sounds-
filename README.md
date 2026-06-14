# Explainable RAG-Augmented Lung Disease Diagnosis

This project wraps the existing Bi-LSTM attention lung-sound classifier in a Streamlit app with local medical evidence retrieval and an optional OpenAI-generated decision-support report.

The system is for education and research demos only. It is not a medical device and must not be used as a replacement for a licensed clinician.

## What It Does

- Upload or record a respiratory sound.
- Preprocess audio into 5-second, 1000 Hz MFCC segments.
- Run the `best_model_fold_6.pth` Bi-LSTM attention checkpoint.
- Return disease prediction, confidence, segment predictions, audio features, and attention summary.
- Retrieve curated evidence for Asthma, Bronchiectasis, Bronchiolitis, COPD, Healthy, LRTI, Pneumonia, and URTI.
- Generate a decision-support report with symptoms to check, evidence, next clinical step, and disclaimer.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

Optional OpenAI support:

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_MODEL="gpt-5.4-mini"
```

Without `OPENAI_API_KEY`, the app still runs with local lexical retrieval and a deterministic report template.

## Run The App

```bash
streamlit run streamlit_app.py
```

The app uses `best_model_fold_6.pth` by default. If you move the checkpoint, update the sidebar value or pass a custom checkpoint through the CLI.

## CLI

```bash
python -m lung_rag_diagnosis.predict path/to/audio.wav --json
```

Use local-only mode:

```bash
python -m lung_rag_diagnosis.predict path/to/audio.wav --json --no-openai
```

## Project Layout

- `streamlit_app.py` - interactive upload/record UI.
- `lung_rag_diagnosis/audio.py` - audio loading, segmentation, MFCC extraction, feature summaries.
- `lung_rag_diagnosis/model.py` - Bi-LSTM attention architecture and checkpoint validation.
- `lung_rag_diagnosis/predictor.py` - model inference wrapper.
- `lung_rag_diagnosis/rag.py` - curated evidence retrieval with optional OpenAI embeddings.
- `lung_rag_diagnosis/report.py` - OpenAI or local report generation.
- `data/medical_knowledge_base.json` - local curated evidence summaries and source links.
- `tests/` - unit tests for retrieval, reports, imports, and preprocessing.

## Tests

```bash
python3 -m unittest discover -s tests
```

Audio/model tests that require packages such as `numpy`, `librosa`, or `torch` skip cleanly when those dependencies are not installed.

## Model Notes

The default architecture matches `Comp_code.ipynb`:

- `input_size = 75`
- `hidden_size = 128`
- `num_layers = 3`
- bidirectional LSTM
- dropout `0.5`
- attention linear layer over LSTM outputs
- 8 output classes

The loader checks the checkpoint output layer shape before loading. If the checkpoint does not match the expected 8-class architecture, it fails clearly instead of silently using the wrong model.
