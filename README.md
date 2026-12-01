# Bluesky Sentiment Analysis

A Python-based natural language processing (NLP) project that classifies Spanish-language comments collected from Bluesky conversations related to artificial intelligence as positive, negative or neutral.

## Overview

The project implements a complete pipeline, from social media data extraction through preprocessing, sentiment inference and quantitative evaluation. It uses the official Bluesky API, spaCy and the pretrained RoBERTuito sentiment classification model.

## Project structure

```text
bluesky-sentiment-analysis/
├── scripts/
│   ├── 01_extraccion.py
│   ├── 02_eda.py
│   ├── 03_preprocesamiento.py
│   ├── 04_clasificacion.py
│   └── 05_evaluacion.py
├── resultados/
│   ├── extraccion_stats_20261201_192637.json
│   ├── eda_estadisticas.json
│   ├── preprocesamiento_stats.json
│   ├── clasificacion_stats.json
│   ├── evaluacion_metricas.json
│   └── matriz_confusion.csv
├── test.py
├── requirements.txt
├── .gitignore
└── README.md
```

The `datos/` directory is created locally during extraction. Raw comments, processed datasets and credentials are excluded from version control.

## Technologies

| Technology | Purpose |
|---|---|
| Python 3.13 | Pipeline implementation |
| AT Protocol / atproto | Bluesky API access |
| pandas | Data processing and exploratory analysis |
| spaCy | Spanish tokenization and lemmatization |
| PyTorch and Transformers | Model inference |
| RoBERTuito | Pretrained sentiment classification |
| scikit-learn | Evaluation metrics and stratified sampling |
| python-dotenv | Credential configuration |

## Installation

Clone the repository and install its dependencies:

```bash
git clone https://github.com/rodlarca/bluesky-sentiment-analysis.git
cd bluesky-sentiment-analysis
python -m pip install -r requirements.txt
python -m spacy download es_core_news_sm
```

The original experiment used spaCy 3.8.14 and `es_core_news_sm` 3.8.0.

Create a `.env` file in the project root:

```dotenv
BLUESKY_USERNAME=your-handle.bsky.social
BLUESKY_APP_PASSWORD=your-app-password
```

Generate an application password in [Bluesky settings](https://bsky.app/settings/app-passwords). Direct-message permissions are not required. Never commit real credentials.

## Execution

Run the scripts from the project root:

```bash
python scripts/01_extraccion.py
```

The extraction script creates a timestamped JSONL file in `datos/`. Update `INPUT_FILE` in `scripts/02_eda.py` and `scripts/03_preprocesamiento.py` to point to the newly generated file before continuing.

```bash
python scripts/02_eda.py
python scripts/03_preprocesamiento.py
python scripts/04_clasificacion.py
```

For evaluation, download `ia_tweets.csv` from the [IA Tweets Analysis Dataset (Spanish)](https://zenodo.org/records/10821485) and save it inside `datos/`.

```bash
python scripts/05_evaluacion.py
```

The first classification run downloads the pretrained model from Hugging Face. Inference supports CPU and CUDA-enabled GPU execution.

## Methodology

1. **Extraction:** search Spanish-language posts using the query `inteligencia artificial`, retrieve direct and nested replies, and deduplicate records by URI.
2. **Exploratory analysis:** inspect missing values, duplicates, declared languages, text length and conversation depth.
3. **Preprocessing:** remove empty records, filter by declared Spanish language, clean links and mentions, remove duplicate texts, tokenize and lemmatize using spaCy. Preserve original text and sentiment-bearing features such as negations.
4. **Classification:** use minimally cleaned text as input to [RoBERTuito](https://huggingface.co/pysentimiento/robertuito-sentiment-analysis), preserving context rather than feeding lemmatized text into the Transformer.
5. **Evaluation:** compare predictions against existing reference labels in an external Spanish-language Twitter dataset, using a stratified sample of 500 records and random seed 42. No additional model training is performed.

## Results

The original extraction was conducted on December 1, 2026.

| Data collection metric | Result |
|---|---:|
| Unique posts retrieved | 989 |
| Conversations processed | 199 |
| Failed conversations | 0 |
| Unique comments collected | 689 |
| Direct replies | 460 |
| Nested replies | 229 |
| Comments retained after preprocessing | 627 |
| Retention rate | 91.00% |

### Sentiment distribution on Bluesky

| Sentiment | Comments | Percentage |
|---|---:|---:|
| Positive | 64 | 10.21% |
| Negative | 310 | 49.44% |
| Neutral | 253 | 40.35% |
| **Total** | **627** | **100.00%** |

Mean model confidence: **73.65%**. Confidence is not a measure of classification accuracy.

### External model evaluation

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Positive | 0.5492 | 0.7444 | 0.6321 | 90 |
| Negative | 0.4422 | 0.8667 | 0.5856 | 75 |
| Neutral | 0.8658 | 0.5970 | 0.7067 | 335 |
| **Macro average** | **0.6191** | **0.7360** | **0.6415** | **500** |
| Weighted average | 0.7453 | 0.6640 | 0.6751 | 500 |

**Accuracy: 66.40% (332/500 correct predictions).**

### Confusion matrix

Rows represent reference labels; columns represent predicted labels.

| Actual / Predicted | Positive | Negative | Neutral |
|---|---:|---:|---:|
| Positive | 67 | 2 | 21 |
| Negative | 0 | 65 | 10 |
| Neutral | 55 | 80 | 200 |

The model achieves high recall for negative sentiment but frequently assigns positive or negative labels to neutral reference examples. A majority-class baseline achieves 67% accuracy but only approximately 0.2675 macro F1, compared with 0.6415 for RoBERTuito.

Aggregate results are available in [`resultados/`](resultados/).

## Limitations

- External evaluation metrics measure agreement with the Twitter dataset's reference labels, not accuracy on Bluesky comments. The annotation procedure and independence from model training data have not been fully verified.
- The model identifies general sentiment, not necessarily a user's stance toward artificial intelligence.
- API search ranking, conversation selection and declared language filtering may introduce sampling bias. The results are not representative of all Bluesky users.
- New API extractions may return different comments. Exact reproduction of the original Bluesky results requires the original local dataset, which is not published in this repository.

## References and resources

- [Bluesky API documentation](https://docs.bsky.app/)
- [RoBERTuito sentiment analysis model](https://huggingface.co/pysentimiento/robertuito-sentiment-analysis)
- [spaCy Spanish models](https://spacy.io/models/es)
- [IA Tweets Analysis Dataset (Spanish), Zenodo](https://zenodo.org/records/10821485)
- [scikit-learn classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)

## Academic context

Developed as part of an Artificial Intelligence diploma program to demonstrate practical NLP techniques using real-world social media data.
