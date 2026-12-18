# 🛡️ HALUGUARD AI — Intelligent Hallucination Detection & Mitigation System

B.Tech CSE minor project accompanying the survey **“Hallucination Mitigation in Large Language Models and RAG
Systems: A State-of-the-Art Survey.”**

HaluGuard AI is a retrieval-augmented question-answering system over your own PDFs that **checks its own answers**.
Every draft answer is broken into atomic claims, each claim is verified against the retrieved evidence with a
natural-language-inference (NLI) model, and a confidence gate decides whether to **answer, retrieve again, or abstain**.
The app runs an ordinary RAG pipeline beside this one and **measures the difference on manually labelled data**.

* Runs entirely on a **MacBook Air M3 with 8 GB RAM**, CPU only (peak memory ≈ 1 GB, no GPU, no Docker).
* Works **fully offline** with no API key. A cloud LLM (Claude or any OpenAI-compatible API) is optional.
* Streamlit UI with 8 pages, unit tests, a reproducible evaluation, and documentation for the project report.

---

## 1. Installation (macOS, zsh)

Requires Python 3.11 or newer (tested on **Python 3.14.7**, Homebrew) and about 2.5 GB of free disk space
(1.7 GB for the virtual environment, 0.4 GB for the models).

```bash
cd haluguard-ai
```

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
python scripts/make_sample_pdfs.py
```

The first run downloads three small models from Hugging Face (about 400 MB in total) and caches them in
`~/.cache/huggingface`. Later runs start in a few seconds and need no internet in offline mode.

## 2. Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501, go to **Document Management**, and click **Load the 4 sample PDFs** (or upload your own).
Then try the **RAG Chatbot**.

In VS Code, open the `haluguard-ai` folder, choose `.venv` as the interpreter (Cmd+Shift+P → *Python: Select
Interpreter*), and run the same command in the integrated terminal.

## 3. Optional: enable a cloud LLM

```bash
cp .env.example .env
```

Edit `.env` and set `LLM_PROVIDER=anthropic` or `LLM_PROVIDER=openai`.

* **Claude:** sign in once with Anthropic's CLI (`ant auth login`, a Claude Console account, no key to copy) or
  put an `ANTHROPIC_API_KEY` in `.env`. The default model is `claude-opus-5-5`; you can switch to
  `claude-sonnet-5-5` or `claude-haiku-5-5` in `.env`. Refusal fallback is enabled server-side.
* **OpenAI-compatible:** set `OPENAI_API_KEY`, `OPENAI_MODEL` and, for Groq, OpenRouter or local Ollama,
  `OPENAI_BASE_URL`.

**Privacy:** when a provider is enabled, the question and the *retrieved passages* (short excerpts, never whole
PDFs) are sent to it. The sidebar shows this notice and has a toggle to switch back to offline answers. Keys are
read only from `.env`, which `.gitignore` excludes. If the API fails, the app falls back to offline extractive
answers and says so.

## 4. Tests and evaluation

```bash
python -m pytest -q
```

```bash
python scripts/run_evaluation.py
```

```bash
python scripts/make_results_report.py
```

* `pytest` runs 32 tests: 21 module tests plus 11 headless UI tests.
* `run_evaluation.py` indexes the sample PDFs into a *temporary* store and evaluates:
  * the verifier on **65 labelled claims**;
  * both pipelines on **37 labelled questions**.

  It writes `results/*.json` and `results/*.csv` and takes about 2–3 minutes. Add `--llm` to also evaluate with
  your configured LLM.
* `make_results_report.py` regenerates [docs/TESTING_RESULTS.md](docs/TESTING_RESULTS.md) from those results.

## 5. Project structure

```
haluguard-ai/
├── app.py                      Streamlit entry point (st.navigation, 8 pages)
├── requirements.txt · .env.example · .streamlit/config.toml (light + dark theme)
├── src/                        backend, no UI code
│   ├── __init__.py             imports torch before faiss (fixes macOS OpenMP segfault)
│   ├── config.py               all thresholds and paths (Settings dataclass)
│   ├── text_utils.py           sentence splitter, numbers, negation (no NLTK/spaCy)
│   ├── document_processor.py   Module 1: PyMuPDF → sentence-aware chunks + page metadata, SHA-256 dedup
│   ├── embedding_engine.py     all-MiniLM-L6-v2 embeddings (CPU)
│   ├── vector_store.py         FAISS IndexFlatIP + JSON metadata, persisted
│   ├── cross_encoders.py       re-ranker (answerability) + NLI model
│   ├── retrieval_engine.py     Module 2: FAISS + BM25 candidates → cross-encoder re-rank
│   ├── llm_provider.py         optional Anthropic / OpenAI-compatible, fail-soft
│   ├── answer_generator.py     grounded prompt, citation sanitising, extractive fallback
│   ├── claim_extractor.py      Module 3: atomic claim decomposition
│   ├── evidence_verifier.py    Module 3: Stage 1 relevance → Stage 2 NLI + guards → verdict
│   ├── hallucination_detector.py  Module 3: answer-level report
│   ├── confidence_engine.py    Module 4: signals + ANSWER / RETRIEVE_AGAIN / ABSTAIN
│   ├── pipelines.py            Module 5: Baseline RAG vs. Mitigated RAG
│   ├── evaluation_engine.py    Module 6: metrics against labelled data
│   └── system.py               wires everything together
├── ui/common.py · ui/views/    8 Streamlit pages
├── data/sample_pdfs/           4 generated sample PDFs (3 fictional by design)
├── data/test_dataset/          questions.json (37) · claims_test.json (65) · claims_dev.json (20)
├── data/documents/ · data/vector_store/   your uploads and index (created at runtime)
├── scripts/                    make_sample_pdfs · run_evaluation · make_results_report
├── tests/                      pytest suite
├── results/                    evaluation outputs (JSON + CSV)
└── docs/                       report material, diagrams, viva Q&A, future work
```

## 6. Documentation

| Document | Contents |
|---|---|
| [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) | Report material: abstract, introduction, literature mapping, methodology, results, conclusion |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Architecture and workflow diagrams (Mermaid), data flow, design decisions |
| [docs/MODULES.md](docs/MODULES.md) | Explanation of every major module |
| [docs/TESTING_RESULTS.md](docs/TESTING_RESULTS.md) | All measured results (generated from `results/`) |
| [docs/VIVA_QA.md](docs/VIVA_QA.md) | Viva questions and answers |
| [docs/FUTURE_WORK.md](docs/FUTURE_WORK.md) | Limitations and future enhancements |

## 7. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| "Python quit unexpectedly" / exit code 139 | faiss imported before torch (both bundle OpenMP). Always import the `src` package first; `app.py`, the tests and the scripts already do. |
| `Warning: unauthenticated requests to the HF Hub` | Harmless. Models download anonymously once and are then cached. |
| First start is slow | One-time model download (~400 MB). |
| PDF rejected: "No extractable text" | Scanned PDF without a text layer. OCR is not supported. |
| Port 8501 in use | `streamlit run app.py --server.port 8502` |
