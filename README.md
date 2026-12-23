# OVIT College Helpdesk

[![Tests](https://github.com/eswarsamanthula/vidhya-helpdesk/actions/workflows/tests.yml/badge.svg)](https://github.com/eswarsamanthula/vidhya-helpdesk/actions/workflows/tests.yml)
![Python 3.13 and Streamlit 1.68](docs/images/versions.svg)

**[Try the live demo on Streamlit](https://vidhya-ovit.streamlit.app/)** · No sign-in required. Please use fictional examples and avoid personal details.

A student helpdesk built for the VIDHYA internship. Ask a question in everyday English, inspect the handbook entry behind the answer, or turn a student goal into a checklist.

**OVIT is fictional.** All policies and contact details in the dataset are illustrative.

![Light theme with the chat input, suggested questions and six categories](docs/images/home.png)

## Why retrieval?

A student might ask “How much attendance do I need?” without knowing which section of a handbook to open. A keyword search can miss paraphrases, while a confident answer without a source is difficult to check. This app ranks existing questions and returns their stored answers. It can ask for clarification or suggest rephrasing when the evidence is weak.

The [knowledge base](data/knowledge_base.csv) contains 60 entries, ten each for admissions, academics, placements, scholarships, examinations and campus facilities.

## Run locally

Use Git and Python 3.13. From a terminal, run

~~~sh
git clone https://github.com/eswarsamanthula/vidhya-helpdesk.git
cd vidhya-helpdesk
~~~

**Windows** · Run `start.cmd` from Command Prompt, or `.\start.cmd` from PowerShell. On first use it creates a virtual environment and installs the pinned dependencies. For manual setup in PowerShell, use

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\launch_windows.py
~~~

**macOS and Linux** · Use the standard Streamlit entry point. These commands assume Python 3.13 with venv support.

~~~sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
~~~

Open http://localhost:8501 and use Ctrl+C in the terminal to stop the server. No API key, account for the app, or hosted model is required.

## Try a conversation

| Try this | What to inspect |
| --- | --- |
| What is the minimum attendance requirement? | Compare the response with its handbook question and category. |
| What scholarships are available? Then ask “How do I apply?” | See how a short follow-up uses the preceding topic. |
| Library hours and hostel facilities | Inspect the separate results for each request. |
| Is there a swimming pool? | See how the assistant handles a gap in its knowledge. |

Open **Why this answer?** to inspect matching evidence and **Related questions** to explore alternatives. Use **Student checklists** to track steps, **Knowledge base** to search or download entries, and **Evaluation** to review retrieval results. Chat history is session-based. Export a conversation before closing the session if you want to keep it.

![Dark theme showing a library-hours answer, its source, similarity and feedback controls](docs/images/answer.png)

## How answers are selected

~~~mermaid
flowchart TD
    A[Streamlit chat] --> B{Conversation router}
    B -->|Social message| C[Direct response]
    B -->|Unclear context| D[Clarification]
    B -->|One or more questions| E[Normalize each query and repair spelling]
    K[Handbook CSV and aliases] --> F[Word and character TF-IDF]
    E --> F
    F --> G[Rank by weighted cosine similarity]
    G --> H{Score and relevance checks}
    H -->|Pass| I[Stored answer and matching evidence]
    H -->|Fail| J[Fallback and rephrasing guidance]
~~~

The preprocessor tokenizes text, maps synonyms and removes selected stop words. The [selected configuration](reports/selected_config.json) assigns 20% weight to word similarity and 80% to character similarity. A score of 0.30 alone does not guarantee acceptance. The retriever also checks lexical evidence. **Cosine similarity measures text overlap, not the probability of a correct answer.**

## Evaluation and testing

~~~mermaid
flowchart LR
    C[80 calibration queries] --> S[Select retrieval settings]
    S --> R[Evaluate fixed retriever]
    H[85 frozen holdout queries] --> R
    R --> M[Metrics and error cases]
    T[Conversation and UI tests] --> P[Separate pytest checks]
~~~

The local Windows run passed **95 tests**. A separate replay of the frozen holdout reproduced the following results for the retrieval engine. These figures do not measure the full conversation router or checklist experience.

| Measure | Count | Rate |
| --- | ---: | ---: |
| Correct decisions | 82 / 85 | 96.47% |
| Expected answer ranked first | 69 / 70 supported | 98.57% |
| Expected answer in the top three | 70 / 70 supported | 100% |
| Unsupported questions rejected | 13 / 15 unsupported | 86.67% |

[Metrics](reports/metrics.json) · [Per-query results](reports/evaluation_results.csv) · [Three errors](reports/evaluation_errors.csv) · [Frozen dataset checksum](reports/holdout_freeze.json)

Run these commands with the virtual environment active. On Windows you can substitute `.\.venv\Scripts\python.exe` for `python`.

~~~sh
python -m pip check
python scripts/validate_kb.py
python -m pytest -o addopts= -q
~~~

To reproduce the benchmark in a disposable checkout, run `python scripts/evaluate.py` followed by `python scripts/make_plots.py`. These commands rewrite reports and plots. Timings depend on hardware. Running `python scripts/calibrate.py` separately replaces the selected settings, so skip it when replaying the published benchmark.

## Project map

| Location | Responsibility |
| --- | --- |
| [app.py](app.py) and [helpdesk/](helpdesk/) | Streamlit views, conversation routing, preprocessing, retrieval, journeys and local events |
| [data/](data/) | Fictional handbook, calibration set, frozen holdout and legacy test fixture |
| [scripts/](scripts/) | Validation, evaluation, calibration, plotting and Windows launch |
| [tests/](tests/) | Unit tests and Streamlit interaction checks |
| [reports/](reports/) | Selected settings, evaluation records and charts |
| [.streamlit/config.toml](.streamlit/config.toml) | Local server and theme settings |

## Privacy and limitations

- Direct Streamlit launches keep feedback and missing-topic counts in session memory. The Windows launcher uses `.local/assistant.jsonl` for local analytics. Set `OVIT_EVENT_FILE` only for trusted local use. Leave it unset on shared servers.
- Filtering can miss personal details. Avoid entering sensitive data. File logging stores filtered unsupported questions and votes across sessions.
- Retrieval depends on the handbook vocabulary. In the holdout, a CSE admissions paraphrase ranked the wrong entry first, and two unrelated questions passed the relevance checks. Review the source before relying on a result.
- The dataset is small and fictional. The assistant cannot verify a live admission decision or a real college policy.

## Author

[Samanthula Eswar](https://github.com/eswarsamanthula) · VIDHYA Internship, Assignment 1

AI-assisted tools contributed to development, testing and documentation.
