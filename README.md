# ForgeAI — Autonomous AI Agent Factory

ForgeAI transforms a natural-language project brief and a collection of source documents into a configurable, grounded, tested and self-optimizing question-answering agent.

Instead of manually designing prompts, retrieval pipelines and evaluation datasets for every use case, ForgeAI automates the agent development lifecycle.

## Key Features

- **Intelligent Intake:** Extracts structured requirements and generates up to five clarifying questions.
- **Groundability Guard:** Identifies requirements that cannot be supported by the supplied documents.
- **Automatic Agent Generation:** Generates system prompts, retrieval configurations, tool selections and structured output contracts.
- **Hybrid RAG:** Combines TF-IDF and semantic embeddings using weighted Reciprocal Rank Fusion.
- **Automated Evaluation Generation:** Generates at least 20 document-derived evaluation cases on successful builds.
- **Semantic Evaluation Validation:** Checks question categories, evidence, expected facts and refusal expectations.
- **Dual-Judge Evaluation:** Evaluates correctness and groundedness using two judgments with reversed evidence ordering.
- **Failure Fingerprinting:** Identifies recurring failure patterns and recommends targeted improvements.
- **Self-Optimization:** Performs up to three optimization iterations with automatic rollback when performance decreases.
- **Contradiction Detection:** Identifies potential numerical inconsistencies across source documents.
- **Checkpoint Recovery:** Preserves accepted evaluation cases and completed test results during interrupted runs.
- **Interactive Dashboard:** Provides agent configuration, evaluation analytics, optimization history and an agent playground.
- **Holdout Evaluation:** Supports separate regression datasets for additional performance assessment.

## System Architecture

```text
Project Brief + Source Documents
              |
              v
     Document Processing
              |
              v
     Requirements Intake
              |
              v
     Groundability Guard
              |
              v
       Agent Generator
              |
              v
    Evaluation Generation
              |
              v
     Semantic Validation
              |
              v
      Baseline Evaluation
              |
              v
    Failure Fingerprinting
              |
              v
    Targeted Optimization
              |
              v
     Evaluation + Rollback
              |
              v
 Final Agent + Quality Report
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| LLM integration | OpenAI-compatible API |
| LLM providers | Groq / Ollama / compatible providers |
| Semantic embeddings | all-MiniLM-L6-v2 |
| Lexical retrieval | TF-IDF |
| Retrieval fusion | Weighted Reciprocal Rank Fusion |
| Document processing | PyMuPDF, CSV and text processing |
| Dashboard | Streamlit |
| Testing | Pytest |
| Artifact storage | JSON and Markdown |

## Project Structure

```text
ForgeAI/
├── forge.py
├── resume_build.py
├── contradictions.py
├── app.py
├── regression_test.py
├── prepare_holdout.py
├── audit_solar_evals.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── prompts/
├── tests/
├── regression/
├── demo_data/
│   ├── solar/
│   ├── airline/
│   ├── university/
│   ├── commerce/
│   └── SYNTHESIS.md
└── artifacts/
```

## Installation

Python 3.11 or 3.12 is recommended.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### LLM Configuration

ForgeAI supports OpenAI-compatible endpoints that provide JSON object responses.

Configure the following variables in `.env`:

```env
LLM_BASE_URL=<provider-endpoint>
LLM_API_KEY=<your-api-key>
LLM_MODEL=<supported-model>
```

An optional `JUDGE_MODEL` can be configured to use a separate evaluation model on the same endpoint.

For local execution, install Ollama and download a compatible model:

```powershell
ollama pull qwen2.5:7b
```

The embedding model is downloaded automatically during the first retrieval run.

Never commit your actual `.env` file or API credentials.

## Demonstrations

### Demo 1: Solar Energy Advisory Agent

A fictional residential solar energy advisory system covering:

- Solar panel catalogue and pricing
- Installation requirements
- Energy generation estimates
- Electricity savings and payback calculations
- Warranty policies
- Maintenance plans

```powershell
python forge.py build --brief demo_data/solar/brief.txt --docs demo_data/solar/docs --out artifacts/solar
```

### Demo 2: Airline Policy Assistant

A fictional airline customer-support agent covering:

- Baggage allowances and excess charges
- Cancellation and refund policies
- Flight rescheduling
- Check-in requirements
- Fare classes
- Passenger assistance services

```powershell
python forge.py build --brief demo_data/air