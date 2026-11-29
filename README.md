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
python forge.py build --brief demo_data/airline/brief.txt --docs demo_data/airline/docs --out artifacts/airline
```

Both demonstrations use fictional, purpose-built datasets and do not represent actual commercial policies.

Additional university and commerce datasets are included for experimentation.

## Build Your Own Agent

ForgeAI supports unattended execution using a new brief and document directory.

```powershell
python forge.py build --brief path/to/brief.txt --docs path/to/documents --out artifacts/custom
```

Use `--interactive` to answer the intake interview questions manually. By default, ForgeAI uses conservative assumptions and proceeds without user interaction.

Use a fresh output directory for a new dataset or configuration.

## Checkpoint Recovery

Interrupted builds can be resumed without regenerating previously accepted evaluation cases or repeating completed evaluations.

```powershell
python resume_build.py --docs demo_data/airline/docs --out artifacts/airline
```

Checkpoints are saved during evaluation generation and after each completed evaluation case.

Resume using the same source documents and compatible configuration.

## Interactive Dashboard

Launch the Streamlit dashboard:

```powershell
streamlit run app.py
```

The dashboard provides:

- Agent configuration and system prompt inspection
- Groundability and requirements analysis
- Evaluation metrics and category-wise performance
- Individual evaluation results and supporting evidence
- Failure fingerprint analysis
- Optimization history
- Source contradiction reports
- Interactive agent playground
- Downloadable artifact bundles

## Generic Agent Runner

A successfully generated agent can be loaded independently of the build pipeline.

```powershell
python forge.py chat --definition artifacts/solar/agent_definition.json --docs demo_data/solar/docs
```

Type `exit` or `quit` to terminate the session.

## Evaluation Methodology

The current evaluation generator targets 20 validated test cases.

| Category | Target | Purpose |
|---|---:|---|
| Answerable | 10 | Verify factual accuracy and source grounding |
| Out-of-scope | 5 | Verify appropriate refusal behavior |
| Ambiguous | 3 | Verify clarification behavior |
| Cross-document | 2 | Verify reasoning across multiple documents |

Generated evaluation cases undergo structural validation, duplicate detection, exact evidence verification and semantic category validation.

The evaluator checks three dimensions:

- **Correctness:** Whether the response satisfies the expected facts.
- **Groundedness:** Whether factual claims are supported by retrieved evidence.
- **Refusal correctness:** Whether the agent appropriately answers, refuses or requests clarification.

Two model judgments with reversed evidence ordering are used to reduce sensitivity to evidence position. Both judgments must agree positively for correctness and groundedness to pass.

A test passes only when all three evaluation dimensions pass.

## Failure Classification and Self-Optimization

ForgeAI classifies failed evaluations into four categories.

| Failure Type | Optimization Strategy |
|---|---|
| Retrieval miss | Increase retrieval coverage or adjust chunk size |
| Prompt defect | Strengthen task-specific instructions |
| Hallucination | Reinforce evidence-grounding requirements |
| Wrong refusal | Improve refusal and clarification instructions |

Failure fingerprints group recurring failures by failure type and question category.

The optimizer performs up to three iterations. Each candidate is evaluated against the same evaluation dataset. Candidates that reduce the pass rate are rejected through automatic rollback.

## Demonstration Results

| Demonstration | Baseline | Final | Status |
|---|---:|---:|---|
| Solar Energy | 100% | 100% | Completed with human-reviewed evaluation corrections |
| Airline Policy | 20 generated | Pending | Baseline evaluation interrupted by API quota |
| University | 90% | 90% | Historical implementation run |

### Evaluation Transparency

The Solar demonstration initially contained incorrectly categorized evaluation questions. Five cases were corrected through a documented human review before the evaluation was completed.

The resulting evaluation achieved 20/20 passing cases. No optimization iterations were required on the corrected dataset.

The original evaluation dataset and audit records are retained for transparency. This result should not be interpreted as a fully autonomous 100% evaluation-generation success or as proof of generalization.

Semantic validation was subsequently strengthened to reduce similar categorization errors in future unattended builds.

The University results were produced using an earlier implementation and are not directly comparable with the current pipeline.

## Holdout and Regression Testing

Separate, manually authored regression datasets are provided for the Solar and Airline domains.

These cases are intended to assess performance on questions that were not used during optimization.

The regression pipeline checks for question overlap and validates supporting evidence.

```powershell
python regression_test.py --help
```

Holdout evaluation results are not claimed until the corresponding tests have been executed successfully.

## Generated Artifacts

Successful builds produce the following artifacts.

| Artifact | Purpose |
|---|---|
| requirements.json | Structured requirements and groundability analysis |
| source_chunks.json | Processed source evidence |
| contradiction_report.json | Potential source inconsistencies |
| initial_definition.json | Initial agent configuration |
| eval_set.json | Evaluation dataset |
| scorecard_0.json | Baseline evaluation results |
| iteration_logs.json | Optimization decisions and performance changes |
| agent_definition.json | Final selected agent configuration |
| scorecard.json | Final evaluation results |
| quality_report.md | Evaluation summary and remaining limitations |

Additional candidate definitions and scorecards are generated when optimization iterations are performed.

## Free-Tier API Reliability

ForgeAI is designed to work with compatible free-tier LLM endpoints and local models.

Reliability measures include:

- Stage-specific output token limits
- Compact JSON serialization
- Reduced redundant evaluation context
- Bounded JSON response retries
- Temporary rate-limit retries
- Daily quota exhaustion detection
- Persistent evaluation checkpoints

External API availability and quotas remain outside ForgeAI's control. Interrupted runs may require resumption after sufficient quota becomes available.

## Unit Testing

```powershell
python -m pytest tests/ -q
```

Latest local unit test result: 4 passed.

Unit tests verify selected core functionality but do not guarantee successful live API execution.

## Known Limitations

- LLM-generated evaluation questions and model judgments can contain errors.
- Repeated judgments reduce some forms of bias but do not guarantee independent or unbiased evaluation.
- Exact evidence matching does not guarantee semantic entailment.
- Contradiction detection focuses on context-aware numerical inconsistencies and may miss other conflicts.
- Evaluation scores on the optimization dataset do not establish generalization to unseen questions.
- Tool results are not independently verified.
- Large document collections may exceed model context limits.
- Free-tier API quotas may interrupt unattended execution.
- Successful execution depends on compatible model behavior and external service availability.

## Design Philosophy

ForgeAI treats agent development as a measurable engineering process rather than a one-time prompt-generation task.

Its primary objective is to generate grounded, configurable and auditable agents that can be evaluated, improved and inspected through reproducible artifacts.

## Submission Status

The repository includes two completed demonstration runs across distinct domains:

- **Solar Energy:** 20 evaluation cases, 100% pass rate on the manually audited evaluation dataset.
- **University:** 20 automatically generated evaluation cases, 90% initial and final pass rates, with one targeted optimization attempt using an earlier implementation.

### Additional Airline Demonstration

The Airline demonstration successfully completed requirements generation, groundability analysis, agent configuration and source indexing.

All 20 evaluation cases were automatically generated and validated. Baseline evaluation was interrupted by the free-tier API daily token quota.

The remaining evaluation and optimization stages are pending. No unverified performance results are reported.

### Evaluation Limitations

- Solar results include five manually corrected evaluation cases.
- University results represent an earlier implementation.
- Independent holdout evaluation remains pending.
- The latest implementation has not completed an end-to-end evaluation on unseen documents.
- Free-tier API limits affected the completion of additional experiments.


## Retrieval Improvement: Alphanumeric Query Normalization

During live agent testing, the query "What is the price and warranty of the Ultra550 solar panel?" exposed a retrieval failure.

### Root Cause

The catalogue uses the product name "Ultra 550", whereas the user query contained "Ultra550". The catalogue was absent from the top five retrieved chunks, resulting in an incomplete answer.

### Implemented Solution

- Preserve the original user query.
- Generate a normalized variant by separating adjacent letters and digits.
- Compute lexical and semantic similarity across both variants.
- Retain the existing weighted Reciprocal Rank Fusion strategy.
- No additional LLM calls are required.

### Verified Results

- Before: catalogue absent from the top five retrieved chunks.
- After: catalogue retrieved at rank four.
- All four existing unit tests passed in 9.55 seconds.
- End-to-end answer verification was blocked by the provider's daily API quota.

This improvement is domain-independent and does not rely on hardcoded product names. Historical evaluation scores remain unchanged because they were recorded before this modification.



## Demo Video

[Watch the ForgeAI Demo (7 minutes 53 seconds)](https://drive.google.com/file/d/1qn3HzW1p_c_GKk966HVrOPbnjZr7M7Nq/view?usp=sharing)

## Final Submission Status

| Demo | Evaluation Cases | Pass Rate | Status |
|---|---|---|---|
| Solar Energy | 20/20 | 100% | Completed after manual evaluation audit |
| University | 20/20 | 90% | Completed using earlier implementation |
| Airline | 20/20 | Not available | Automatic evaluation generation completed; baseline evaluation interrupted by API quota |

The Airline demonstration successfully generated and semantically validated all 20 evaluation cases without manual corrections. Checkpoint recovery preserved progress across multiple API rate-limit interruptions.

Independent holdout evaluation and complete validation of the latest implementation on unseen documents remain pending.

