import json
import io
import zipfile
import tempfile
from pathlib import Path

import streamlit as st
from forge import build, Runner


ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="ForgeAI | Agent Development Studio",
    page_icon="⚡",
    layout="wide"
)

st.markdown("""
<style>
    [data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        padding: 18px;
        min-height: 115px;
        box-sizing: border-box;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        color: var(--text-color);
    }

    [data-testid="stMainBlockContainer"], .block-container {
        padding-top: 4rem;
    }
    [data-baseweb="tab"][aria-selected="true"] {
        color: #60a5fa !important;
    }
    [data-baseweb="tab-highlight"] {
        background-color: #60a5fa !important;
    }
    button[role="tab"][aria-selected="true"], button[role="tab"][aria-selected="true"] * {
        color: #60a5fa !important;
    }
    .hero {
        padding: 18px 24px;
        background: linear-gradient(
            120deg, #172554, #172033
        );
        border: 1px solid #334155;
        border-radius: 15px;
        margin-bottom: 12px;
    }

    .hero h1 {
        color: #ffffff !important;
        margin: 0;
        font-size: 32px;
        padding: 0;
        line-height: 1.3;
    }

    .hero p {
        color: #e2e8f0 !important;
        margin: 6px 0 0;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>

<div class="hero">
    <h1>⚡ ForgeAI</h1>
    <p>Autonomous Agent Development & Quality Studio</p>
    <p>Define · Ground · Generate · Evaluate · Optimize</p>
</div>
""", unsafe_allow_html=True)


def read_json(path, default=None):
    path = Path(path)

    if not path.exists():
        return default

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def load_agent(artifact_dir, docs_dir, label=None):

    artifact_dir = Path(artifact_dir)

    definition = read_json(
        artifact_dir / "agent_definition.json"
    )

    score = read_json(
        artifact_dir / "scorecard.json"
    )

    if definition is None or score is None:
        raise ValueError(
            "This agent has not completed its build."
        )

    st.session_state.update(
        active_label=label or Path(artifact_dir).name,
        definition=definition,
        score=score,
        docs=str(docs_dir),
        artifacts=str(artifact_dir),
        messages=[]
    )


def artifact_zip(folder):
    """Export completed artifacts, excluding temporary checkpoints and credentials."""
    folder = Path(folder)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.iterdir()):
            if (path.is_file() and not path.is_symlink()
                    and path.suffix in {".json", ".md"}
                    and not path.name.startswith(("partial_", "."))):
                archive.write(path, arcname=path.name)
    return buffer.getvalue()


def get_artifact(filename, default=None):

    if "artifacts" not in st.session_state:
        return default

    return read_json(
        Path(st.session_state.artifacts) / filename,
        default
    )


with st.sidebar:

    st.header("Control Center")

    st.caption("AGENT DEVELOPMENT PIPELINE")

    st.markdown("""
    1. Requirements intake
    2. Groundability guard
    3. Agent generation
    4. Evaluation synthesis
    5. Dual-judge evaluation
    6. Failure analysis
    7. Self-optimization
    8. Quality reporting
    """)

    st.divider()

    st.subheader("Load existing agent")

    demo = st.selectbox(
        "Select demo",
        [
            "Solar Energy",
            "Airline Policy",
            "University",
            "Commerce"
        ]
    )

    demo_map = {
        "Solar Energy": "solar",
        "Airline Policy": "airline",
        "University": "university",
        "Commerce": "commerce"
    }

    domain = demo_map[demo]
    demo_dir = ROOT / "artifacts" / domain
    ready = all((demo_dir / name).exists() for name in (
        "agent_definition.json", "scorecard.json"
    ))
    if ready:
        st.caption("Completed build available")
    else:
        try:
            cases = read_json(demo_dir / "eval_set.json")
            if cases is None:
                cases = read_json(demo_dir / "partial_eval_set.json", [])
            if cases:
                st.progress(min(len(cases) / 20, 1.0))
                st.caption(f"{len(cases)}/20 evaluation cases generated")
            st.info("Build incomplete. Resume or build using the CLI.")
        except (OSError, ValueError):
            st.warning("Checkpoint could not be read.")

    if st.button("Load demo agent", use_container_width=True, disabled=not ready):
        try:
            load_agent(demo_dir, ROOT / "demo_data" / domain / "docs", demo)
            st.success("Agent loaded successfully.")
        except Exception as e:
            st.warning(str(e))

    st.divider()

    st.subheader("Engine capabilities")

    st.markdown("""
    - Hybrid RRF retrieval
    - Dual-judge evaluation
    - Failure fingerprinting
    - Contradiction detection
    - Optimization rollback
    - Evaluation checkpoints
    - Independent holdout testing
    """)

    if "definition" in st.session_state:
        st.success(f"Active: {st.session_state.get('active_label', 'Custom agent')}")
    else:
        st.info("No active agent")


studio, analytics, integrity, optimization, playground = st.tabs([
    "Agent Studio",
    "Quality Analytics",
    "Knowledge Integrity",
    "Optimization Lab",
    "Agent Playground"
])


# ==========================================
# AGENT STUDIO
# ==========================================

with studio:

    st.header("Build your AI agent")

    st.caption(
        "Describe the agent and provide its knowledge sources."
    )

    brief = st.text_area(
        "Agent requirements",
        height=180,
        placeholder=(
            "Describe the agent's purpose, audience, "
            "supported tasks, tone and restrictions..."
        )
    )

    files = st.file_uploader(
        "Knowledge documents",
        type=["pdf", "txt", "md", "csv"],
        accept_multiple_files=True
    )

    if files:

        c1, c2 = st.columns(2)

        c1.metric("Documents uploaded", len(files))

        c2.metric(
            "Total size",
            f"{sum(f.size for f in files) / 1024:.1f} KB"
        )

    st.caption(
        "Dashboard builds use automatic intake with "
        "conservative assumptions. Use the CLI interactive "
        "mode for manual clarification."
    )

    if st.button(
        "Generate and evaluate agent",
        type="primary",
        disabled=not (brief.strip() and files),
        use_container_width=True
    ):

        root = Path(tempfile.mkdtemp())

        docs = root / "docs"
        docs.mkdir()

        artifact_dir = root / "artifacts"

        names = [Path(f.name).name for f in files]

        if len(names) != len(set(names)):
            st.error("Uploaded filenames must be unique.")

        else:

            for f in files:
                (docs / Path(f.name).name).write_bytes(
                    f.getvalue()
                )

            st.session_state.last_build_path = str(root)

            try:

                with st.spinner(
                    "Building, evaluating and optimizing agent..."
                ):

                    definition, score = build(
                        brief,
                        docs,
                        artifact_dir
                    )

                    st.session_state.update(
                        active_label="Custom agent",
                        definition=definition,
                        score=score,
                        docs=str(docs),
                        artifacts=str(artifact_dir),
                        messages=[]
                    )

                st.success("Agent build completed.")

            except Exception as e:

                st.error(f"Build interrupted: {e}")

                st.info(
                    f"Build files retained at: {root}"
                )

    if "definition" in st.session_state:

        st.divider()

        st.subheader("Active agent configuration")

        definition = st.session_state.definition

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Retrieval Top-K",
            definition.get("top_k", "N/A")
        )

        c2.metric(
            "Chunk size",
            definition.get("chunk_size", "N/A")
        )

        c3.metric(
            "Selected tools",
            len(definition.get("tools", []))
        )

        st.write("**Retrieval method:** Hybrid TF-IDF + semantic embeddings (weighted RRF)")
        st.write("**Enabled tools:**", ", ".join(definition.get("tools", [])) or "None")
        with st.expander("Output contract"):
            contract = definition.get("output_contract")
            if contract is not None:
                st.json(contract) if isinstance(contract, (dict, list)) else st.write(contract)
            else:
                st.caption("No explicit output contract field in this definition.")

        st.download_button(
            "Download all generated artifacts (.zip)",
            data=artifact_zip(st.session_state.artifacts),
            file_name="forgeai_artifacts.zip",
            mime="application/zip"
        )
        st.caption("Includes saved JSON and Markdown artifacts, excluding partial checkpoints. Source documents are not included.")

        with st.expander("System prompt"):
            st.write(
                definition.get("system_prompt", "")
            )

        with st.expander("Complete agent definition"):
            st.json(definition)

        st.download_button(
            "Download agent definition",
            data=json.dumps(definition, indent=2),
            file_name="agent_definition.json",
            mime="application/json"
        )


# ==========================================
# QUALITY ANALYTICS
# ==========================================

with analytics:

    st.header("Evaluation and quality analytics")

    if "score" not in st.session_state:

        st.info("Build or load an agent to view analytics.")

    else:

        score = st.session_state.score

        baseline = get_artifact("scorecard_0.json")

        initial = (
            baseline["pass_rate"]
            if baseline else None
        )

        final = score["pass_rate"]

        rows = score.get("rows", [])

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Initial pass rate",
            f"{initial:.1%}"
            if initial is not None else "N/A"
        )

        c2.metric(
            "Final pass rate",
            f"{final:.1%}",
            delta=(
                f"{(final - initial) * 100:+.1f} pp"
                if initial is not None and final != initial else None
            )
        )

        c3.metric(
            "Passed tests",
            f"{sum(r['passed'] for r in rows)}/{len(rows)}"
        )

        c4.metric(
            "Failed tests",
            sum(not r["passed"] for r in rows)
        )

        audit = get_artifact("eval_audit.json")
        if audit is not None:
            st.info("Evaluation transparency: this dataset was manually audited. "
                    "See the audit record for corrections. Scores are not independent holdout results.")
            with st.expander("Evaluation audit record"):
                st.json(audit)
        else:
            st.caption("Scores are measured on the optimization dataset, not independent holdout results.")

        st.subheader("Performance by category")
        cases = get_artifact("eval_set.json", []) or []
        category_map = {c["id"]: c.get("category", "unknown") for c in cases}
        groups = {}
        for row in rows:
            category = row.get("category") or category_map.get(row["id"], "unknown")
            counts = groups.setdefault(category, [0, 0])
            counts[0] += int(bool(row.get("passed")))
            counts[1] += 1
        for category, (passed, total) in sorted(groups.items()):
            st.write(f"**{category.replace('_', ' ').title()}** — {passed}/{total} passed ({passed / total:.0%})")
            st.progress(passed / total)
        if not groups:
            st.caption("No evaluated cases available.")

        st.subheader("Evaluation results")

        st.dataframe(
            [
                {
                    "Test": r["id"],
                    "Category": r.get("category", "Unknown"),
                    "Question": r["question"],
                    "Correct": r.get("correct"),
                    "Grounded": r.get("grounded"),
                    "Refusal correct": r.get("refusal_correct"),
                    "Result": (
                        "PASS" if r["passed"] else "FAIL"
                    ),
                    "Failure": r.get("failure") or "-"
                }
                for r in rows
            ],
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Failure fingerprints")

        fingerprints = score.get(
            "failure_fingerprints"
        )

        if fingerprints is None:

            st.info(
                "Fingerprint analysis is unavailable "
                "for this historical scorecard."
            )

        elif not fingerprints:

            st.success(
                "No failure fingerprints in this scorecard."
            )

        else:

            for pattern in fingerprints:

                with st.expander(
                    f"{pattern['fingerprint']} | "
                    f"{pattern['occurrences']} occurrence(s)"
                ):

                    severity = pattern["severity"].upper()

                    if severity == "HIGH":
                        st.error(f"Severity: {severity}")
                    else:
                        st.warning(f"Severity: {severity}")

                    st.write(
                        "**Affected tests:**",
                        ", ".join(pattern["affected_tests"])
                    )

                    st.write(
                        "**Recommended action:**",
                        pattern["recommended_action"]
                    )

        with st.expander("Detailed test responses"):
            st.json(rows)

        report_path = (
            Path(st.session_state.artifacts)
            / "quality_report.md"
        )

        if report_path.exists():

            report = report_path.read_text(
                encoding="utf-8"
            )

            with st.expander("Complete quality report"):
                st.markdown(report)

            st.download_button(
                "Download quality report",
                data=report,
                file_name="quality_report.md"
            )


# ==========================================
# KNOWLEDGE INTEGRITY
# ==========================================

with integrity:

    st.header("Knowledge integrity analysis")

    requirements = get_artifact(
        "requirements.json"
    )

    if requirements is None:

        st.info("No requirements analysis available.")

    else:

        st.subheader("Groundability guard")

        coverage = requirements.get("coverage", [])

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Supported",
            sum(
                c.get("status") == "supported"
                for c in coverage
            )
        )

        c2.metric(
            "Partial",
            sum(
                c.get("status") in (
                    "partial",
                    "partially_supported"
                )
                for c in coverage
            )
        )

        c3.metric(
            "Missing",
            sum(
                c.get("status") == "missing"
                for c in coverage
            )
        )

        for item in coverage:

            status = item.get("status", "unknown")

            message = (
                f"{item.get('topic', 'Topic')} — "
                f"{status.upper()}"
            )

            if status == "supported":
                st.success(message)

            elif status == "missing":
                st.error(message)

            else:
                st.warning(message)

            if item.get("reason"):
                st.caption(item["reason"])

        with st.expander("Structured requirements"):
            st.json(requirements)

    st.divider()

    st.subheader("Source contradiction detection")

    contradictions = get_artifact(
        "contradiction_report.json"
    )

    if contradictions is None:

        st.info("Contradiction analysis not available.")

    else:

        c1, c2 = st.columns(2)

        c1.metric(
            "Chunks scanned",
            contradictions.get("chunks_scanned", 0)
        )

        c2.metric(
            "Potential conflicts",
            contradictions.get("total_conflicts", 0)
        )

        conflicts = contradictions.get("conflicts", [])

        if not conflicts:

            st.success(
                "No potential numerical contradictions detected."
            )

        for conflict in conflicts:

            with st.expander(
                f"{conflict['id']} — Potential conflict"
            ):

                left, right = st.columns(2)

                with left:

                    st.markdown("**Source A**")

                    st.write(
                        conflict["claim_a"]["document"]
                    )

                    st.warning(
                        conflict["claim_a"]["quote"]
                    )

                with right:

                    st.markdown("**Source B**")

                    st.write(
                        conflict["claim_b"]["document"]
                    )

                    st.warning(
                        conflict["claim_b"]["quote"]
                    )

                st.write(
                    conflict.get("recommended_action", "")
                )

        st.caption(
            "Rule-based numerical detection does not "
            "guarantee detection of all contradictions."
        )


# ==========================================
# OPTIMIZATION LAB
# ==========================================

with optimization:

    st.header("Self-optimization laboratory")

    logs = get_artifact("iteration_logs.json")

    if logs is None:

        st.info("No optimization history available.")

    else:

        st.metric("Optimization attempts", len(logs))

        baseline = get_artifact("scorecard_0.json")

        if not logs:
            if baseline and baseline.get("pass_rate") == 1:
                st.success("No optimization required — baseline achieved 100% on the evaluation set.")
            else:
                st.info("No optimization iterations recorded.")
            if baseline:
                left, right = st.columns(2)
                left.metric("Baseline", f"{baseline['pass_rate']:.1%}")
                right.metric("Final score", f"{st.session_state.score['pass_rate']:.1%}")

        elif baseline:

            history = {
                "Pass rate (%)": [
                    baseline["pass_rate"] * 100
                ] + [
                    entry["after"] * 100
                    for entry in logs
                ]
            }

            st.caption(
                "Baseline and candidate scores, "
                "including rejected candidates."
            )

            st.line_chart(history)

        for entry in logs:

            iteration = entry["iteration"]

            accepted = entry.get("accepted", False)

            label = (
                "Accepted" if accepted else "Rolled back"
            )

            with st.expander(
                f"Iteration {iteration} — {label}"
            ):

                c1, c2 = st.columns(2)

                c1.metric(
                    "Before",
                    f"{entry['before']:.1%}"
                )

                c2.metric(
                    "Candidate",
                    f"{entry['after']:.1%}"
                )

                if accepted:
                    st.success("Candidate accepted.")
                else:
                    st.warning("Previous agent retained.")

                st.markdown("**Configuration changes**")

                st.json(entry.get("changes", []))

                if "fingerprints_before" in entry:

                    st.markdown("**Failure fingerprints before**")

                    st.json(entry["fingerprints_before"])

                if "fingerprints_after" in entry:

                    st.markdown("**Failure fingerprints after**")

                    st.json(entry["fingerprints_after"])

    st.divider()

    st.subheader("Independent holdout evaluation")

    regression = get_artifact(
        "regression_report.json"
    )

    if regression is None:

        st.info(
            "Holdout evaluation has not been completed."
        )

    else:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Initial holdout score",
            f"{regression['initial_pass_rate']:.1%}"
        )

        c2.metric(
            "Final holdout score",
            f"{regression['final_pass_rate']:.1%}"
        )

        c3.metric(
            "Improvement",
            f"{regression['improvement_percentage_points']:+.1f} pp"
        )

        st.write(
            "Evaluated cases:",
            regression["evaluated_cases"]
        )

        st.write(
            "Excluded overlapping cases:",
            regression["excluded_cases"]
        )

        st.caption(
            "Holdout cases are not supplied to the optimizer. "
            "Scores remain subject to model-judge limitations."
        )


# ==========================================
# AGENT PLAYGROUND
# ==========================================

@st.cache_resource(show_spinner=False)
def cached_runner(definition_json, docs):

    return Runner(
        json.loads(definition_json),
        docs
    )


with playground:

    st.header("Agent playground")

    if "definition" not in st.session_state:

        st.info("Build or load an agent to start chatting.")

    else:

        if "messages" not in st.session_state:
            st.session_state.messages = []

        if st.button("Clear conversation"):
            st.session_state.messages = []

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                if message.get("details"):

                    with st.expander("Response evidence"):
                        st.json(message["details"])

        cases = get_artifact("eval_set.json", []) or []
        suggested = {}
        for case in cases:
            category = case.get("category", "unknown")
            q = case.get("question")
            if isinstance(q, str) and q.strip():
                suggested.setdefault(category, q)
        selected_question = None
        if suggested:
            with st.expander("Try example questions", expanded=True):
                st.caption("Examples from the evaluation dataset, not independent tests. Clicking a question sends an API request.")
                for i, (category, example) in enumerate(suggested.items()):
                    if st.button(f"{category.replace('_', ' ').title()}: {example}", key=f"example_{i}"):
                        selected_question = example
        typed_question = st.chat_input("Ask your generated agent...")
        question = typed_question or selected_question

        if question:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            try:

                with st.chat_message("assistant"):

                    with st.spinner("Retrieving and reasoning..."):

                        runner = cached_runner(
                            json.dumps(
                                st.session_state.definition,
                                sort_keys=True
                            ),
                            st.session_state.docs
                        )

                        answer, evidence, tool = runner.answer(
                            question
                        )

                    st.markdown(answer["answer"])

                    if answer["refused"]:
                        st.warning(
                            "Request refused by agent."
                        )

                    details = {
                        "refused": answer["refused"],
                        "cited_sources": answer["sources"],
                        "retrieved_evidence": evidence,
                        "tool_result": tool
                    }

                    with st.expander("Response evidence"):
                        st.json(details)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer["answer"],
                    "details": details
                })

            except Exception as e:
                st.error(f"Agent error: {e}")

        st.caption(
            "Each question is evaluated independently. "
            "Conversation history is displayed but is not "
            "passed to the agent."
        )


st.divider()

st.caption(
    "ForgeAI — Autonomous Agent Generation, "
    "Evaluation and Self-Optimization Framework"
)
