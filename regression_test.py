import argparse
import json
from pathlib import Path
from difflib import SequenceMatcher

from forge import Runner, evaluate, save, verified


def load(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def normalize_question(text):
    return " ".join(text.lower().split())


def check_overlap(holdout, optimization):
    overlaps = []

    for h in holdout:
        for o in optimization:

            similarity = SequenceMatcher(
                None,
                normalize_question(h["question"]),
                normalize_question(o["question"])
            ).ratio()

            if similarity >= 0.85:
                overlaps.append({
                    "holdout_id": h["id"],
                    "optimization_id": o["id"],
                    "similarity": round(similarity, 3)
                })

    return overlaps


def regression_test(folder, artifacts, holdout_file):

    out = Path(artifacts)

    items = load(out / "source_chunks.json")
    optimization = load(out / "eval_set.json")
    holdout = load(holdout_file)

    initial = load(out / "initial_definition.json")
    final = load(out / "agent_definition.json")

    print("\n========== HOLDOUT EVALUATION ==========")

    overlaps = check_overlap(holdout, optimization)

    excluded = {
        x["holdout_id"] for x in overlaps
    }

    cases = [
        c for c in holdout
        if c["id"] not in excluded
    ]

    save(out / "holdout_overlap.json", overlaps)

    if not cases:
        raise ValueError("No independent cases remain.")

    for case in cases:

        if case["should_refuse"]:
            case["evidence"] = []

        elif not verified(case.get("evidence", []), items):
            raise ValueError(
                f"Missing or invalid evidence: {case['id']}"
            )

    print(f"Original holdout cases: {len(holdout)}")
    print(f"Excluded overlapping cases: {len(excluded)}")
    print(f"Cases to evaluate: {len(cases)}")

    print("\n[BASELINE] Evaluating initial agent...")

    before = evaluate(
        Runner(initial, folder),
        cases,
        items,
        checkpoint=out / "partial_holdout_initial.json"
    )

    save(out / "holdout_initial.json", before)

    print("\n[FINAL] Evaluating optimized agent...")

    after = evaluate(
        Runner(final, folder),
        cases,
        items,
        checkpoint=out / "partial_holdout_final.json"
    )

    save(out / "holdout_final.json", after)

    improvement = (
        after["pass_rate"] - before["pass_rate"]
    ) * 100

    result = {
        "total_holdout_cases": len(holdout),
        "excluded_cases": len(excluded),
        "evaluated_cases": len(cases),
        "initial_pass_rate": before["pass_rate"],
        "final_pass_rate": after["pass_rate"],
        "improvement_percentage_points": improvement,
        "used_for_optimization": False
    }

    save(out / "regression_report.json", result)

    report = (
        "# Independent Holdout Evaluation\n\n"
        f"- Original cases: {len(holdout)}\n"
        f"- Excluded overlapping cases: {len(excluded)}\n"
        f"- Evaluated cases: {len(cases)}\n"
        f"- Initial pass rate: {before['pass_rate']:.1%}\n"
        f"- Final pass rate: {after['pass_rate']:.1%}\n"
        f"- Improvement: {improvement:+.1f} percentage points\n\n"
        "## Methodology\n\n"
        "Holdout questions were not supplied to the optimizer.\n"
        "Similar question wording was screened before evaluation.\n\n"
        "## Limitations\n\n"
        "Text similarity cannot detect every semantic duplicate. "
        "The holdout set is small, uses the same source documents, "
        "and relies on model-based judges.\n"
    )

    (out / "regression_report.md").write_text(
        report,
        encoding="utf-8"
    )

    print("\n========== REGRESSION RESULTS ==========")
    print(f"Initial score: {before['pass_rate']:.1%}")
    print(f"Final score: {after['pass_rate']:.1%}")
    print(f"Improvement: {improvement:+.1f} percentage points")
    print(f"Reports saved to: {out}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--docs", required=True)
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--holdout", required=True)

    args = parser.parse_args()

    regression_test(
        args.docs,
        args.artifacts,
        args.holdout
    )