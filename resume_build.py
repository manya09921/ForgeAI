
import json
import time
import argparse
from pathlib import Path
from contradictions import detect_contradictions

from forge import (
    Runner,
    evaluate,
    optimize,
    save,
    failure_fingerprints,
    fingerprint_report,
    make_evals
)

def load(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def resume_build(folder, out):

    start_time = time.time()

    out = Path(out)

    required = [
        "source_chunks.json",
        "requirements.json",
        "initial_definition.json"
    ]

    for name in required:
        if not (out / name).exists():
            raise FileNotFoundError(
                f"Missing checkpoint: {name}"
            )

    print("\n========== RESUMING FORGEAI ==========")

    items = load(out / "source_chunks.json")
    eval_path = out / "eval_set.json"
    if eval_path.exists():
        cases = load(eval_path)
        print(
            "[RECOVERY] Existing evaluation dataset restored.",
            flush=True
        )
    else:
        print(
            "[RECOVERY] Resuming from evaluation generation.",
            flush=True
        )
        req = load(out / "requirements.json")
        cases = make_evals(
            req,
            items,
            checkpoint=out / "partial_eval_set.json"
        )
        save(eval_path, cases)
        print(
            f"[RECOVERY] {len(cases)} evaluation cases saved.",
            flush=True
        )
    conflicts = detect_contradictions(items)

    save(out / "contradiction_report.json", {
        "method": "context_aware_numerical_matching",
        "chunks_scanned": len(items),
        "total_conflicts": len(conflicts),
        "conflicts": conflicts,
        "limitations": (
            "Rule-based detection of numerical conflicts. "
            "Does not guarantee complete document consistency."
        )
    })

    print(
        f"[CONTRADICTION SCAN] "
        f"{len(conflicts)} potential conflicts detected."
    )

    d = load(out / "initial_definition.json")
    baseline_path = out / "scorecard_0.json"
    if baseline_path.exists():
        score = load(baseline_path)
        print("[RECOVERY] Baseline scorecard restored.")
    else:
        print(
            "[RECOVERY] Resuming incomplete baseline evaluation.",
            flush=True
        )
        score = evaluate(
            Runner(d, folder),
            cases,
            items,
            checkpoint=out / "partial_scorecard_0.json"
        )
        save(baseline_path, score)
        print("[RECOVERY] Baseline evaluation completed.")
    initial = score["pass_rate"]
    logs = []

    log_path = out / "iteration_logs.json"

    # Restore completed optimization iterations
    if log_path.exists():

        logs = load(log_path)

        for entry in logs:

            i = entry["iteration"]

            if entry["accepted"]:

                d = load(out / f"definition_{i}.json")
                score = load(out / f"scorecard_{i}.json")

    start_iteration = max(
        (entry["iteration"] for entry in logs),
        default=0
    ) + 1
    if logs and not logs[-1]["accepted"]:
        start_iteration = 4
        print("[RECOVERY] Previous rollback respected.")

    print(f"[CHECKPOINT] Loaded {len(cases)} tests")
    print(f"[CHECKPOINT] Initial score: {initial:.1%}")
    print(f"[CHECKPOINT] Current score: {score['pass_rate']:.1%}")
    print(f"[CHECKPOINT] Next iteration: {start_iteration}")

    # Continue optimization
    for i in range(start_iteration, 4):

        if score["pass_rate"] == 1:
            print("[SUCCESS] All tests passed.")
            break

        print(
            f"\n========== OPTIMIZATION {i}/3 ==========",
            flush=True
        )

        category_map = {
            c['id']: c['category']
            for c in cases
        }

        for row in score['rows']:
            row['category'] = category_map.get(
                row['id'], 'unknown'
            )
        candidate, changes = optimize(d, score)

        if not changes:
            print("[OPTIMIZER] No further changes available.")
            break

        new = evaluate(
            Runner(candidate, folder),
            cases,
            items,
            checkpoint=out / f"partial_scorecard_{i}.json"
        )

        accepted = new["pass_rate"] >= score["pass_rate"]

        save(out / f"scorecard_{i}.json", new)
        save(out / f"definition_{i}.json", candidate)

        logs.append({
            "iteration": i,
            "changes": changes,
            "before": score["pass_rate"],
            "after": new["pass_rate"],
            "accepted": accepted,
            "fingerprints_before": failure_fingerprints(
                [r for r in score["rows"] if not r["passed"]],
                cases
            ),
            "fingerprints_after": failure_fingerprints(
                [r for r in new["rows"] if not r["passed"]],
                cases
            )
        })

        save(log_path, logs)

        print(f"[BEFORE] {score['pass_rate']:.1%}")
        print(f"[AFTER] {new['pass_rate']:.1%}")

        if accepted:
            d, score = candidate, new
            print("[OPTIMIZER] Candidate accepted.")

        else:
            print("[ROLLBACK] Candidate rejected.")
            break

    # Save final results
    category_map = {
        c['id']: c['category']
        for c in cases
    }

    for row in score['rows']:
        row['category'] = category_map.get(
            row['id'], 'unknown'
        )

    score['failure_fingerprints'] = failure_fingerprints(
        [r for r in score['rows'] if not r['passed']],
        cases
    )
    save(log_path, logs)
    save(out / "agent_definition.json", d)
    save(out / "scorecard.json", score)

    elapsed = time.time() - start_time

    report = (
        "# Quality report\n\n"
        f"Initial pass rate: {initial:.1%}\n\n"
        f"Final pass rate: {score['pass_rate']:.1%}\n\n"
        f"Optimization attempts: {len(logs)}\n\n"
        f"Selected tools: {d['tools']}\n\n"
        f"Resume execution time: {elapsed / 60:.2f} minutes\n\n"
        "## Remaining failures\n"
    )

    remaining = [
        r for r in score["rows"]
        if not r["passed"]
    ]

    if not remaining:
        report += "\nNo remaining failures on the evaluation set.\n"

    else:
        for r in remaining:
            report += (
                f"\n- {r['id']}: {r['failure']}; "
                f"{r['judgments']}\n"
            )

    report += fingerprint_report(score, cases)
    report += (
        "\n## Source Contradiction Analysis\n\n"
        f"- Source chunks scanned: {len(items)}\n"
        f"- Potential conflicts detected: {len(conflicts)}\n"
        "- Detection method: Context-aware numerical matching\n"
        "- Detailed results: contradiction_report.json\n"
        "- Limitation: Undetected conflicts may still exist.\n"
    )
    report += (
        "\n## Limitations\n"
        "Scores are on the optimization set, not "
        "independent generalization evidence. "
        "Model judges can be wrong; exact quotes "
        "do not guarantee entailment. Tool results "
        "are not independently verified.\n"
    )

    (out / "quality_report.md").write_text(
        report,
        encoding="utf-8"
    )

    print("\n========== RESUME COMPLETED ==========")
    print(f"Initial pass rate: {initial:.1%}")
    print(f"Final pass rate: {score['pass_rate']:.1%}")
    print(f"Total optimization attempts: {len(logs)}")
    print(f"Time taken: {elapsed / 60:.2f} minutes")
    print(f"Artifacts saved to: {out}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--docs", required=True)
    parser.add_argument("--out", required=True)

    args = parser.parse_args()

    resume_build(args.docs, args.out)
