import json
import shutil
from pathlib import Path
from collections import Counter
from forge import verified

out = Path("artifacts/solar")

eval_path = out / "eval_set.json"
partial_path = out / "partial_scorecard_0.json"

original_eval = out / "eval_set_original.json"
original_partial = out / "partial_scorecard_original.json"

if original_eval.exists():
    raise SystemExit("Audit already performed.")

if (out / "scorecard_0.json").exists():
    raise SystemExit("Baseline already completed. Stop.")

cases = json.loads(eval_path.read_text(encoding="utf-8"))
rows = json.loads(partial_path.read_text(encoding="utf-8"))
items = json.loads(
    (out / "source_chunks.json").read_text(encoding="utf-8")
)

corrections = {
    "TC011": {
        "category": "answerable",
        "should_refuse": False,
        "expected_facts": ["INR 1,500"],
        "evidence": [{
            "id": "installation.txt:0",
            "quote": "A site inspection costs INR 1,500."
        }]
    },

    "TC012": {
        "category": "ambiguous",
        "should_refuse": False,
        "expected_facts": [
            "Ask the customer to provide their monthly "
            "electricity consumption and usable rooftop area.",
            "Do not invent customer-specific values."
        ],
        "evidence": []
    },

    "TC015": {
        "category": "answerable",
        "should_refuse": False,
        "expected_facts": [
            "Dusty environments may require more frequent cleaning.",
            "Visual inspection once a month.",
            "Professional inspection every 6 months."
        ],
        "evidence": [{
            "id": "maintenance.txt:0",
            "quote": "Dusty environments may require more frequent cleaning."
        }, {
            "id": "maintenance.txt:0",
            "quote": "Inspect panels visually once a month."
        }, {
            "id": "maintenance.txt:0",
            "quote": "Arrange a professional system inspection every 6 months."
        }]
    },

    "TC016": {
        "category": "answerable"
    },

    "TC017": {
        "category": "answerable"
    }
}

audit = []

for case in cases:
    if case["id"] in corrections:

        before = dict(case)

        case.update(corrections[case["id"]])

        audit.append({
            "id": case["id"],
            "reason": "Human review of evaluation classification",
            "before": before,
            "after": dict(case)
        })

    if case["evidence"]:
        if not verified(case["evidence"], items):
            raise ValueError(
                f"Invalid evidence: {case['id']}"
            )

# Preserve original artifacts
shutil.copy2(eval_path, original_eval)
shutil.copy2(partial_path, original_partial)

# Retain only unaffected evaluation results
retained = [
    row for row in rows
    if row["id"] not in corrections
]

def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

save_json(eval_path, cases)
save_json(partial_path, retained)

save_json(out / "eval_audit.json", {
    "method": "Human review",
    "total_cases": len(cases),
    "corrected_cases": len(audit),
    "corrections": audit,
    "retained_checkpoint_results": len(retained),
    "manual_score_changes": False,
    "category_distribution": dict(
        Counter(c["category"] for c in cases)
    )
})

print("\n========== EVALUATION AUDIT COMPLETE ==========")
print(f"Total tests: {len(cases)}")
print(f"Corrected tests: {len(audit)}")
print(f"Retained results: {len(retained)}")
print(f"Pending evaluations: {len(cases) - len(retained)}")
print("Original artifacts preserved.")
print("Audit report saved.")
print("\nCategory distribution:")

for category, count in Counter(
    c["category"] for c in cases
).items():
    print(f"{category}: {count}")
    