import re
from itertools import combinations
from decimal import Decimal


NUMBER = re.compile(
    r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?![\w.])"
)


def extract_claims(items):
    claims = []

    for item in items:
        context = ""

        for line in item["text"].splitlines():
            line = line.strip()

            if not line:
                continue

            # Identify section headings.
            if (
                line.endswith(":")
                and not line.startswith("-")
                and not NUMBER.search(line)
            ):
                context = line.rstrip(":").lower()
                continue

            sentences = re.split(
                r"(?<=[.!?])\s+", line
            )

            for sentence in sentences:
                sentence = sentence.strip()

                if not sentence:
                    continue

                matches = list(NUMBER.finditer(sentence))

                if len(matches) != 1:
                    continue

                match = matches[0]

                value = Decimal(
                    match.group().replace(",", "")
                )

                template = NUMBER.sub(
                    "<VALUE>", sentence
                ).lower()

                template = re.sub(
                    r"[^a-z0-9<>%]+", " ", template
                ).strip()

                # Skip context-dependent bullet points
                # when their section heading is missing.
                if sentence.startswith("-") and not context:
                    continue

                if context:
                    template = f"{context} :: {template}"

                claims.append({
                    "source": item["id"],
                    "document": item["doc"],
                    "quote": sentence,
                    "value": str(value),
                    "context": context,
                    "template": template
                })

    return claims


def detect_contradictions(items):
    claims = extract_claims(items)
    conflicts = []
    seen = set()

    for a, b in combinations(claims, 2):

        if a["document"] == b["document"]:
            continue

        if a["template"] != b["template"]:
            continue

        if Decimal(a["value"]) == Decimal(b["value"]):
            continue

        key = (
            a["template"],
            tuple(sorted([
                a["document"], b["document"]
            ])),
            tuple(sorted([
                a["value"], b["value"]
            ]))
        )

        if key in seen:
            continue

        seen.add(key)

        conflicts.append({
            "id": f"CF{len(conflicts) + 1:03d}",
            "type": "numerical_conflict",
            "status": "potential_conflict",
            "severity": "high",
            "claim_a": a,
            "claim_b": b,
            "recommended_action": (
                "Present both source claims and request "
                "clarification before selecting a value."
            )
        })

    return conflicts
def expand_conflicting_evidence(evidence, items, conflicts):
    expanded = list(evidence)

    retrieved_ids = {
        item["id"] for item in evidence
    }

    lookup = {
        item["id"]: item for item in items
    }

    relevant_conflicts = []

    for conflict in conflicts:
        a = conflict["claim_a"]["source"]
        b = conflict["claim_b"]["source"]

        if a in retrieved_ids or b in retrieved_ids:

            relevant_conflicts.append(conflict)

            for source_id in (a, b):
                if (
                    source_id in lookup
                    and source_id not in retrieved_ids
                ):
                    expanded.append(lookup[source_id])
                    retrieved_ids.add(source_id)

    return expanded, relevant_conflicts