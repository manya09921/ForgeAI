import json
from pathlib import Path

from forge import chunks, load_docs, verified, save


EVIDENCE = {
    "solar": {
        "SOL-H01": [
            ("installation.txt",
             "A standard 1 kW system requires approximately 100 square feet of usable rooftop area.")
        ],
        "SOL-H02": [
            ("warranty.txt", "Prime 450: 12 years.")
        ],
        "SOL-H03": [
            ("energy_calculation.txt",
             "Daily energy in kWh = System capacity in kW multiplied by peak sunlight hours multiplied by performance ratio."),
            ("energy_calculation.txt",
             "The default performance ratio for preliminary estimates is 0.80.")
        ],
        "SOL-H04": [
            ("installation.txt",
             "Systems above 3 kW: INR 10,000 per kW for the entire system capacity.")
        ],
        "SOL-H05": [
            ("catalogue.csv",
             "SG003,SunGrid Ultra 550,550,22.1,16000,Monocrystalline,15,30"),
            ("warranty.txt", "Ultra 550: 15 years.")
        ],
        "SOL-H06": [
            ("maintenance.txt",
             "Premium plan: INR 7,000 per year, includes 6 cleaning visits and 2 inspections with priority support.")
        ],
        "SOL-H07": [
            ("energy_calculation.txt",
             "Customers must provide their electricity tariff and peak sunlight hours for personalized savings estimates."),
            ("energy_calculation.txt",
             "Daily energy in kWh = System capacity in kW multiplied by peak sunlight hours multiplied by performance ratio.")
        ],
        "SOL-H08": [],
        "SOL-H09": [],
        "SOL-H10": [
            ("catalogue.csv",
             "SG005,SunGrid Compact 200,200,19.5,6200,Monocrystalline,10,20"),
            ("installation.txt",
             "A site inspection costs INR 1,500.")
        ]
    },

    "airline": {
        "AIR-H01": [
            ("baggage.txt", "Economy Flex: 25 kg.")
        ],
        "AIR-H02": [
            ("cancellation.txt",
             "Economy Lite: INR 3,000 per passenger."),
            ("cancellation.txt",
             "Standard cancellation charges apply when tickets are cancelled at least 24 hours before departure.")
        ],
        "AIR-H03": [
            ("baggage.txt",
             "International flights: INR 1,200 per additional kg.")
        ],
        "AIR-H04": [
            ("checkin.txt",
             "International flights: Opens 24 hours before departure."),
            ("checkin.txt",
             "Online check-in closes 2 hours before departure.")
        ],
        "AIR-H05": [
            ("baggage.txt", "Business: 35 kg."),
            ("cancellation.txt",
             "Business: INR 1,000 per passenger."),
            ("cancellation.txt",
             "Standard cancellation charges apply when tickets are cancelled at least 24 hours before departure.")
        ],
        "AIR-H06": [
            ("rescheduling.txt",
             "Economy Flex: INR 500 per passenger."),
            ("rescheduling.txt",
             "Passengers must pay any increase in ticket fare."),
            ("passenger_services.txt",
             "Economy Flex: One complimentary standard meal.")
        ],
        "AIR-H07": [
            ("cancellation.txt",
             "Economy Lite: INR 3,000 per passenger."),
            ("cancellation.txt",
             "Economy Lite: INR 6,000 per passenger."),
            ("cancellation.txt",
             "Cancellations made less than 24 hours before departure incur an additional INR 1,000 per passenger.")
        ],
        "AIR-H08": [],
        "AIR-H09": [],
        "AIR-H10": [
            ("passenger_services.txt",
             "Wheelchair assistance is complimentary."),
            ("passenger_services.txt",
             "Special assistance must be requested at least 48 hours before departure.")
        ]
    }
}


def prepare(domain):

    folder = Path("demo_data") / domain / "docs"

    path = Path("regression") / f"{domain}_holdout.json"

    items = chunks(load_docs(folder))

    cases = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    print(f"\n========== {domain.upper()} ==========")

    for case in cases:

        evidence = []

        for document, quote in EVIDENCE[domain][case["id"]]:

            matches = [
                item for item in items
                if item["doc"] == document
                and quote in item["text"]
            ]

            if not matches:
                raise ValueError(
                    f"{case['id']}: Evidence not found "
                    f"in {document}: {quote}"
                )

            evidence.append({
                "id": matches[0]["id"],
                "quote": quote
            })

        case["evidence"] = evidence

        if case["id"] == "SOL-H01":
            case["expected_facts"] = [
                "Approximately 400 square feet"
            ]

        if case["id"] == "AIR-H06":
            case["expected_facts"] = [
                "500 INR per passenger plus any positive fare difference",
                "One complimentary standard meal"
            ]

        if not case["should_refuse"]:
            if not evidence or not verified(evidence, items):
                raise ValueError(
                    f"Invalid evidence: {case['id']}"
                )

        print(
            f"[VERIFIED] {case['id']} | "
            f"Evidence references: {len(evidence)}"
        )

    save(path, cases)

    print(f"\nSaved {len(cases)} validated cases to {path}")


if __name__ == "__main__":

    prepare("solar")
    prepare("airline")

    print("\nAll 20 holdout cases prepared successfully.")
    