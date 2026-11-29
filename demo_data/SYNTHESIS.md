# Synthetic Dataset Documentation

All demonstration datasets used in ForgeAI are synthetic and were created specifically for this project with AI-assisted authoring. They do not represent actual companies, institutions, customers or official policies.

## 1. Solar Energy — SunGrid Energy

A fictional residential solar energy provider.

### Design Instructions

Create a fictional solar energy company with a five-product catalogue, installation policies, energy generation formulas, warranty conditions and maintenance plans. Include numerical values, pricing thresholds, exceptions and cross-document dependencies.

### Documents

- `catalogue.csv` — Panel specifications, prices and warranty periods.
- `installation.txt` — Installation charges, space requirements and timelines.
- `energy_calculation.txt` — Energy generation, savings and payback formulas.
- `maintenance.txt` — Maintenance schedules and service plans.
- `warranty.txt` — Warranty coverage, exclusions and claim procedures.

### Evaluation Objectives

- Numerical reasoning and calculator usage.
- Structured CSV lookup.
- Cross-document information retrieval.
- Handling incomplete customer requirements.
- Refusing unsupported claims and guarantees.

## 2. Airline — AeroVista Airlines

A fictional airline providing domestic and international passenger services.

### Design Instructions

Create a fictional airline with multiple fare classes, baggage allowances, cancellation charges, refund conditions, rescheduling rules, check-in deadlines and passenger assistance services. Include conditional pricing, exceptions and dependencies between documents.

### Documents

- `baggage.txt` — Baggage allowances and excess charges.
- `cancellation.txt` — Cancellation fees and refund policies.
- `checkin.txt` — Check-in deadlines and boarding requirements.
- `fare_classes.csv` — Structured fare-class information.
- `passenger_services.txt` — Passenger assistance and additional services.
- `rescheduling.txt` — Flight modification rules and charges.

### Evaluation Objectives

- Conditional policy reasoning.
- Fee calculations.
- Fare-class comparisons.
- Cross-document reasoning.
- Clarification of ambiguous passenger requests.
- Refusal of unsupported live flight information, visa advice and guarantees.

## 3. University

A fictional university with distinct attendance, examination and scholarship policies, including numerical thresholds, deadlines and cross-document dependencies.

This dataset was created for initial pipeline development and testing.

## 4. Commerce

A fictional retailer with a five-row product catalogue and distinct returns and warranty policies, including fees, exceptions and cross-document dependencies.

This dataset was created for initial pipeline development and testing.

## Dataset Design Principles

- Distinct application domains.
- Explicit numerical values and policy conditions.
- Structured and unstructured document formats.
- Cross-document dependencies.
- Answerable, ambiguous and out-of-scope scenarios.
- Opportunities for relevant tool selection.
- Verifiable source evidence.

## Evaluation Transparency

The Solar evaluation dataset was manually audited after automatic generation. Five cases were corrected, with changes preserved in the corresponding evaluation audit artifact.

Automated semantic validation was subsequently introduced to reduce similar evaluation-label errors.

Separate manually authored holdout datasets are provided for Solar and Airline and are intended for evaluation outside the optimization loop.

## Disclaimer

All company names, policies, prices, charges, specifications and institutional rules in these datasets are fictional and intended exclusively for software development and evaluation. They must not be treated as real-world professional or commercial advice.