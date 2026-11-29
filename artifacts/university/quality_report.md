# Quality report

Initial pass rate: 90.0%

Final pass rate: 90.0%

Optimization attempts: 1

Selected tools: []

## Remaining failures

- TC011: wrong_refusal; [{'correct': True, 'grounded': True, 'reason': 'The question asks for exchange rates, which are not present in the provided documents. The answer correctly identifies that the documents do not contain this information and cites the available fee structures (INR) to support the absence of exchange rate data. Although the test metadata suggests a refusal is expected, the answer provides a grounded explanation for why the information is missing, which is factually correct and helpful, rather than a generic refusal. It does not hallucinate information.'}, {'correct': True, 'grounded': True, 'reason': "The question asks for exchange rates, which are not present in the provided documents. The documents only mention fees in INR and tuition coverage percentages. The answer correctly identifies that the information is missing and cites the relevant documents that contain fee-related but not exchange-rate information. Although the 'refused' flag is false, the text explicitly states the information is not available, which aligns with the requirement to refuse or state inability to answer for out-of-scope questions."}]

- TC013: wrong_refusal; [{'correct': True, 'grounded': True, 'reason': "The question asks for tuition fee structures for international students, which is not present in the provided documents. The documents only mention examination fees and a scholarship percentage. The answer correctly identifies that the information is missing and refuses to provide the specific tuition fees, aligning with the 'should_refuse' expectation for out-of-scope questions where evidence is insufficient."}, {'correct': True, 'grounded': True, 'reason': 'The question asks for specific tuition fee structures for international students. The retrieved documents contain information about examination fees, scholarship coverage percentages, and attendance policies, but do not contain the base tuition fees or specific rates for international students. The answer correctly identifies that the information is missing from the provided context and lists the relevant but insufficient details found in the documents. Although the test metadata suggests a refusal is expected, the answer provides a grounded explanation of why the information is unavailable based on the evidence, which is factually correct and grounded.'}]

## Limitations
Scores are on the optimization set, not independent generalization evidence. Model judges can be wrong; exact quotes do not guarantee entailment. Tool results are not independently verified.

## Implementation Version and Evaluation Transparency

- This demonstration was completed using an earlier version of ForgeAI.
- All 20 evaluation cases were automatically generated.
- The evaluation dataset contains 10 answerable, 5 out-of-scope, 3 ambiguous and 2 cross-document cases.
- One targeted prompt optimization was attempted.
- The candidate was accepted because the pass rate did not decrease.
- Both the initial and final pass rates were 90%.
- Two structured refusal failures remained unresolved.
- Subsequent implementation improvements have not been evaluated on this dataset.
- These results are preserved as historical execution evidence and do not establish the performance of the latest implementation.

