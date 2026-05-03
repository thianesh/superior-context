# Medical Query Rephrase Validation Checklist

A rephrased query is considered **SUCCESSFUL** only if it satisfies **ALL** the following criteria. If any check fails, the rephrased query must be discarded or regenerated.

## 1. Medical Entity Integrity
- [ ] **Zero Entity Loss**: All primary medical entities (diseases, drugs, anatomical parts, procedures) from the original query are present.
- [ ] **No Synonym Misalignment**: If a formal term (e.g., *Myocardial Infarction*) is replaced with a colloquial one (e.g., *Heart Attack*), the semantic meaning remains identical within the medical context.
- [ ] **Specific-to-General Guard**: A specific term (e.g., *Type 2 Diabetes*) must **NOT** be generalized (e.g., to just *Diabetes*) unless the original query was already general.

## 2. Intent & Scope Consistency
- [ ] **Action Verb Alignment**: The core goal (e.g., *dosage*, *side effect*, *contraindication*, *diagnosis*) is identical.
- [ ] **No Intent Expansion**: The rephrased query does not ask for additional information not present in the original (e.g., adding "and its costs" to a query about "efficacy").
- [ ] **Temporal/Demographic Consistency**: If the original query specifies a population (e.g., *pediatric*, *elderly*) or a timeframe, it is strictly preserved.

## 3. Factuality & Hallucination Control
- [ ] **No Entity Injection**: No new medical conditions, drugs, or symptoms have been added that were not in the original.
- [ ] **Relationship Preservation**: The relationship between entities is maintained (e.g., if asking about *Drug A's effect on Condition B*, it hasn't switched to *Condition B's effect on Drug A*).

## 4. Linguistic Diversity (For Centroid Pulling)
- [ ] **Grammatical Variation**: The sentence structure is different from the original (e.g., changing from a direct question "What is...?" to an imperative "Describe the..." or a statement "Looking for information on...").
- [ ] **Vocabulary Shift**: Uses different non-medical keywords while keeping the medical entities stable (e.g., "usage" vs "administration" vs "application").

## 5. Metadata/Format
- [ ] **Plain Text**: No markdown, no quotes, no conversational filler (e.g., "Here is a rephrased query:").
- [ ] **Conciseness**: The length is comparable to the original query; it is not unnecessarily verbose.
