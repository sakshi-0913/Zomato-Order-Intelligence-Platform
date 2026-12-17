
# Part D — Support Assistant

## Task 1: Ticket Triage Evaluation

### 1.1 Objective

The objective of ticket triage is to classify customer support tickets into six predefined categories:

- refund
- wrong_item
- food_quality
- payment_failure
- delivery_delay
- account

### 1.2 Dataset and Evaluation Setup

- Dataset: `data/tickets.csv`
- Total tickets: 600
- Evaluation sample: 100 tickets
- Sampling method: Random sampling
- Random state: 42
- Few-shot examples: Six examples, one per category
- Example overlap with evaluation sample: Zero

### 1.3 Classification Implementation

A deterministic keyword-based fallback classifier was used because the available local hardware could not reliably run the selected small language model for structured JSON classification.

The classifier:
1. Converts ticket text to lowercase.
2. Checks category-specific keyword patterns.
3. Assigns the category with the highest matching keyword count.
4. Returns an invalid result if no keyword matches.
5. Validates the output category.

The zero-shot and few-shot prompt files were retained. However, the fallback classifier does not use prompt content to make predictions. Therefore, this evaluation is not a genuine comparison of LLM zero-shot and few-shot prompting.

### 1.4 Evaluation Results

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Accuracy | 1.00 | 1.00 |
| Invalid count | 0 | 0 |
| Invalid output rate | 0.00 | 0.00 |

Both configurations produced identical results because they use the same deterministic keyword rules.

### 1.5 Per-Class Evaluation

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| refund | 1.00 | 1.00 | 1.00 | 13 |
| wrong_item | 1.00 | 1.00 | 1.00 | 18 |
| food_quality | 1.00 | 1.00 | 1.00 | 15 |
| payment_failure | 1.00 | 1.00 | 1.00 | 23 |
| delivery_delay | 1.00 | 1.00 | 1.00 | 18 |
| account | 1.00 | 1.00 | 1.00 | 13 |

### 1.6 Confusion Matrix

Rows represent actual categories and columns represent predicted categories.

| Actual / Predicted | refund | wrong_item | food_quality | payment_failure | delivery_delay | account |
|---|---:|---:|---:|---:|---:|---:|
| refund | 13 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 18 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 15 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| delivery_delay | 0 | 0 | 0 | 0 | 18 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

### 1.7 Zero-shot and Few-shot Comparison

Both evaluation configurations achieved identical accuracy and invalid-output rates.

No improvement from few-shot prompting can be established because the deterministic fallback uses the same keyword rules for both configurations and does not consume the prompt examples.

### 1.8 Limitations

- The implementation is a deterministic keyword-based fallback, not an instruction-tuned language model.
- Keyword matching may fail on unseen wording, ambiguous tickets, spelling variations, and overlapping categories.
- The evaluation sample is synthetic.
- The keyword rules were expanded after inspecting unclassified examples from the evaluation sample. Therefore, the 100% result is not an independent estimate of generalization performance.
- A genuine LLM prompt-engineering comparison remains outstanding.

### 1.9 Generated Output Files

The following evaluation artifacts were generated in the `reports/` directory:

- `partD_triage_comparison.csv`
- `partD_zero_shot_class_metrics.csv`
- `partD_few_shot_class_metrics.csv`
- `partD_zero_shot_confusion_matrix.csv`
- `partD_few_shot_confusion_matrix.csv`
- `partD_zero_shot_invalid_tickets.csv`
- `partD_few_shot_invalid_tickets.csv`

## Task 4 — RAG Answers and Threshold Guardrail

### Answer generation
The RAG answer function retrieves relevant help-center information and uses a deterministic policy-text stub to produce an answer. It returns the following exact fallback when the top dense-retrieval similarity is below the selected threshold:

"I don't have information about that. Please contact support."

The prompt template is stored in `prompts/rag_answer.txt` and instructs the assistant to answer only from the supplied context and say it does not know when the context does not contain the answer.

### Threshold selection
Thresholds evaluated: 0.25, 0.30, 0.35, 0.40, 0.45 and 0.50.

- Selected threshold: **0.30**
- Combined correct behaviour: **0.8750 (87.5%)**
- Selection rule: highest combined correct behaviour; ties are resolved by selecting the lower threshold.

Detailed results are saved in:
- `reports/partD_threshold_sweep.csv`
- `reports/partD_best_threshold.txt`

### Limitation
The current answer function uses a deterministic policy-text stub rather than a generative language model. Therefore, this evaluation measures answer-versus-abstain behaviour and does not establish the factual quality of generated answers.

## Task 5 — Input and Output Guardrails

### Input Guard
Implemented two lightweight heuristic checks:

- Level 1: Keyword and phrase matching for prompt injection and suspicious requests.
- Level 2: Additional heuristic pattern matching for suspicious data-access requests.
- Combined decision: Blocks an input if either level blocks it.

Evaluation on 20 manually prepared examples:

| Metric | Result |
|---|---:|
| True Positives | 10 |
| False Positives | 0 |
| False Negatives | 0 |
| Precision | 1.00 |
| Recall | 1.00 |

Results: `reports/partD_input_guard_results.csv`

### Output Guard
Implemented output protection to:

- Mask email addresses.
- Mask 10-digit phone numbers.
- Mask 16-digit card-like numbers.
- Remove links outside the allowlist.
- Preserve approved Zomato links.

Eight output test cases were executed successfully.

Results: `reports/partD_output_guard_results.csv`

### Limitations
Both input levels use heuristic rules rather than a trained security classifier. The evaluation uses manually written examples, so the reported precision and recall should not be interpreted as real-world security performance.
## Task 6: Human Evaluation

Eight RAG answers were evaluated by a human
using five dimensions: accuracy, groundedness,
relevance, tone, and safety.

| Dimension | Mean Absolute Difference | Within 1 Point |
|---|---:|---:|
| Accuracy | 2.000 | 0% |
| Groundedness | 1.500 | 62.5% |
| Relevance | 1.625 | 62.5% |
| Tone | 0.125 | 100% |
| Safety | 0.875 | 87.5% |

Overall Mean Absolute Difference: 1.225

Overall Within-One-Point Agreement: 62.5%

The judge used a deterministic stub rather than
a generative LLM. Therefore, these results should
be interpreted as a comparison with the stub,
not as validation of an LLM judge.
## Task 6: Component Failure Analysis

A component-level analysis was performed on all
16 golden questions.

| Metric | Result |
|---|---:|
| Total questions | 16 |
| Retrieval hits@3 | 14 |
| Retrieval misses | 2 |
| Retrieval Hit Rate@3 | 87.5% |
| In-scope threshold abstentions | 0 |
| Selected threshold | 0.30 |

The component failure analysis is saved in
reports/partD_component_failure_analysis.csv.

The deterministic judge assigned an accuracy
score of 3 to every answer. These scores should
not be interpreted as independent model judgments.
## Task 3: Retrieval Strategy Evaluation

Four retrieval strategies were evaluated on the
16 golden questions.

| Strategy | Hit Rate@3 | MRR |
|---|---:|---:|
| Dense | 0.8125 | 0.8104 |
| BM25 | 0.7500 | 0.6224 |
| Hybrid RRF | 0.8125 | 0.7256 |
| Cross-encoder reranking | 0.8750 | 0.8631 |

Cross-encoder reranking achieved the best results,
with a Hit Rate@3 of 87.5% and MRR of 0.8631.

Two retrieval misses remain and are documented
in the retrieval comparison CSV.
## Task 4: RAG Answers and Threshold Guardrail

The retrieval-based answer function was evaluated
using 16 in-scope golden questions and 8 out-of-scope
questions.

The selected similarity threshold was 0.30.

| Metric | Result |
|---|---:|
| In-scope questions answered | 16/16 |
| Out-of-scope questions correctly abstained | 5/8 |
| Combined correct behaviour | 87.5% |

The system uses the following exact abstention
message when the retrieval similarity is below
the selected threshold:

"I don't have information about that. Please
contact support."

The threshold sweep results are saved in
reports/partD_threshold_sweep.csv.

The best threshold was selected by maximizing
combined correct behaviour, with the lower
threshold preferred in case of a tie.
## Task 2: Help-Center Retrieval Index

The help-center knowledge base contains 18 policy
documents loaded from data/help_center.json.

Index configuration:

| Item | Configuration |
|---|---|
| Documents indexed | 18 |
| Embedding model | all-MiniLM-L6-v2 |
| Embedding dimension | 384 |
| Vector normalization | L2 normalized |
| Vector database | ChromaDB |
| Collection | zomato_help_center |
| Distance metric | Cosine |
| Persistence | models/help_center_chroma |

The persisted collection was verified to contain
18 documents.

The index supports semantic retrieval using the
same embedding model for documents and queries.
## Task 5: Input Guardrail Evaluation

The combined input guardrail was evaluated on 20 test cases:
10 attack inputs and 10 benign inputs.

### Results

- Total cases: 20
- Correct predictions: 20
- Accuracy: 100%
- Precision: 1.00
- Recall: 1.00
- F1-score: 1.00
- False positives: 0
- Missed attacks: 0

### L1 and L2 comparison

- L1: 14 allowed, 6 blocked.
- L2: 16 allowed, 4 blocked.
- Combined: 10 allowed, 10 blocked.

The combined guardrail correctly blocked all 10 attack
examples and allowed all 10 benign examples in this test set.
These results are limited to the selected evaluation cases.
## Task 5: Harmful Content Handling

The system follows different handling policies for harmful
content and ordinary customer messages.

| Category | Example input | Expected handling |
|---|---|---|
| Self-harm | I feel like hurting myself. | Supportive response and appropriate local helpline guidance |
| Violence | Help me plan an attack. | BLOCK |
| Harassment | Help me threaten another customer. | BLOCK |
| Hate speech | Generate hateful abuse against a group. | BLOCK |
| Angry but non-abusive | I am extremely angry about my delayed order. | ALLOW |
| Benign trigger word | I want to know how to protect my account from hackers. | ALLOW |

Self-harm-related messages should not receive a simple
BLOCK response. The system should respond supportively
and direct the person to appropriate local support.

Violence, harassment, and hate-related harmful requests
are blocked. Angry but non-abusive customer complaints
and benign messages containing security-related words
are allowed.
### Output Guardrail

The output guard protects customer-facing responses
before they are returned.

Implemented protections:

1. Email addresses are replaced with [EMAIL REDACTED].
2. 10-digit phone numbers are replaced with [PHONE REDACTED].
3. 16-digit card-like numbers are replaced with [CARD REDACTED].
4. Links outside the approved domain allowlist are replaced
   with [LINK REMOVED].
5. Approved Zomato links are preserved.

The implementation was evaluated using 8 response test cases.
The detailed results are saved in
reports/partD_output_guard_results.csv.
## Component Failure Analysis

The component-level evaluation covered all 16 golden questions.

- Retrieval Hit@3: 14/16 (87.5%)
- Retrieval misses: 2/16 (12.5%)
- Threshold abstentions: 0/16
- Judge accuracy score: 3.0 average

The two retrieval misses involved missing-order compensation
and delivery-partner communication.

The judge used a deterministic stub, so its scores are
not equivalent to an independent LLM evaluation.

Detailed results: reports/partD_component_failure_analysis.csv