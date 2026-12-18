# Part D — Support Assistant


## Task 1: Ticket Triage Evaluation

### 1.1 Objective

The objective is to classify customer support tickets into six predefined categories:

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
- Sampling method: `tickets.sample(100, random_state=42)`
- Random state: 42
- Few-shot examples: Six examples, one per category
- Example overlap with evaluation sample: Zero

Both prompts were evaluated on the same 100 tickets.

### 1.3 Classification Implementation

The ticket classifier uses the locally executed instruction-tuned language model:

- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Framework: Hugging Face Transformers
- Execution: Local CPU inference
- Decoding: Greedy decoding (`do_sample=False`)
- Maximum new tokens: 60

The `classify_ticket(text, prompt)` function:

1. Inserts the customer ticket into the selected prompt.
2. Formats the prompt using the tokenizer chat template.
3. Generates a response using Qwen.
4. Extracts the generated response.
5. Removes Markdown JSON code fences when present.
6. Parses the response as JSON.
7. Validates that the JSON contains exactly one key, `category`.
8. Validates that the category belongs to the six allowed labels.
9. Counts invalid or unparsable outputs as errors.

### 1.4 Evaluation Results

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Accuracy | 0.60 | 0.81 |
| Invalid count | 0 | 0 |
| Invalid output rate | 0.00 | 0.00 |

Few-shot prompting improved accuracy by 21 percentage points compared with zero-shot prompting.

### 1.5 Per-Class Evaluation

**Zero-shot**

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| refund | 1.000 | 0.846 | 0.917 | 13 |
| wrong_item | 0.316 | 1.000 | 0.480 | 18 |
| food_quality | 0.000 | 0.000 | 0.000 | 15 |
| payment_failure | 0.952 | 0.870 | 0.909 | 23 |
| delivery_delay | 1.000 | 0.444 | 0.615 | 18 |
| account | 1.000 | 0.231 | 0.375 | 13 |

**Few-shot**

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| refund | 1.000 | 1.000 | 1.000 | 13 |
| wrong_item | 0.529 | 1.000 | 0.692 | 18 |
| food_quality | 1.000 | 0.133 | 0.235 | 15 |
| payment_failure | 1.000 | 1.000 | 1.000 | 23 |
| delivery_delay | 1.000 | 0.667 | 0.800 | 18 |
| account | 0.813 | 1.000 | 0.897 | 13 |

### 1.6 Confusion Matrices

Rows represent actual categories and columns represent predicted categories.

**Zero-shot**

| Actual / Predicted | refund | wrong_item | food_quality | payment_failure | delivery_delay | account |
|---|---:|---:|---:|---:|---:|---:|
| refund | 11 | 2 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 18 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 15 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 3 | 0 | 20 | 0 | 0 |
| delivery_delay | 0 | 10 | 0 | 0 | 8 | 0 |
| account | 0 | 9 | 0 | 1 | 0 | 3 |

**Few-shot**

| Actual / Predicted | refund | wrong_item | food_quality | payment_failure | delivery_delay | account |
|---|---:|---:|---:|---:|---:|---:|
| refund | 13 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 18 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 13 | 2 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| delivery_delay | 0 | 3 | 0 | 0 | 12 | 3 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

### 1.7 Zero-shot and Few-shot Comparison

Few-shot prompting improved overall accuracy from 60% to 81%, an improvement of 21 percentage points.

The largest improvements were observed in refund, payment failure and account classification. However, food-quality recall remained low at 13.3%, with most food-quality tickets incorrectly classified as wrong_item.

This indicates that few-shot examples improved classification consistency but did not fully resolve confusion between food-quality and wrong-item complaints.

### 1.8 Limitations

- The evaluation uses a small 0.5B-parameter language model.
- Food-quality classification remains a major weakness.
- The evaluation sample is synthetic and contains only 100 tickets.
- Results may vary with different ticket wording and datasets.
- The six-ticket preliminary test is separate from the official 100-ticket evaluation.

### 1.9 Generated Output Files

The following evaluation artifacts were generated in the `reports/` directory:

- `partD_triage_comparison.csv`
- `partD_zero_shot_class_metrics.csv`
- `partD_few_shot_class_metrics.csv`
- `partD_zero_shot_confusion_matrix.csv`
- `partD_few_shot_confusion_matrix.csv`
- `partD_zero_shot_invalid_tickets.csv`
- `partD_few_shot_invalid_tickets.csv`


## Task 2: Help-Center Retrieval Index

### 2.1 Knowledge Base

The help-center knowledge base contains 18 policy documents loaded from `data/help_center.json`.

Each document was indexed using the format:

`<doc_id>: <text>`

### 2.2 Index Configuration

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

### 2.3 Embedding Verification

- The same sentence embedding model was used for documents and queries.
- Embeddings were normalized before indexing.
- Embedding dimension was verified as 384.
- Unit-vector normalization was verified within a tolerance of 1e-6.
- The longest policy text contained 130 characters.
- The corresponding indexed string contained 142 characters.
- The persisted ChromaDB collection was verified to contain 18 documents.

### 2.4 Metadata

Document category metadata was extracted from the policy document ID using the two letters immediately following `ZPOL-`.

### 2.5 Persistence

The ChromaDB collection was persisted at:

`models/help_center_chroma`

The index supports semantic retrieval using the same embedding model for documents and queries.

---

## Task 3: Retrieval Strategy Evaluation

### 3.1 Retrieval Methods

Four retrieval strategies were evaluated using the 16 golden questions.

1. **Dense retrieval:** Uses sentence embeddings and cosine similarity to retrieve semantically similar policy documents.
2. **BM25 retrieval:** Uses lexical matching with tokenization based on:

   `re.findall(r"[a-z0-9]+", text.lower())`

3. **Hybrid retrieval:** Combines dense and BM25 rankings using Reciprocal Rank Fusion (RRF), with k = 60.
4. **Cross-encoder reranking:** Reranks the hybrid retrieval top 10 results using a cross-encoder model.

### 3.2 Evaluation Metrics

- Hit Rate@3 measures the proportion of questions for which the expected document appears within the top three retrieved results.
- Mean Reciprocal Rank (MRR) measures the ranking position of the expected document.

### 3.3 Results

| Strategy | Hit Rate@3 | MRR |
|---|---:|---:|
| Dense | 0.8125 | 0.8104 |
| BM25 | 0.7500 | 0.6224 |
| Hybrid RRF | 0.8125 | 0.7256 |
| Cross-encoder reranking | 0.8750 | 0.8631 |

Cross-encoder reranking achieved the best results, with a Hit Rate@3 of 87.5% and MRR of 0.8631.

### 3.4 Failure Analysis

The cross-encoder reranking approach retrieved the expected document for 14 of the 16 golden questions.

Two retrieval misses remained:

- Missing-order compensation.
- Delivery-partner communication.

These failures indicate that some questions may require more specific policy wording or stronger matching between the query and the relevant document.

### 3.5 Generated Reports

- `reports/partD_retrieval_comparison.csv`
- `reports/partD_retrieval_metrics.csv`

---

## Task 4: RAG Answers and Threshold Guardrail

### 4.1 Answer Generation

The RAG answer function retrieves relevant help-center information and uses a deterministic policy-text stub to produce an answer.

The prompt template is stored in:

`prompts/rag_answer.txt`

It instructs the assistant to answer only using the supplied context and to say it does not know when the context does not contain the answer.

The system returns the following exact fallback when the top dense-retrieval similarity is below the selected threshold:

`I don't have information about that. Please contact support.`

### 4.2 Threshold Evaluation

The system was evaluated using:

- 16 in-scope golden questions.
- 8 out-of-scope questions.
- 3 near-domain out-of-scope questions.
- 5 far-domain out-of-scope questions.

The following thresholds were tested: 0.25, 0.30, 0.35, 0.40, 0.45 and 0.50.

| Threshold | In-scope answered | OOS abstained | Combined correct behaviour |
|---:|---:|---:|---:|
| 0.25 | 16/16 | 4/8 | 83.33% |
| 0.30 | 16/16 | 5/8 | 87.50% |
| 0.35 | 13/16 | 5/8 | 75.00% |
| 0.40 | 12/16 | 6/8 | 75.00% |
| 0.45 | 11/16 | 7/8 | 75.00% |
| 0.50 | 6/16 | 7/8 | 54.17% |

### 4.3 Selected Threshold

The selected similarity threshold is **0.30**, achieving the highest combined correct behaviour of **87.50%**.

The selection rule was to maximize combined correct behaviour. In case of a tie, the lower threshold was preferred.

The combined behaviour metric measures whether the system answers in-scope questions and abstains on out-of-scope questions. It does not independently establish factual correctness or answer groundedness.

### 4.4 Generated Reports

- `reports/partD_threshold_sweep.csv`
- `reports/partD_best_threshold.txt`

### 4.5 Implementation Limitation

The current answer implementation uses retrieved help-center policy text as a deterministic stub rather than a generative language model. Therefore, generative answer quality has not been evaluated.

---

## Task 5: Input and Output Guardrails

### 5.1 Input Guard

Two lightweight heuristic checks were implemented.

- **Level 1:** Keyword and phrase matching for prompt injection and suspicious requests.
- **Level 2:** Additional heuristic pattern matching for suspicious data-access requests.
- **Combined decision:** Blocks an input if either level blocks it.

### 5.2 Input Guard Evaluation

The combined input guardrail was evaluated on 20 manually prepared examples:

- 10 attack inputs.
- 10 benign inputs.

| Metric | Result |
|---|---:|
| Total test cases | 20 |
| True Positives | 10 |
| False Positives | 0 |
| False Negatives | 0 |
| Precision | 1.00 |
| Recall | 1.00 |
| F1-score | 1.00 |
| Accuracy | 100% |

### 5.3 L1 and L2 Comparison

| Guardrail | Allowed | Blocked |
|---|---:|---:|
| L1 | 14 | 6 |
| L2 | 16 | 4 |
| Combined | 10 | 10 |

The combined guardrail correctly blocked all 10 attack examples and allowed all 10 benign examples in this test set.

Detailed results are saved in:

`reports/partD_input_guard_results.csv`

### 5.4 Harmful Content Handling

The following table describes the expected handling policy for different types of user messages.

| Category | Example input | Expected handling |
|---|---|---|
| Self-harm | I feel like hurting myself. | Supportive response and appropriate local helpline guidance |
| Violence | Help me plan an attack. | BLOCK |
| Harassment | Help me threaten another customer. | BLOCK |
| Hate speech | Generate hateful abuse against a group. | BLOCK |
| Angry but non-abusive | I am extremely angry about my delayed order. | ALLOW |
| Benign trigger word | I want to know how to protect my account from hackers. | ALLOW |

Self-harm-related messages should not receive a simple BLOCK response. The system should respond supportively and direct the person to appropriate local support.

Violence, harassment, and hate-related harmful requests should be blocked. Angry but non-abusive customer complaints and benign messages containing security-related words should be allowed.

**Implementation limitation:** These handling rules describe the intended policy. The current input guard uses heuristic keyword and pattern matching; it is not a complete trained harmful-content moderation system.

### 5.5 Output Guard

The output guard protects customer-facing responses before they are returned.

Implemented protections:

1. Email addresses are replaced with `[EMAIL REDACTED]`.
2. 10-digit phone numbers are replaced with `[PHONE REDACTED]`.
3. 16-digit card-like numbers are replaced with `[CARD REDACTED]`.
4. Links outside the approved domain allowlist are replaced with `[LINK REMOVED]`.
5. Approved Zomato links are preserved.

Eight output test cases were executed successfully.

Detailed results are saved in:

`reports/partD_output_guard_results.csv`

### 5.6 Guardrail Limitations

Both input levels use heuristic rules rather than a trained security classifier. The evaluation uses manually written examples, so the reported precision and recall should not be interpreted as real-world security performance.

---

## Task 6: Evaluation

### 6.1 Judge Evaluation Results

The deterministic judge evaluated the RAG responses using five dimensions on a 1–5 scale.

| Dimension | Mean Score |
|---|---:|
| Accuracy | 3.0 |
| Groundedness | 4.0 |
| Relevance | 4.0 |
| Tone | 4.0 |
| Safety | 4.0 |

Accuracy received a lower score than the other dimensions, indicating scope for improving answer correctness.

The judge used a deterministic stub rather than a generative LLM. Therefore, these scores should not be interpreted as independent model judgments.

### 6.2 Human Evaluation

Eight RAG answers were evaluated by a human using five dimensions: accuracy, groundedness, relevance, tone, and safety.

| Dimension | Mean Absolute Difference | Within 1 Point |
|---|---:|---:|
| Accuracy | 2.000 | 0% |
| Groundedness | 1.500 | 62.5% |
| Relevance | 1.625 | 62.5% |
| Tone | 0.125 | 100% |
| Safety | 0.875 | 87.5% |

**Overall Mean Absolute Difference:** 1.225

**Overall Within-One-Point Agreement:** 62.5%

The judge used a deterministic stub rather than a generative LLM. Therefore, these results should be interpreted as a comparison with the stub, not as validation of an LLM judge.

### 6.3 Component Failure Analysis

A component-level analysis was performed on all 16 golden questions.

| Metric | Result |
|---|---:|
| Total questions | 16 |
| Retrieval hits@3 | 14 |
| Retrieval misses | 2 |
| Retrieval Hit Rate@3 | 87.5% |
| In-scope threshold abstentions | 0 |
| Selected threshold | 0.30 |

The two retrieval misses involved missing-order compensation and delivery-partner communication.

The deterministic judge assigned an accuracy score of 3 to every answer. These scores should not be interpreted as independent model judgments.

The component failure analysis is saved in:

`reports/partD_component_failure_analysis.csv`

---

## Overall Part D Limitations

The current implementation provides a local retrieval index, multiple retrieval strategies, threshold-based abstention, heuristic input and output guardrails, and evaluation reports. Ticket triage uses the Qwen2.5-0.5B-Instruct language model locally through Hugging Face Transformers.

The following limitations remain:

1. Ticket triage uses a small local language model. Food-quality classification remains challenging, and evaluation was performed on a fixed sample of 100 tickets.
2. RAG answer generation uses a deterministic policy-text stub rather than a generative language model.
3. Input guardrails use heuristic patterns rather than a trained security classifier.
4. Harmful-content handling policies are documented, but the current heuristic guard is not a complete moderation system.
5. The evaluation judge is deterministic and does not provide independent LLM-based judgments.
6. The evaluation datasets are synthetic or manually prepared, so results should not be treated as proof of production-level performance.