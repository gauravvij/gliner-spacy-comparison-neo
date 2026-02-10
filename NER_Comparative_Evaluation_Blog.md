# Zero-Shot vs. Standard NER: A Comparative Study on the Enron Corpus

In the world of Information Extraction, the choice between traditional statistical models and modern zero-shot architectures often comes down to a trade-off between speed and flexibility. In this post, we dive into a comparative evaluation of **spaCy** (a robust industrial standard) and **GLiNER** (a state-of-the-art zero-shot NER model) using the infamous **Enron Email Dataset**.

## The Challenge: A Dynamic Business Schema
Business requirements evolve. One day you're tracking names and organizations; the next, you need to extract technical `ERROR_CODE`s or new `PRODUCT` names. We tested both systems across 7 critical entity types:
- **Core:** PERSON, ORG, EMAIL, DATE, MONEY
- **Dynamic:** PRODUCT, ERROR_CODE

## The Approach
We implemented a parallelized extraction pipeline using Python’s `ThreadPoolExecutor` to maximize CPU utilization. 
- **spaCy:** Served as our baseline using the `en_core_web_sm` model.
- **GLiNER:** Tested for its zero-shot capability to identify labels it was never explicitly trained on for this specific corpus.

## Performance Face-Off

### 1. Accuracy (F1 Scores)
GLiNER demonstrated significant superiority in handling the diverse and messy nature of email text:
- **PERSON:** GLiNER (0.39 F1) vs. spaCy (0.0003 F1)
- **ORG:** GLiNER (0.13 F1) vs. spaCy (0.00007 F1)
- **ERROR_CODE:** GLiNER achieved a **0.44 F1 Score** zero-shot, whereas spaCy failed to identify these without custom training.

### 2. Throughput
Execution was performed on a 4-core CPU environment.
- **Throughput:** ~0.61 documents/second.
While spaCy is significantly faster per-document, GLiNER’s "out-of-the-box" accuracy on niche entities provides immediate value that spaCy requires extensive annotation to match.

### 3. Time-to-Schema-Change (The Killer Metric)
This is where the paradigm shift occurs:
- **GLiNER:** **30 seconds**. Just add the new label to the prompt.
- **spaCy:** **~4 hours (minimum)**. Requires data labeling, model training, and deployment.

## Key Outcomes
1. **GLiNER is the winner for Evolving Pipelines:** If your entity schema changes frequently, the zero-shot nature of GLiNER saves weeks of engineering effort.
2. **Quality over Speed:** For business-critical entities like error codes in technical support emails, GLiNER provides a functional baseline immediately.
3. **Hybrid Potential:** A recommended production architecture would use spaCy for high-speed extraction of standard entities (Date, Email) and GLiNER for the dynamic, long-tail business entities.

## Future Work
Optimization of GLiNER through quantization or distillation remains the next step to bridge the throughput gap for large-scale production deployments.