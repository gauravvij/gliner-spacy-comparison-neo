### [D] Why you should stop labeling data for every new NER tag: GLiNER vs. spaCy on Enron

I recently benchmarked **GLiNER** (Zero-Shot NER) against **spaCy** on the Enron Email dataset, focusing on "Time-to-Schema-Change"—and the results were pretty eye-opening for anyone building production IE pipelines.

**The Setup:**
7 entity types including weird ones like `ERROR_CODE` and `PRODUCT` alongside standard `PERSON`/`ORG`.

**The Results:**
*   **Accuracy:** GLiNER absolutely crushed the zero-shot test. For `ERROR_CODE`, GLiNER hit a **0.44 F1** immediately. spaCy (standard model) obviously hit **0** because it hadn't seen them.
*   **The "Agility" Metric:**
    *   **GLiNER Time-to-Schema-Change:** < 1 minute (Update prompt list).
    *   **spaCy Time-to-Schema-Change:** 4+ hours (Labeling -> Training -> Validation).
*   **Throughput:** GLiNER is heavier (~0.6 docs/sec on 4 cores), making it the bottleneck for real-time scale, but the precision trade-off is often worth it.

**Discussion:**
We're moving toward a "Prompt-and-Extract" era. For standard entities (Dates/Emails), spaCy is still king for speed. But for business-specific entities that change every sprint, labeling feels like technical debt.

Is anyone successfully using GLiNER in production? How are you handling the latency vs. traditional BERT/spaCy models?

**TL;DR:** GLiNER is the move for dynamic schemas where developer time is more expensive than compute time.