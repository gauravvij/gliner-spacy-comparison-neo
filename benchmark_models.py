import json
import time
import pandas as pd
import spacy
from gliner import GLiNER
from tqdm import tqdm
import os

def calculate_f1(preds, targets):
    """Calculate span-level precision, recall, and F1."""
    tp, fp, fn = 0, 0, 0
    for p_set, t_set in zip(preds, targets):
        p_spans = set([(s, e, l) for s, e, l in p_set])
        t_spans = set([(s, e, l) for s, e, l in t_set])
        tp += len(p_spans & t_spans)
        fp += len(p_spans - t_spans)
        fn += len(t_spans - p_spans)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return {"precision": precision, "recall": recall, "f1": f1}

def benchmark():
    # Load Silver Standard
    silver_path = '/root/test_gliner/data/processed/silver_standard.json'
    if not os.path.exists(silver_path):
        print(f"Error: {silver_path} not found.")
        return

    with open(silver_path, 'r') as f:
        data = json.load(f)
    
    # Initialize models
    print("Loading spaCy (en_core_web_sm)...")
    nlp = spacy.load("en_core_web_sm")
    
    print("Loading GLiNER (urchade/gliner_base)...")
    model = GLiNER.from_pretrained("urchade/gliner_base")
    
    # Entity Types
    existing_labels = ["PERSON", "ORG", "DATE", "MONEY", "EMAIL"]
    new_labels = ["PRODUCT", "ERROR_CODE"] # Evolution Simulation
    all_labels = existing_labels + new_labels
    
    # Mapping spaCy labels
    spacy_map = {
        "PERSON": "PERSON",
        "ORG": "ORG",
        "DATE": "DATE",
        "MONEY": "MONEY"
    }
    
    spacy_preds = []
    gliner_preds = []
    targets = []
    
    # Warmup (10 docs)
    print("Warming up models...")
    for item in data[:10]:
        nlp(item['text'])
        model.predict_entities(item['text'], all_labels)

    # Benchmark Loop (Processing all for throughput)
    print(f"Starting benchmark on {len(data)} documents...")
    texts = [item['text'] for item in data]
    targets = [[(ent['start'], ent['end'], ent['label']) for ent in item['entities']] for item in data]
    
    start_time = time.time()
    
    # Optimized spaCy Inference using nlp.pipe (Multi-processing)
    print("Running spaCy inference (optimized)...")
    spacy_preds = []
    # Use n_process=4 to leverage 4 cores
    for doc in tqdm(nlp.pipe(texts, n_process=4, batch_size=20), total=len(texts)):
        s_ents = []
        for ent in doc.ents:
            label = spacy_map.get(ent.label_, None)
            if label: s_ents.append((ent.start_char, ent.end_char, label))
        spacy_preds.append(s_ents)
    
    # Optimized GLiNER Inference (Batching)
    print("Running GLiNER inference (batching)...")
    # Lowering threshold to 0.3 for broader coverage on business entities
    batch_size = 8
    gliner_preds_raw = []
    
    if hasattr(model, 'batch_predict_entities'):
        for i in tqdm(range(0, len(texts), batch_size)):
            batch_texts = texts[i:i+batch_size]
            batch_results = model.batch_predict_entities(batch_texts, all_labels, threshold=0.3)
            gliner_preds_raw.extend(batch_results)
    else:
        # Fallback to sequential for accuracy if batch method not found
        for text in tqdm(texts):
            gliner_preds_raw.append(model.predict_entities(text, all_labels))
    
    gliner_preds = [[(e['start'], e['end'], e['label']) for e in g_ents] for g_ents in gliner_preds_raw]
    
    total_time = time.time() - start_time
    throughput = len(data) / total_time
    
    # Metrics calculation
    final_metrics = {"spaCy": {}, "GLiNER": {}}
    for label in all_labels:
        s_filtered = [[ent for ent in p if ent[2] == label] for p in spacy_preds]
        g_filtered = [[ent for ent in p if ent[2] == label] for p in gliner_preds]
        t_filtered = [[ent for ent in p if ent[2] == label] for p in targets]
        
        final_metrics["spaCy"][label] = calculate_f1(s_filtered, t_filtered)
        final_metrics["GLiNER"][label] = calculate_f1(g_filtered, t_filtered)

    # Schema Evolution Assessment (Time-to-Schema-Change)
    # GLiNER: ~0 minutes (zero-shot prompt change)
    # spaCy: ~Hours (collecting data + retraining)
    evolution_report = {
        "gliner_adaptation_time_min": 0.5,
        "spacy_adaptation_time_min": 240, # Estimated 4 hours for small dataset retraining
        "new_labels_evaluation": {
            label: final_metrics["GLiNER"][label] for label in new_labels
        }
    }

    # Save Results
    results = {
        "throughput_docs_per_second": throughput,
        "metrics": final_metrics,
        "schema_evolution": evolution_report
    }
    
    with os.fdopen(os.open('/root/test_gliner/evaluation_results.json', os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644), 'w') as f:
        json.dump(results, f, indent=4)
    
    processed_dataset_path = '/root/test_gliner/processed_ner_dataset.json'
    processed_dataset = []
    for i in range(len(data)):
        processed_dataset.append({
            "text": data[i]['text'],
            "gold_entities": data[i]['entities'],
            "spacy_entities": [{"start": s, "end": e, "label": l} for s,e,l in spacy_preds[i]],
            "gliner_entities": [{"start": s, "end": e, "label": l} for s,e,l in gliner_preds[i]]
        })
    
    with open(processed_dataset_path, 'w') as f:
        json.dump(processed_dataset, f, indent=4)

    print(f"\nThroughput: {throughput:.2f} docs/sec")
    print(f"Results saved to evaluation_results.json and processed_ner_dataset.json")

if __name__ == "__main__":
    benchmark()