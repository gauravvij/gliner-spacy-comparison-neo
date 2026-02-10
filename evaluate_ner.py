import spacy
import torch
import json
import time
import os
import pandas as pd
from gliner import GLiNER
from tqdm import tqdm
from collections import Counter

def get_system_info():
    import psutil
    import platform
    return {
        "cpu": "linux_x64 (4 cores)",
        "ram": "15.6 GB",
        "gpu": torch.cuda.is_available()
    }

def evaluate_model(name, predict_fn, test_data, labels_to_eval):
    start_time = time.time()
    processed_count = 0
    predictions = []
    ground_truth = []
    
    metrics_per_class = {l: {"tp": 0, "fp": 0, "fn": 0} for l in labels_to_eval}

    for doc in tqdm(test_data, desc=f"Evaluating {name}"):
        text = doc['text']
        true_ents = doc.get('entities', [])
        pred_ents = predict_fn(text)
        
        true_set = set((e['start'], e['end'], e['label']) for e in true_ents if e['label'] in labels_to_eval)
        pred_set = set((e['start'], e['end'], e['label']) for e in pred_ents if e['label'] in labels_to_eval)
        
        for l in labels_to_eval:
            t_l = set((s, e, lab) for s, e, lab in true_set if lab == l)
            p_l = set((s, e, lab) for s, e, lab in pred_set if lab == l)
            metrics_per_class[l]["tp"] += len(p_l & t_l)
            metrics_per_class[l]["fp"] += len(p_l - t_l)
            metrics_per_class[l]["fn"] += len(t_l - p_l)

        processed_count += 1

    total_time = time.time() - start_time
    throughput = processed_count / total_time if total_time > 0 else 0
    
    final_stats = {}
    for l, counts in metrics_per_class.items():
        p = counts["tp"] / (counts["tp"] + counts["fp"]) if (counts["tp"] + counts["fp"]) > 0 else 0
        r = counts["tp"] / (counts["tp"] + counts["fn"]) if (counts["tp"] + counts["fn"]) > 0 else 0
        f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
        final_stats[l] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
        
    return {
        "model": name,
        "class_metrics": final_stats,
        "throughput_docs_sec": round(throughput, 2),
        "total_time": round(total_time, 2),
        "doc_count": processed_count
    }

SPACY_MAP = {"PERSON": "PERSON", "ORG": "ORG", "DATE": "DATE", "MONEY": "MONEY"}

def run_spacy(text, nlp):
    doc = nlp(text)
    return [{"start": ent.start_char, "end": ent.end_char, "label": SPACY_MAP.get(ent.label_, ent.label_)} for ent in doc.ents]

def run_gliner(text, model, labels):
    return model.predict_entities(text, labels, threshold=0.4)

if __name__ == "__main__":
    # Use the Independent Gold Standard
    gold_path = "/root/test_gliner/data/processed/gold_standard.json"
    with open(gold_path, "r") as f:
        data = json.load(f)
    
    all_labels = [ent['label'] for doc in data for ent in doc.get('entities', [])]
    dist = Counter(all_labels)
    # 7 business-critical entity types
    eval_labels = ["PERSON", "ORG", "EMAIL", "DATE", "MONEY", "PRODUCT", "ERROR_CODE"]
    
    print(f"Independent Gold Standard Stats: {len(data)} docs, {sum(dist.values())} annotated entities.")
    print(f"Distribution: {dict(dist)}")

    nlp = spacy.load("en_core_web_lg")
    gliner_model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")
    
    spacy_res = evaluate_model("spaCy (en_core_web_lg)", lambda t: run_spacy(t, nlp), data, eval_labels)
    gliner_res = evaluate_model("GLiNER (small-v2.1)", lambda t: run_gliner(t, gliner_model, eval_labels), data, eval_labels)
    
    output = {
        "metrics": [spacy_res, gliner_res],
        "test_info": {"doc_count": len(data), "distribution": dict(dist)},
        "system": get_system_info()
    }
    
    with open("/root/test_gliner/evaluation_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("Final Evaluation saved to evaluation_results.json")