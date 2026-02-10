import json
import spacy
from gliner import GLiNER

def analyze_errors(gold_path, n_examples=10):
    with open(gold_path, 'r') as f:
        gold_data = json.load(f)
    
    nlp = spacy.load("en_core_web_lg")
    gliner_model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")
    labels = ["PERSON", "ORG", "EMAIL", "DATE", "MONEY"]
    
    analysis_results = []
    
    for i in range(min(n_examples, len(gold_data))):
        doc = gold_data[i]
        text = doc['text']
        gold_ents = doc['entities']
        
        # Predictions
        spacy_ents = [{"start": e.start_char, "end": e.end_char, "label": e.label_, "text": e.text} 
                      for e in nlp(text).ents if e.label_ in ["PERSON", "ORG", "DATE", "MONEY"]]
        gliner_ents = gliner_model.predict_entities(text, labels, threshold=0.4)
        
        analysis_results.append({
            "id": doc['id'],
            "text_preview": text[:200].replace('\n', ' '),
            "gold": gold_ents[:5],
            "spacy_errors": [e for e in spacy_ents if e not in gold_ents][:3],
            "gliner_errors": [e for e in gliner_ents if e not in gold_ents][:3]
        })
        
    with open("/root/test_gliner/detailed_error_analysis.json", "w") as f:
        json.dump(analysis_results, f, indent=2)
    print(f"Error analysis for {n_examples} examples saved.")

if __name__ == "__main__":
    analyze_errors("/root/test_gliner/data/processed/gold_standard.json")