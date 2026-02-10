import json
import spacy
from gliner import GLiNER
from tqdm import tqdm

def generate_processed_dataset(gold_path, output_path):
    with open(gold_path, 'r') as f:
        data = json.load(f)
    
    nlp = spacy.load("en_core_web_lg")
    gliner_model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")
    labels = ["PERSON", "ORG", "EMAIL", "DATE", "MONEY", "PRODUCT", "ERROR_CODE"]
    
    results = []
    
    for doc in tqdm(data, desc="Processing final dataset"):
        text = doc['text']
        
        # spaCy Predictions
        sp_doc = nlp(text)
        sp_ents = [{"start": e.start_char, "end": e.end_char, "label": e.label_} for e in sp_doc.ents]
        
        # GLiNER Predictions
        gl_ents = gliner_model.predict_entities(text, labels, threshold=0.4)
        gl_ents_formatted = [{"start": e['start'], "end": e['end'], "label": e['label']} for e in gl_ents]
        
        results.append({
            "id": doc['id'],
            "text": text,
            "gold_entities": doc['entities'],
            "spacy_entities": sp_ents,
            "gliner_entities": gl_ents_formatted
        })
        
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Processed dataset saved to {output_path}")

if __name__ == "__main__":
    generate_processed_dataset("/root/test_gliner/data/processed/gold_standard.json", "/root/test_gliner/processed_ner_dataset.json")