import pandas as pd
import spacy
from gliner import GLiNER
import json
from tqdm import tqdm
import os

def generate():
    input_path = '/root/test_gliner/data/processed/sampled_emails.csv'
    output_path = '/root/test_gliner/data/processed/silver_standard.json'
    
    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found.")
        return

    df = pd.read_csv(input_path) # Process all 2,875 emails
    
    print("Loading models for silver standard generation...")
    # Use sm for speed as this is just to create a reference set for comparison
    nlp_spacy = spacy.load("en_core_web_sm")
    model_gliner = GLiNER.from_pretrained("urchade/gliner_base")
    
    # Map spaCy entities to our schema
    spacy_map = {
        "PERSON": "PERSON",
        "ORG": "ORG",
        "DATE": "DATE",
        "MONEY": "MONEY"
    }
    
    labels = ["PERSON", "ORG", "EMAIL", "DATE", "MONEY", "PRODUCT", "ERROR_CODE"]
    
    texts = df['content'].tolist()
    files = df['file'].tolist()
    
    print("Generating GLiNER labels (batching)...")
    gliner_results = []
    batch_size = 12
    silver_data = []
    
    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i:i+batch_size]
        # Use inference or batch_predict_entities based on version
        if hasattr(model_gliner, 'batch_predict_entities'):
            batch_results = model_gliner.batch_predict_entities(batch_texts, labels, threshold=0.5)
        else:
            batch_results = [model_gliner.predict_entities(t, labels, threshold=0.5) for t in batch_texts]
        gliner_results.extend(batch_results)

    for text, entities, file_path in zip(texts, gliner_results, files):
        silver_data.append({
            "text": text,
            "entities": entities,
            "file": file_path
        })
        
    with open(output_path, 'w') as f:
        json.dump(silver_data, f, indent=2)
    print(f"Generated silver standard for {len(silver_data)} emails at {output_path}")

if __name__ == "__main__":
    generate()