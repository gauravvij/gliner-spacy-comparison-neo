import spacy
import time
import random
from spacy.training.example import Example
from gliner import GLiNER

def test_gliner_evolution():
    print("Testing GLiNER Schema Evolution...")
    start = time.time()
    model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")
    # Adding PRODUCT is just adding it to the list
    labels = ["PERSON", "ORG", "PRODUCT"]
    text = "The new iPhone 15 was released by Apple."
    entities = model.predict_entities(text, labels)
    end = time.time()
    print(f"GLiNER entities: {entities}")
    return end - start

def test_spacy_evolution():
    print("Testing spaCy Schema Evolution (Fine-tuning)...")
    start = time.time()
    nlp = spacy.load("en_core_web_lg")
    
    # Simple training data for PRODUCT
    train_data = [
        ("Buy the new iPhone 15 today.", {"entities": [(12, 21, "PRODUCT")]}),
        ("Check out the Galaxy S23 Ultra.", {"entities": [(14, 30, "PRODUCT")]}),
        ("The MacBook Air is on sale.", {"entities": [(4, 15, "PRODUCT")]}),
    ] * 10 # 30 examples
    
    # Disable other pipes to train NER
    other_pipes = [pipe for pipe in nlp.pipe_names if pipe != "ner"]
    with nlp.disable_pipes(*other_pipes):
        optimizer = nlp.resume_training()
        for i in range(10):
            random.shuffle(train_data)
            for text, annotations in train_data:
                doc = nlp.make_doc(text)
                example = Example.from_dict(doc, annotations)
                nlp.update([example], drop=0.5, sgd=optimizer)
    
    end = time.time()
    text = "The new iPhone 15 was released by Apple."
    doc = nlp(text)
    print(f"spaCy entities: {[(ent.text, ent.label_) for ent in doc.ents]}")
    return end - start

if __name__ == "__main__":
    gliner_time = test_gliner_evolution()
    spacy_time = test_spacy_evolution()
    print(f"\nTime to Add 'PRODUCT':")
    print(f"GLiNER: {gliner_time:.2f}s (Zero-shot)")
    print(f"spaCy:  {spacy_time:.2f}s (Fine-tuning)")