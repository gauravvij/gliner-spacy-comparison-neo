import pandas as pd
import re
import os

def parse_enron_message(raw_message):
    """Simple parser to extract the body of an Enron email."""
    lines = raw_message.split('\n')
    body = []
    header_end = False
    for line in lines:
        if not header_end:
            if line == '':
                header_end = True
            continue
        body.append(line)
    return '\n'.join(body).strip()

def preprocess():
    input_path = '/root/test_gliner/data/raw/emails.csv'
    output_path = '/root/test_gliner/data/processed/sampled_emails.csv'
    
    print(f"Loading dataset from {input_path}...")
    # Load a sample to stay within memory and CPU limits
    df = pd.read_csv(input_path)
    print(f"Total emails: {len(df)}")
    
    # Sample 3000 emails
    df_sample = df.sample(n=3000, random_state=42).copy()
    
    print("Parsing email bodies...")
    df_sample['content'] = df_sample['message'].apply(parse_enron_message)
    
    # Remove duplicates or very short messages which aren't useful for NER
    df_sample = df_sample[df_sample['content'].str.len() > 50]
    
    # Save processed data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_sample[['file', 'content']].to_csv(output_path, index=False)
    print(f"Saved {len(df_sample)} processed emails to {output_path}")

if __name__ == "__main__":
    preprocess()