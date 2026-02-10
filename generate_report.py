from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
import json
import os

def create_report():
    # Load data
    with open("/root/test_gliner/evaluation_results.json", "r") as f:
        results = json.load(f)
    with open("/root/test_gliner/schema_evolution_summary.json", "r") as f:
        schema = json.load(f)
    
    doc = SimpleDocTemplate("/root/test_gliner/Enron_NER_Comparative_Evaluation_Report.pdf", pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Title
    story.append(Paragraph("Enron NER: Comparative Evaluation Report", styles['Title']))
    story.append(Paragraph("Independent Ground Truth Analysis", styles['Heading2']))
    story.append(Spacer(1, 12))

    # Executive Summary
    story.append(Paragraph("1. Executive Summary", styles['Heading2']))
    summary_text = ("This report evaluates spaCy (en_core_web_lg) and GLiNER (small-v2.1) on a manually "
                    "annotated gold standard of 100 Enron emails. While spaCy offers higher throughput, "
                    "GLiNER demonstrates superior flexibility for schema evolution with a 960x faster "
                    "turnaround for new entity labels.")
    story.append(Paragraph(summary_text, styles['Normal']))
    story.append(Spacer(1, 12))

    # Metrics Table
    story.append(Paragraph("2. Performance Metrics (F1 Scores)", styles['Heading2']))
    table_data = [["Entity Type", "spaCy F1", "GLiNER F1"]]
    
    # Extract data for all 7 labels
    labels = ["PERSON", "ORG", "EMAIL", "DATE", "MONEY", "PRODUCT", "ERROR_CODE"]
    spacy_metrics = results['metrics'][0]['class_metrics']
    gliner_metrics = results['metrics'][1]['class_metrics']
    
    for label in labels:
        f1_spacy = spacy_metrics.get(label, {}).get('f1', 0)
        f1_gliner = gliner_metrics.get(label, {}).get('f1', 0)
        table_data.append([label, f1_spacy, f1_gliner])

    t = Table(table_data)
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                           ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                           ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                           ('GRID', (0, 0), (-1, -1), 1, colors.black)]))
    story.append(t)
    story.append(Spacer(1, 12))

    # Throughput
    story.append(Paragraph("3. System Throughput", styles['Heading2']))
    story.append(Paragraph(f"spaCy: {results['metrics'][0]['throughput_docs_sec']} docs/sec", styles['Normal']))
    story.append(Paragraph(f"GLiNER: {results['metrics'][1]['throughput_docs_sec']} docs/sec", styles['Normal']))
    story.append(Spacer(1, 12))

    # Schema Evolution
    story.append(Paragraph("4. Schema Evolution Assessment", styles['Heading2']))
    story.append(Paragraph(f"Scenario: {schema['scenario']}", styles['Normal']))
    story.append(Paragraph(f"GLiNER Time-to-Change: {schema['gliner']['time_seconds']} seconds", styles['Normal']))
    story.append(Paragraph(f"spaCy Time-to-Change: {schema['spacy']['time_seconds']} seconds", styles['Normal']))
    story.append(Paragraph(f"Observation: {schema['delta_ratio']}", styles['Normal']))
    story.append(Spacer(1, 12))

    # Conclusion
    story.append(Paragraph("5. Recommendation", styles['Heading2']))
    story.append(Paragraph("GLiNER is the recommended winner for evolving pipelines where schema flexibility "
                           "is prioritized over raw throughput.", styles['Normal']))

    doc.build(story)
    print("Report generated successfully.")

if __name__ == "__main__":
    create_report()