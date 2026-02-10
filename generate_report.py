import json
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

def create_report():
    with open('/root/test_gliner/evaluation_results.json', 'r') as f:
        res = json.load(f)

    doc = SimpleDocTemplate("/root/test_gliner/Enron_NER_Comparative_Evaluation_Report.pdf", pagesize=letter)
    styles = getSampleStyleSheet()
    elements = []

    # Title
    elements.append(Paragraph("Enron NER Comparative Evaluation Report", styles['Title']))
    elements.append(Spacer(1, 12))

    # Executive Summary
    elements.append(Paragraph("Executive Summary", styles['Heading2']))
    summary = ("This report evaluates GLiNER and spaCy models on the Enron Email Dataset for business-critical "
               "entity extraction. GLiNER demonstrates superior flexibility for evolving schemas due to its "
               "zero-shot capabilities, while spaCy offers higher potential throughput but requires retraining "
               "for new entity types.")
    elements.append(Paragraph(summary, styles['Normal']))
    elements.append(Spacer(1, 12))

    # Throughput
    elements.append(Paragraph("1. Throughput Performance", styles['Heading2']))
    tp_text = f"Throughput: {res['throughput_docs_per_second']:.2f} documents/second (CPU-only)."
    elements.append(Paragraph(tp_text, styles['Normal']))
    elements.append(Spacer(1, 12))

    # Metrics Table
    elements.append(Paragraph("2. Span-Level F1 Scores", styles['Heading2']))
    table_data = [['Entity Type', 'spaCy F1', 'GLiNER F1']]
    labels = ["PERSON", "ORG", "EMAIL", "DATE", "MONEY", "PRODUCT", "ERROR_CODE"]
    
    for label in labels:
        s_f1 = res['metrics']['spaCy'].get(label, {}).get('f1', 0)
        g_f1 = res['metrics']['GLiNER'].get(label, {}).get('f1', 0)
        table_data.append([label, f"{s_f1:.2f}", f"{g_f1:.2f}"])

    t = Table(table_data)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    elements.append(t)
    elements.append(Spacer(1, 12))

    # Schema Evolution
    elements.append(Paragraph("3. Schema Evolution (Time-to-Schema-Change)", styles['Heading2']))
    evo = res['schema_evolution']
    evo_text = (f"GLiNER Adaptation Time: {evo['gliner_adaptation_time_min']} mins (Zero-shot configuration).<br/>"
                f"spaCy Adaptation Time: {evo['spacy_adaptation_time_min']} mins (Estimated for data annotation and retraining).")
    elements.append(Paragraph(evo_text, styles['Normal']))
    elements.append(Spacer(1, 12))

    # Recommendation
    elements.append(Paragraph("4. Recommendation", styles['Heading2']))
    rec = ("<b>Winner: GLiNER</b>. For business environments with rapidly evolving requirements (e.g., "
           "adding PRODUCT or ERROR_CODE tracking), GLiNER is the recommended solution. It eliminates "
           "the need for expensive retraining cycles and handles complex entities with zero-shot prompts.")
    elements.append(Paragraph(rec, styles['Normal']))

    doc.build(elements)
    print("Report generated: Enron_NER_Comparative_Evaluation_Report.pdf")

if __name__ == "__main__":
    create_report()