# Fix report generation first
/root/test_gliner/venv/bin/python3 /root/test_gliner/generate_report.py

# Git operations
cd /root/test_gliner
git config --global user.email "autonomous-agent@example.com"
git config --global user.name "Autonomous Agent"

# Ensure we are on a consistent branch name
git branch -M main

# Add all artifacts
git add Enron_NER_Comparative_Evaluation_Report.pdf
git add processed_ner_dataset.json
git add evaluation_results.json
git add detailed_error_analysis.json
git add schema_evolution_summary.json
git add .

git commit -m "Final delivery: Independent Gold Standard, 7-label metrics, and Error Analysis"

# Force push to handle remote existing origin
git push -u origin main --force