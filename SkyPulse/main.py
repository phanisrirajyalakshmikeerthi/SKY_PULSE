from modules.extract_text import extract_text_from_pdf
from modules.embedder import get_embedding
from modules.ranker import calculate_match_score
import os

# Read Job Description
with open('jd_input.txt', 'r', encoding='utf-8') as f:
    job_description = f.read()

# Get embedding for JD
jd_vector = get_embedding(job_description)

# Rank resumes
results = []
resume_folder = 'resumes'

for file_name in os.listdir(resume_folder):
    if file_name.endswith(".pdf"):
        file_path = os.path.join(resume_folder, file_name)
        resume_text = extract_text_from_pdf(file_path)
        score = calculate_match_score(resume_text, jd_vector)
        results.append((file_name, score))

# Sort and Display
results.sort(key=lambda x: x[1], reverse=True)

print("\n--- Resume Ranking ---\n")
for i, (name, score) in enumerate(results, 1):
    print(f"{i}. {name} — Match Score: {score:.2f}%")
