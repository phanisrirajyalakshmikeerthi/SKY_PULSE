from sklearn.metrics.pairwise import cosine_similarity
from modules.embedder import get_embedding

def calculate_match_score(resume_text, jd_vector):
    resume_vector = get_embedding(resume_text)
    similarity = cosine_similarity([resume_vector], [jd_vector])
    return float(similarity[0][0]) * 100
