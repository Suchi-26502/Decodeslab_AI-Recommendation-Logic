from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

jobs = {
    "Data Scientist": "python machine learning data analysis pandas numpy statistics",
    "Web Developer": "html css javascript react frontend backend web design",
    "DevOps Engineer": "docker kubernetes aws cloud linux automation ci cd",
    "Backend Developer": "java python sql api database backend",
    "Mobile App Developer": "flutter dart android ios mobile ui ux",
    "Cyber Security Analyst": "network security ethical hacking penetration testing linux",
    "AI Engineer": "python deep learning tensorflow pytorch neural networks ai",
    "Cloud Architect": "aws azure cloud networking virtualization devops",
    "Software Tester": "testing automation selenium manual testing bug tracking",
    "Database Administrator": "sql mysql oracle database performance tuning"
}
print("===== AI Tech Stack Recommender =====")
print("Enter at least 3 skills/interests")

skill1 = input("Enter Skill 1: ")
skill2 = input("Enter Skill 2: ")
skill3 = input("Enter Skill 3: ")

user_profile = skill1 + " " + skill2 + " " + skill3

all_data = list(jobs.values())
all_data.append(user_profile)

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(all_data)

user_vector = tfidf_matrix[-1]

job_vectors = tfidf_matrix[:-1]

similarity_scores = cosine_similarity(user_vector, job_vectors)

results = {}

for i, job in enumerate(jobs.keys()):
    results[job] = similarity_scores[0][i]

sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)

print("\n===== Top Career Recommendations =====")

for job, score in sorted_results[:3]:
    print(f"{job} --> Match Score: {round(score * 100, 2)}%")