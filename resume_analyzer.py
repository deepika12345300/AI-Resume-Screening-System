
import spacy
from spacy.matcher import PhraseMatcher
from pypdf import PdfReader

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# STEP 1: Load NLP model
nlp = spacy.load("en_core_web_sm")


# STEP 2: Create Skill Database
skills = [
    "Python", "C++", "Java", "SQL", "MySQL",
    "Machine Learning", "Deep Learning", "Data Science",
    "NLP", "Pandas", "NumPy", "Scikit-learn",
    "TensorFlow", "Keras", "CNN", "OpenCV",
    "Flask", "Streamlit", "HTML", "CSS",
    "JavaScript", "React", "Power BI"
]


# STEP 3: Create PhraseMatcher
matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

patterns = [nlp.make_doc(skill) for skill in skills]

matcher.add("SKILLS", patterns)


# STEP 4: Extract Text From PDF
def extract_resume_text(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# STEP 5: Extract Skills
def extract_skills(text):

    doc = nlp(text)

    matches = matcher(doc)

    found_skills = set()

    for match_id, start, end in matches:

        skill = doc[start:end].text.lower()

        found_skills.add(skill)

    return sorted(found_skills)


# STEP 6: Job Description

job_description = """
We are looking for a Python Developer with knowledge of
Python, Machine Learning, SQL, Pandas, NumPy,
Scikit-learn, Flask and Deep Learning.
"""


# STEP 7: Read Multiple Resumes

candidates = {
    "Candidate 1": "resumes/candidate1.pdf",
    "Candidate 2": "resumes/candidate2.pdf"
}

results = []

resume_texts = {}

for name, pdf_path in candidates.items():

    resume_text = extract_resume_text(pdf_path)

    resume_texts[name] = resume_text

    candidate_skills = extract_skills(resume_text)

    print(f"\n---- {name} RESUME ANALYSIS ----")

    print("Total Words:", len(resume_text.split()))

    print("\nExtracted Technical Skills:")

    for skill in candidate_skills:
        print(skill)

    print("Total Skills Found:", len(candidate_skills))


# STEP 8: TF-IDF Vectorization

documents = list(resume_texts.values()) + [job_description]

vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(documents)


# STEP 9: Calculate Similarity Scores

for i, name in enumerate(resume_texts):

    similarity = cosine_similarity(
        tfidf_matrix[i:i+1],
        tfidf_matrix[-1:]
    )

    match_score = similarity[0][0] * 100

    results.append((name, round(match_score, 2)))


# STEP 10: Rank Candidates

results.sort(key=lambda x: x[1], reverse=True)


print("\n========== FINAL CANDIDATE RANKING ==========")

for rank, (name, score) in enumerate(results, start=1):

    print(f"Rank {rank}: {name} - {score}%")


print("\nResume Screening Completed Successfully!")
