
import spacy
from spacy.matcher import PhraseMatcher

# Step 1: Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Step 2: Create skill database
skills = [
    "Python",
    "C++",
    "Java",
    "SQL",
    "MySQL",
    "Machine Learning",
    "Deep Learning",
    "Data Science",
    "NLP",
    "Pandas",
    "NumPy",
    "TensorFlow",
    "Keras",
    "HTML",
    "CSS",
    "JavaScript",
    "React",
    "Flask",
    "FastAPI",
    "Power BI"
]

# Step 3: Create PhraseMatcher
matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

# Step 4: Convert skills into spaCy patterns
patterns = [nlp.make_doc(skill) for skill in skills]

# Step 5: Add patterns to matcher
matcher.add("SKILLS", patterns)

# Step 6: Sample resume
resume_text = """
My name is Deepika.

I have knowledge of Python, SQL, Machine Learning
and Deep Learning.

I have worked with Pandas, NumPy and TensorFlow.

I am interested in Data Science and NLP.
"""

# Step 7: Process resume
doc = nlp(resume_text)

# Step 8: Find matching skills
matches = matcher(doc)

found_skills = set()

for match_id, start, end in matches:
    skill = doc[start:end].text
    found_skills.add(skill.lower())

# Step 9: Display results
print("---- EXTRACTED SKILLS ----")

for skill in sorted(found_skills):
    print(skill)

print("\nTotal Skills Found:", len(found_skills))
