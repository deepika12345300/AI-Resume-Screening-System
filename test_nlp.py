
import spacy

# Load English NLP model
nlp = spacy.load("en_core_web_sm")

# Sample resume text
resume_text = """
My name is Deepika.
I have knowledge of Python, SQL, Machine Learning
and Deep Learning.
I have worked with Pandas, NumPy and TensorFlow.
I am interested in Data Science and NLP.
"""

# Process text using spaCy
doc = nlp(resume_text)

# Print tokens
print("---- TOKENIZATION ----")

for token in doc:
    print(token.text)

# Print nouns and verbs
print("\n---- NOUNS AND VERBS ----")

for token in doc:
    if token.pos_ in ["NOUN", "VERB", "PROPN"]:
        print(token.text, ":", token.pos_)

# Extract named entities
print("\n---- NAMED ENTITIES ----")

for entity in doc.ents:
    print(entity.text, ":", entity.label_)
