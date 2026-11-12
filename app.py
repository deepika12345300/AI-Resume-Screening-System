
import streamlit as st
import spacy
import pandas as pd
import re

from io import BytesIO
from pypdf import PdfReader
from spacy.matcher import PhraseMatcher

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# STEP 1: PAGE CONFIGURATION

st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="📄",
    layout="wide"
)


# STEP 2: LOAD NLP MODEL AND SKILL DATABASE

@st.cache_resource
def load_nlp():

    nlp = spacy.load("en_core_web_sm")

    skills = [
        "Python", "C++", "Java", "SQL", "MySQL",
        "Machine Learning", "Deep Learning",
        "Data Science", "NLP", "Pandas", "NumPy",
        "Scikit-learn", "TensorFlow", "Keras",
        "CNN", "OpenCV", "Flask", "Streamlit",
        "HTML", "CSS", "JavaScript", "React",
        "Power BI"
    ]

    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

    patterns = [nlp.make_doc(skill) for skill in skills]

    matcher.add("SKILLS", patterns)

    return nlp, matcher


nlp, matcher = load_nlp()


# STEP 3: EXTRACT TEXT FROM PDF

def extract_resume_text(uploaded_file):

    reader = PdfReader(BytesIO(uploaded_file.getvalue()))

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# STEP 4: EXTRACT TECHNICAL SKILLS

def extract_skills(text):

    doc = nlp(text)

    matches = matcher(doc)

    found_skills = set()

    for match_id, start, end in matches:

        skill = doc[start:end].text.lower()

        found_skills.add(skill)

    return sorted(found_skills)


# STEP 5: EXTRACT EMAIL AND PHONE NUMBER

def extract_contact_details(text):

    # Extract Email
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'

    emails = re.findall(email_pattern, text)

    # Extract Indian Phone Number
    phone_pattern = r'\b(?:\+91[-\s]?)?[6-9]\d{9}\b'

    phones = re.findall(phone_pattern, text)

    email = emails[0] if emails else "Not Found"

    phone = phones[0] if phones else "Not Found"

    return email, phone


# STEP 6: IMPROVED CANDIDATE NAME EXTRACTION

def extract_candidate_name(text):

    # Common resume headings and technical words to ignore
    excluded_words = {
        "resume", "curriculum", "vitae", "profile",
        "summary", "objective", "education",
        "experience", "skills", "projects",
        "python", "java", "javascript", "machine",
        "learning", "deep", "data", "science",
        "c++", "sql", "mysql", "developer",
        "engineer", "student", "contact",
        "information", "technical"
    }

    lines = [
        line.strip()
        for line in text.split("\n")
        if line.strip()
    ]

    # Check first 10 lines for a likely full name
    for line in lines[:10]:

        line = re.sub(r'^[^a-zA-Z]+|[^a-zA-Z. ]+$', '', line)
        words = line.split()

        if not (2 <= len(words) <= 4):
            continue

        if not all(re.fullmatch(r"[A-Za-z.]+", word) for word in words):
            continue

        if any(word.lower().strip(".") in excluded_words for word in words):
            continue

        if any("@" in word for word in words):
            continue

        # Avoid common headings
        if line.lower() in excluded_words:
            continue

        return line

    return "Not Found"



    
        


# STEP 7: MAIN DASHBOARD

st.title("📄 AI Resume Screening System")

st.write(
    "An NLP-based application to analyze resumes "
    "and rank candidates according to job requirements."
)

st.divider()


# STEP 8: JOB DESCRIPTION

st.subheader("📌 Enter Job Description")

job_description = st.text_area(
    "Paste the Job Description here:",
    height=200,
    placeholder="Enter job requirements and skills..."
)


# STEP 9: UPLOAD RESUMES

st.subheader("📂 Upload Candidate Resumes")

uploaded_files = st.file_uploader(
    "Upload PDF resumes",
    type=["pdf"],
    accept_multiple_files=True
)


# STEP 10: ANALYZE RESUMES

if st.button("Analyze Resumes", type="primary"):

    if not job_description.strip():

        st.warning("Please enter a Job Description.")

    elif not uploaded_files:

        st.warning("Please upload at least one resume.")

    else:

        results = []
        resume_texts = {}

        # Extract required skills from Job Description
        required_skills = extract_skills(job_description)

        if not required_skills:

            st.warning(
                "No recognized technical skills found in Job Description."
            )

        else:

            with st.spinner("Analyzing resumes..."):

                for file in uploaded_files:

                    try:

                        # Extract resume text
                        resume_text = extract_resume_text(file)

                        if not resume_text.strip():

                            st.warning(
                                f"No readable text found in {file.name}"
                            )

                            continue

                        # Extract candidate name
                        candidate_name = extract_candidate_name(resume_text)

                        # Extract candidate skills
                        candidate_skills = extract_skills(resume_text)

                        # Extract email and phone
                        email, phone = extract_contact_details(resume_text)

                        # Find matched skills
                        matched_skills = sorted(
                            set(candidate_skills) & set(required_skills)
                        )

                        # Find missing skills
                        missing_skills = sorted(
                            set(required_skills) - set(candidate_skills)
                        )

                        # Calculate Skill Coverage
                        skill_coverage = (
                            len(matched_skills) / len(required_skills)
                        ) * 100

                        resume_texts[file.name] = resume_text

                        results.append({

                            "Rank": None,
                            "Candidate Name": candidate_name,
                            "Candidate": file.name,
                            "Email": email,
                            "Phone": phone,
                            "Skills": candidate_skills,
                            "Matched Skills": matched_skills,
                            "Missing Skills": missing_skills,
                            "Total Skills": len(candidate_skills),
                            "Skill Coverage": round(skill_coverage, 2)

                        })

                    except Exception as e:

                        st.error(f"Error reading {file.name}: {e}")


            # STEP 11: TF-IDF AND COSINE SIMILARITY

            if resume_texts:

                documents = list(resume_texts.values()) + [
                    job_description
                ]

                vectorizer = TfidfVectorizer()

                tfidf_matrix = vectorizer.fit_transform(documents)

                for i, result in enumerate(results):

                    similarity = cosine_similarity(
                        tfidf_matrix[i:i+1],
                        tfidf_matrix[-1:]
                    )

                    score = similarity[0][0] * 100

                    result["Match Score"] = round(score, 2)


                # STEP 12: RANK CANDIDATES

                results.sort(
                    key=lambda x: x["Match Score"],
                    reverse=True
                )

                for rank, result in enumerate(results, start=1):

                    result["Rank"] = rank


                # STEP 13: DISPLAY RESULTS

                if results:

                    st.success("Resume Analysis Completed!")

                    st.divider()

                    # CANDIDATE RANKING TABLE

                    st.subheader("🏆 Candidate Ranking")

                    df = pd.DataFrame(results)

                    display_df = df[
                        [
                            "Rank",
                            "Candidate Name",
                            "Candidate",
                            "Email",
                            "Phone",
                            "Match Score",
                            "Total Skills",
                            "Skill Coverage"
                        ]
                    ]

                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        hide_index=True
                    )


                    # CANDIDATE COMPARISON CHART

                    st.subheader("📊 Candidate Comparison")

                    chart_df = df[
                        ["Candidate", "Match Score"]
                    ].set_index("Candidate")

                    st.bar_chart(
                        chart_df,
                        y="Match Score",
                        color="#4CAF50"
                    )


                    # DASHBOARD METRICS

                    st.subheader("📈 Screening Statistics")

                    total_candidates = len(results)

                    highest_score = max(
                        result["Match Score"] for result in results
                    )

                    average_score = sum(
                        result["Match Score"] for result in results
                    ) / total_candidates

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Candidates",
                        total_candidates
                    )

                    col2.metric(
                        "Highest Match Score",
                        f"{highest_score}%"
                    )

                    col3.metric(
                        "Average Match Score",
                        f"{average_score:.2f}%"
                    )


                    # CANDIDATE SKILL ANALYSIS

                    st.subheader("🔍 Candidate Skill Analysis")

                    for result in results:

                        expander_title = (
                            f'{result["Candidate Name"]} '
                            f'({result["Candidate"]})'
                        )

                        with st.expander(expander_title):

                            # Candidate Contact Details

                            st.write(
                                "### 👤 Candidate Contact Details"
                            )

                            st.write(
                                "**Candidate Name:**",
                                result["Candidate Name"]
                            )

                            st.write(
                                "**Email:**",
                                result["Email"]
                            )

                            st.write(
                                "**Phone:**",
                                result["Phone"]
                            )

                            # Match Score

                            st.write(
                                "**Match Score:**",
                                result["Match Score"],
                                "%"
                            )

                            # Total Skills

                            st.write(
                                "**Total Skills Found:**",
                                result["Total Skills"]
                            )

                            # Skill Coverage

                            st.write(
                                "**Skill Coverage:**",
                                result["Skill Coverage"],
                                "%"
                            )

                            st.progress(
                                result["Skill Coverage"] / 100
                            )

                            # Matched Skills

                            st.write("### ✅ Matched Skills")

                            if result["Matched Skills"]:

                                st.success(
                                    ", ".join(result["Matched Skills"])
                                )

                            else:

                                st.info("No matched skills found.")


                            # Missing Skills

                            st.write("### ❌ Missing Skills")

                            if result["Missing Skills"]:

                                st.error(
                                    ", ".join(result["Missing Skills"])
                                )

                            else:

                                st.success("No missing skills!")


                            # All Extracted Skills

                            st.write("### 🛠️ All Extracted Skills")

                            st.write(
                                ", ".join(result["Skills"])
                            )


                    # DOWNLOAD SCREENING REPORT

                    st.divider()

                    st.subheader("📥 Download Screening Report")

                    csv_df = df.copy()

                    csv_df["Skills"] = csv_df["Skills"].apply(
                        lambda x: ", ".join(x)
                    )

                    csv_df["Matched Skills"] = csv_df["Matched Skills"].apply(
                        lambda x: ", ".join(x)
                    )

                    csv_df["Missing Skills"] = csv_df["Missing Skills"].apply(
                        lambda x: ", ".join(x)
                    )

                    csv = csv_df.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        label="Download Results as CSV",
                        data=csv,
                        file_name="resume_screening_results.csv",
                        mime="text/csv"
                    )

            else:

                st.warning("No valid resumes could be analyzed.")

                        