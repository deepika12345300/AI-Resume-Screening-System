# AI Resume Screening System

## Project Overview
AI Resume Screening System is an NLP and Machine Learning based application that analyzes resumes and evaluates how well candidates match a given set of required skills.

## Features
- Upload multiple resumes in PDF format.
- Extract candidate names and contact details.
- Extract skills using NLP.
- Calculate resume matching scores using TF-IDF and Cosine Similarity.
- Rank candidates based on matching scores.
- Identify matched and missing skills.
- Display candidate analysis through an interactive dashboard.
- Download screening results as a CSV report.

## Technologies Used
- Python
- Streamlit
- spaCy
- Pandas
- NumPy
- Scikit-learn
- PyPDF

## Installation and Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/deepika12345300/AI-Resume-Screening-System.git
   ```

2. Navigate to the project folder:
   ```bash
   cd AI-Resume-Screening-System
   ```

3. Create a virtual environment:
   ```bash
   python -m venv venv
   ```

4. Activate the environment (Windows):
   ```bash
   venv\Scripts\activate
   ```

5. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

6. Download the spaCy language model:
   ```bash
   python -m spacy download en_core_web_sm
   ```

## Run the Application

```bash
streamlit run app.py
```

## Future Enhancements
- Semantic resume matching using transformer models.
- Education and experience extraction.
- Improved candidate recommendation system.
- Support for additional resume formats.
