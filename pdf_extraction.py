
from pypdf import PdfReader

# Step 1: Give PDF file path
pdf_path = "resumes/candidate2.pdf"

# Step 2: Read PDF
reader = PdfReader(pdf_path)

# Step 3: Extract text
resume_text = ""

for page in reader.pages:
    text = page.extract_text()
    
    if text:
        resume_text += text + "\n"

# Step 4: Display extracted text
print("---- EXTRACTED RESUME TEXT ----")

print(resume_text)

# Step 5: Count total words
words = resume_text.split()

print("\nTotal Words:", len(words))
