import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
import re

# 1. Setup & Model
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

def extract_text(file):
    reader = PdfReader(file)
    return " ".join([page.extract_text() for page in reader.pages])

def get_keywords(text):
    # Simple regex to find common tech terms (You can expand this list)
    tech_library = {"python", "java", "sql", "machine learning", "nlp", "scikit-learn", 
                    "tensorflow", "pytorch", "pandas", "numpy", "aws", "docker", "git"}
    words = set(re.findall(r'\b\w+\b', text.lower()))
    return words.intersection(tech_library)

# --- UI Setup ---
st.set_page_config(page_title="Pro Resume Analyzer", layout="wide")
st.title("🎯 Pro AI Resume Screener")

# Sidebar: Job Description
jd_text = st.sidebar.text_area("Paste Job Description:", height=400)

# Main: Multi-File Upload
uploaded_files = st.file_uploader("Upload Resumes (PDFs)", type="pdf", accept_multiple_files=True)

if jd_text and uploaded_files:
    jd_keywords = get_keywords(jd_text)
    
    st.subheader(f"Analysis for {len(uploaded_files)} Resumes")
    
    # Create a column for each resume for comparison
    cols = st.columns(len(uploaded_files))
    
    for idx, file in enumerate(uploaded_files):
        with cols[idx]:
            st.info(f"📄 {file.name}")
            
            # Processing
            resume_text = extract_text(file)
            resume_keywords = get_keywords(resume_text)
            
            # Semantic Score
            emb = model.encode([resume_text, jd_text], convert_to_tensor=True)
            score = float(util.cos_sim(emb[0], emb[1])[0][0])
            
            # Display Score
            st.metric("Match Score", f"{score*100:.1f}%")
            st.progress(score)
            
            # Keyword Analysis
            missing = jd_keywords - resume_keywords
            found = jd_keywords.intersection(resume_keywords)
            
            st.write("**✅ Skills Found:**")
            st.caption(", ".join(found) if found else "None")
            
            st.write("**❌ Missing Skills:**")
            if missing:
                for m in missing:
                    st.error(f"Missing: {m}")
            else:
                st.success("All tech keywords matched!")

elif not jd_text:
    st.warning("Please enter a Job Description in the sidebar to begin.")