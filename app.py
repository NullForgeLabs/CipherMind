import streamlit as st
import pdfplumber
import docx
import pandas as pd
import email
import os
from transformers import pipeline
from pathlib import Path
import tempfile
from typing import Dict, List, Optional
import traceback
from datetime import datetime

# Constants
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
MAX_TEXT_LENGTH = 1024 * 1024  # 1MB of text
SUPPORTED_FORMATS = {'pdf', 'docx', 'csv', 'txt', 'eml'}

# ------------------ Page Setup ------------------ #
st.set_page_config(page_title="CipherMind Ultimate Summarizer", layout="wide")
st.image("https://via.placeholder.com/150x150.png?text=CipherMind", width=150)
st.title("CipherMind")
st.caption("Upload your documents, emails, and spreadsheets. AI generates summaries and actionable tasks.")

# ------------------ Initialize AI Summarizer ------------------ #
@st.cache_resource
def get_summarizer() -> Optional[pipeline]:
    try:
        return pipeline("summarization", model="facebook/bart-large-cnn")
    except Exception as e:
        st.error(f"Failed to load AI model: {str(e)}")
        return None

def init_summarizer():
    with st.spinner("Loading AI model..."):
        summarizer = get_summarizer()
        if summarizer is None:
            st.error("Failed to initialize the summarizer. Please try again later.")
            st.stop()
    return summarizer

summarizer = init_summarizer()

# ------------------ File Parsing Functions ------------------ #
def validate_file(file) -> bool:
    if file.size > MAX_FILE_SIZE:
        st.error(f"File {file.name} is too large. Maximum size is {MAX_FILE_SIZE/1024/1024:.1f}MB")
        return False
    if not file.name.lower().split('.')[-1] in SUPPORTED_FORMATS:
        st.error(f"Unsupported file format: {file.name}")
        return False
    return True

def parse_pdf(file) -> str:
    try:
        text = ""
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                text += page.extract_text() + "\n"
        return text
    except Exception as e:
        st.error(f"Error parsing PDF {file.name}: {str(e)}")
        return ""

def parse_docx(file) -> str:
    try:
        doc = docx.Document(file)
        return "\n".join([p.text for p in doc.paragraphs])
    except Exception as e:
        st.error(f"Error parsing DOCX {file.name}: {str(e)}")
        return ""

def parse_csv(file) -> str:
    try:
        df = pd.read_csv(file)
        return df.to_string()
    except Exception as e:
        st.error(f"Error parsing CSV {file.name}: {str(e)}")
        return ""

def parse_email(file) -> str:
    try:
        msg = email.message_from_bytes(file.read())
        content = ""
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    content += part.get_payload(decode=True).decode(errors="ignore")
        else:
            content = msg.get_payload(decode=True).decode(errors="ignore")
        return content
    except Exception as e:
        st.error(f"Error parsing email {file.name}: {str(e)}")
        return ""

# ------------------ AI Functions ------------------ #
def truncate_text(text: str, max_length: int = MAX_TEXT_LENGTH) -> str:
    if len(text) > max_length:
        st.warning(f"Text was truncated from {len(text)} to {max_length} characters")
        return text[:max_length]
    return text

def generate_summary(text: str) -> str:
    try:
        text = truncate_text(text)
        if not text.strip():
            return "No valid text to summarize."
        summary = summarizer(text, max_length=200, min_length=50, do_sample=False)
        return summary[0]['summary_text']
    except Exception as e:
        st.error(f"Error generating summary: {str(e)}")
        return "Failed to generate summary."

def generate_action_items(text: str) -> List[str]:
    try:
        text = truncate_text(text)
        if not text.strip():
            return ["No valid text to analyze."]
        prompt = f"Read the following content and generate a list of actionable next steps:\n{text}"
        actions = summarizer(prompt, max_length=150, min_length=50, do_sample=False)
        items = actions[0]['summary_text'].split('\n')
        return [item for item in items if item.strip()]
    except Exception as e:
        st.error(f"Error generating action items: {str(e)}")
        return ["Failed to generate action items."]

# ------------------ File Uploader ------------------ #
uploaded_files = st.file_uploader(
    "Drag & drop PDFs, Word docs, CSVs, or Emails here",
    accept_multiple_files=True, type=['pdf','docx','csv','txt','eml']
)

if uploaded_files:
    doc_texts = {}
    for f in uploaded_files:
        name = f.name
        if name.endswith(".pdf"):
            doc_texts[name] = parse_pdf(f)
        elif name.endswith(".docx"):
            doc_texts[name] = parse_docx(f)
        elif name.endswith(".csv"):
            doc_texts[name] = parse_csv(f)
        elif name.endswith(".txt"):
            doc_texts[name] = f.read().decode(errors="ignore")
        elif name.endswith(".eml"):
            doc_texts[name] = parse_email(f)
    
    combined_text = "\n".join(doc_texts.values())

    with st.spinner("Generating AI summary and action items..."):
        summary = generate_summary(combined_text)
        actions = generate_action_items(combined_text)

    # ------------------ Tabs for Interactive UI ------------------ #
    tab1, tab2, tab3 = st.tabs(["Original Docs", "AI Summary", "Action Plan"])

    with tab1:
        st.subheader("Uploaded Documents")
        for doc_name, content in doc_texts.items():
            with st.expander(doc_name):
                st.text_area(f"Content of {doc_name}", content, height=150)

    with tab2:
        st.subheader("AI Summary")
        st.text_area("Summary", summary, height=300)

    with tab3:
        st.subheader("Action Items")
        for idx, item in enumerate(actions):
            st.checkbox(item, key=f"action_{idx}")

    # ------------------ Export Button ------------------ #
    if st.button("Export Summary + Actions"):
        try:
            # Create unique filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"CipherMind_Summary_{timestamp}.txt"
            
            # Use temp file first to ensure atomic write
            with tempfile.NamedTemporaryFile(mode='w', delete=False, encoding='utf-8') as temp_file:
                export_text = f"Summary:\n{summary}\n\nAction Items:\n" + "\n".join(actions)
                temp_file.write(export_text)
            
            # Move temp file to final destination
            os.replace(temp_file.name, filename)
            st.success(f"Exported as {filename}")
            
        except Exception as e:
            st.error(f"Failed to export file: {str(e)}")

else:
    st.info("Upload documents to start generating summaries and action items.")

# ------------------ Footer ------------------ #
st.markdown("---")
st.markdown("CipherMind - Zero-Investment Prototype | Fully Anonymous AI Productivity Tool")

