import streamlit as st
import pdfplumber
import docx
import pandas as pd
import email
from transformers import pipeline

# ------------------ Page Setup ------------------ #
st.set_page_config(page_title="CipherMind Ultimate Summarizer", layout="wide")
st.image("https://via.placeholder.com/150x150.png?text=CipherMind", width=150)
st.title("CipherMind Ultimate Multi-Doc AI Summarizer")
st.caption("Upload your documents, emails, and spreadsheets. AI generates summaries and actionable tasks.")

# ------------------ Initialize AI Summarizer ------------------ #
@st.cache_resource
def get_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")  # Free local model

summarizer = get_summarizer()

# ------------------ File Parsing Functions ------------------ #
def parse_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

def parse_docx(file):
    doc = docx.Document(file)
    return "\n".join([p.text for p in doc.paragraphs])

def parse_csv(file):
    df = pd.read_csv(file)
    return df.to_string()

def parse_email(file):
    msg = email.message_from_bytes(file.read())
    content = ""
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                content += part.get_payload(decode=True).decode(errors="ignore")
    else:
        content = msg.get_payload(decode=True).decode(errors="ignore")
    return content

# ------------------ AI Functions ------------------ #
def generate_summary(text):
    summary = summarizer(text, max_length=200, min_length=50, do_sample=False)
    return summary[0]['summary_text']

def generate_action_items(text):
    prompt = f"Read the following content and generate a list of actionable next steps:\n{text}"
    actions = summarizer(prompt, max_length=150, min_length=50, do_sample=False)
    return actions[0]['summary_text'].split('\n')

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
        export_text = f"Summary:\n{summary}\n\nAction Items:\n" + "\n".join(actions)
        with open("CipherMind_Summary.txt", "w", encoding="utf-8") as f:
            f.write(export_text)
        st.success("Exported as CipherMind_Summary.txt")

else:
    st.info("Upload documents to start generating summaries and action items.")

# ------------------ Footer ------------------ #
st.markdown("---")
st.markdown("CipherMind - Zero-Investment Prototype | Fully Anonymous AI Productivity Tool")

