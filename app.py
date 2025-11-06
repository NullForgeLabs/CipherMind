import streamlit as st
import pdfplumber
import io
import docx
import pandas as pd
import email
from transformers import pipeline
import datetime

# ------------------ Page Setup ------------------ #
st.set_page_config(page_title="CipherMind Ultimate Summarizer", layout="wide")
st.image("https://via.placeholder.com/150x150.png?text=CipherMind", width=150)
st.title("CipherMind Ultimate Multi-Doc AI Summarizer")
st.caption("Upload your documents, emails, and spreadsheets. AI generates summaries and actionable tasks.")

# ------------------ Initialize AI Summarizer ------------------ #
@st.cache_resource
def get_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")  # Free model

summarizer = get_summarizer()

# ------------------ File Parsing Functions ------------------ #
def parse_pdf(file):
    try:
        # Use BytesIO to ensure pdfplumber reads uploaded bytes correctly
        raw = file.read()
        if not raw:
            return ""
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            text = ""
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text += page_text + "\n"
        return text
    except Exception as e:
        return f""  # Let caller handle empty/errored content

def parse_docx(file):
    try:
        raw = file.read()
        if not raw:
            return ""
        doc = docx.Document(io.BytesIO(raw))
        return "\n".join([p.text for p in doc.paragraphs])
    except Exception:
        return ""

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

# ------------------ Chunking for Large Text ------------------ #
def chunk_text(text, max_words=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunks.append(" ".join(words[i:i+max_words]))
    return chunks

# ------------------ AI Functions with Safe Chunking ------------------ #
def generate_summary_safe(text):
    if not text or not text.strip():
        return "No text provided to summarize."
    chunks = chunk_text(text)
    if not chunks:
        return "No text provided to summarize."
    summaries = []
    for chunk in chunks:
        s = summarizer(chunk, max_length=150, min_length=50, do_sample=False)
        summaries.append(s[0]['summary_text'])
    return " ".join(summaries)

def generate_action_items_safe(text):
    if not text or not text.strip():
        return ["No text provided to generate action items."]
    chunks = chunk_text(text)
    if not chunks:
        return ["No text provided to generate action items."]
    all_actions = []
    for chunk in chunks:
        prompt = f"Read the following content and generate a list of actionable next steps:\n{chunk}"
        actions = summarizer(prompt, max_length=100, min_length=30, do_sample=False)
        all_actions.append(actions[0]['summary_text'])
    combined = " ".join(all_actions)
    # Split into individual action items by periods, filter out empty strings
    return [a.strip() for a in combined.split(".") if a.strip()]

# ------------------ File Uploader ------------------ #
uploaded_files = st.file_uploader(
    "Drag & drop PDFs, Word docs, CSVs, TXT, or Emails here",
    accept_multiple_files=True, type=['pdf','docx','csv','txt','eml']
)

if uploaded_files:
    doc_texts = {}
    for f in uploaded_files:
        name = f.name
        try:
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
        except Exception as e:
            doc_texts[name] = f"Error parsing file: {e}"

    combined_text = "\n".join(doc_texts.values())

    with st.spinner("Generating AI summary and action items..."):
        try:
            summary = generate_summary_safe(combined_text)
        except Exception as e:
            summary = f"Error generating summary: {e}"
        try:
            actions = generate_action_items_safe(combined_text)
        except Exception as e:
            actions = [f"Error generating action items: {e}"]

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

    # ------------------ Export / Download ------------------ #
    if st.button("Export Summary + Actions"):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"CipherMind_Summary_{timestamp}.txt"
        export_text = f"Summary:\n{summary}\n\nAction Items:\n" + "\n".join(actions)
        # Provide a download button so the user can download the summary without server-side file writes
        st.download_button("Download Summary + Actions", data=export_text, file_name=filename, mime='text/plain')

else:
    st.info("Upload documents to start generating summaries and action items.")

# ------------------ Footer ------------------ #
st.markdown("---")
st.markdown("CipherMind -  Fully Anonymous AI Productivity Tool")
