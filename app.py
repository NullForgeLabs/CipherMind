import streamlit as st
import pdfplumber
import io
import docx
import pandas as pd
import email
from transformers import pipeline
import datetime
import psutil
import logging
from pathlib import Path
import tempfile
import gc

# ------------------ Constants ------------------ #
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB per file
MAX_TOTAL_SIZE = 200 * 1024 * 1024  # 200MB total
MAX_TEXT_LENGTH = 100000  # Maximum characters per chunk
SUPPORTED_FORMATS = {'.pdf', '.docx', '.csv', '.txt', '.eml'}

# ------------------ Logging Setup ------------------ #
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('ciphermind.log')
    ]
)
logger = logging.getLogger(__name__)

def check_memory():
    """Monitor memory usage and log warnings if too high."""
    process = psutil.Process()
    memory_use = process.memory_info().rss / 1024 / 1024  # MB
    if memory_use > 1000:  # 1GB
        logger.warning(f"High memory usage: {memory_use:.1f}MB")
        gc.collect()  # Force garbage collection
    return memory_use

# ------------------ Page Setup ------------------ #
st.set_page_config(page_title="CipherMind Ultimate Summarizer", layout="wide")
st.image("https://via.placeholder.com/150x150.png?text=CipherMind", width=150)
st.title("CipherMind Multi-Doc AI Summarizer")
st.caption("Upload documents, emails, spreadsheets. AI generates summaries and actionable tasks, grouped and numbered.")

# Initialize session state
if 'processing_complete' not in st.session_state:
    st.session_state.processing_complete = False
if 'current_file' not in st.session_state:
    st.session_state.current_file = None
if 'processed_files' not in st.session_state:
    st.session_state.processed_files = set()
if 'doc_texts' not in st.session_state:
    st.session_state.doc_texts = {}
if 'summary' not in st.session_state:
    st.session_state.summary = None
if 'grouped_actions' not in st.session_state:
    st.session_state.grouped_actions = None

# ------------------ Initialize AI Summarizer ------------------ #
@st.cache_resource
def get_summarizer():
    try:
        return pipeline("summarization", model="facebook/bart-large-cnn")
    except Exception as e:
        st.error(f"Failed to load AI model: {str(e)}")
        st.error("Using fallback mode - summaries will be limited.")
        return pipeline("summarization", model="sshleifer/distilbart-cnn-6-6")

summarizer = get_summarizer()

# ------------------ File Parsing Functions ------------------ #
def parse_pdf(file):
    try:
        raw = file.read()
        if not raw:
            st.warning(f"Empty PDF file uploaded")
            return ""
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            text = "\n".join([page.extract_text() or "" for page in pdf.pages])
            if not text.strip():
                st.warning(f"No text could be extracted from PDF")
            return text
    except Exception as e:
        st.error(f"Error parsing PDF: {str(e)}")
        return ""

def parse_docx(file):
    try:
        raw = file.read()
        if not raw:
            st.warning(f"Empty DOCX file uploaded")
            return ""
        doc = docx.Document(io.BytesIO(raw))
        text = "\n".join([p.text for p in doc.paragraphs])
        if not text.strip():
            st.warning(f"No text found in DOCX file")
        return text
    except Exception as e:
        st.error(f"Error parsing DOCX: {str(e)}")
        return ""

def parse_csv(file):
    try:
        df = pd.read_csv(file)
        if df.empty:
            st.warning("Empty CSV file uploaded")
            return ""
        return df.to_string()
    except Exception as e:
        st.error(f"Error parsing CSV: {str(e)}")
        return ""

def parse_email(file):
    try:
        raw = file.read()
        if not raw:
            st.warning("Empty email file uploaded")
            return ""
        msg = email.message_from_bytes(raw)
        content = ""
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    try:
                        decoded = part.get_payload(decode=True)
                        if decoded:
                            content += decoded.decode(errors="ignore") + "\n"
                    except Exception as e:
                        st.warning(f"Skipping email part: {str(e)}")
        else:
            try:
                decoded = msg.get_payload(decode=True)
                if decoded:
                    content += decoded.decode(errors="ignore")
            except Exception as e:
                st.error(f"Error decoding email: {str(e)}")
                return ""
        
        if not content.strip():
            st.warning("No readable text content found in email")
        return content
    except Exception as e:
        st.error(f"Error parsing email: {str(e)}")
        return ""

# ------------------ Text Processing ------------------ #
def clean_text(text):
    """Clean and normalize text content."""
    if not isinstance(text, str):
        return ""
    
    # Replace multiple newlines and spaces
    text = " ".join(text.split())
    return text

def chunk_text(text, max_words=500):
    """Split text into chunks of max_words, trying to break at sentence boundaries."""
    if not text or not isinstance(text, str):
        return []
    
    # Clean and normalize text first
    text = clean_text(text)
    
    # Split into sentences more accurately
    sentences = []
    for line in text.split("."):
        line = line.strip()
        if line:
            # Handle common abbreviations
            if any(abbr in line.lower() for abbr in ["mr.", "mrs.", "dr.", "ph.d", "etc.", "i.e.", "e.g."]):
                sentences.append(line + ".")
            else:
                sentences.append(line)
    
    chunks = []
    current_chunk = []
    current_length = 0
    chunk_sizes = []  # Track chunk sizes for logging
    
    for sentence in sentences:
        sentence_words = sentence.split()
        word_count = len(sentence_words)
        
        if current_length + word_count <= max_words:
            current_chunk.append(sentence)
            current_length += word_count
        else:
            if current_chunk:
                chunk_text = ". ".join(current_chunk) + "."
                chunks.append(chunk_text)
                chunk_sizes.append(len(chunk_text))
                
            current_chunk = [sentence]
            current_length = word_count
            
            # Memory check after creating chunks
            if len(chunks) % 10 == 0:
                check_memory()
    
    if current_chunk:
        chunk_text = ". ".join(current_chunk) + "."
        chunks.append(chunk_text)
        chunk_sizes.append(len(chunk_text))
    
    # Log chunk statistics
    avg_size = sum(chunk_sizes) / len(chunk_sizes) if chunk_sizes else 0
    logger.info(f"Created {len(chunks)} chunks. Avg size: {avg_size:.1f} chars")
    
    return chunks

# ------------------ AI Functions ------------------ #
def generate_summary_safe(text):
    if not text.strip(): return "No text provided."
    summaries = []
    for chunk in chunk_text(text):
        s = summarizer(f"Summarize this content in 3-5 sentences highlighting key ideas and tools:\n{chunk}", 
                       max_length=150, min_length=50, do_sample=False)
        summaries.append(s[0]['summary_text'])
    return " ".join(summaries)

def generate_action_items_safe(text):
    """Generate action items and return them in a grouped dictionary."""
    default_groups = {
        "Theory": [],
        "Practice": [],
        "Labs": [],
        "Tools": []
    }
    
    if not text or not text.strip():
        default_groups["Practice"].append("No text provided.")
        return default_groups
        
    try:
        actions = []
        for chunk in chunk_text(text):
            prompt = f"Extract actionable next steps from this content. Format as short phrases:\n{chunk}"
            res = summarizer(prompt, max_length=100, min_length=30, do_sample=False)
            actions.append(res[0]['summary_text'])
        
        # Split by periods, strip, deduplicate, and remove empty
        clean_actions = list(dict.fromkeys([a.strip() for a in " ".join(actions).split(".") if a.strip()]))
        
        # Group by keywords
        grouped = default_groups.copy()
        for a in clean_actions:
            a_lower = a.lower()
            if any(k in a_lower for k in ["chapter", "study", "read", "understand", "learn"]):
                grouped["Theory"].append(a)
            elif any(k in a_lower for k in ["exercise", "practice", "problem", "implement", "create"]):
                grouped["Practice"].append(a)
            elif any(k in a_lower for k in ["lab", "experiment", "test", "try"]):
                grouped["Labs"].append(a)
            elif any(k in a_lower for k in ["tool", "install", "setup", "configure", "use"]):
                grouped["Tools"].append(a)
            else:
                grouped["Practice"].append(a)  # default to Practice
        
        # Ensure at least one group has items
        if all(len(items) == 0 for items in grouped.values()):
            grouped["Practice"].append("No specific action items could be generated.")
            
        return grouped
        
    except Exception as e:
        logger.error(f"Error generating action items: {str(e)}")
        default_groups["Practice"].append(f"Error generating action items: {str(e)}")
        return default_groups

# ------------------ File Validation ------------------ #
def format_size(size_bytes):
    """Format file size in human readable format."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} GB"

def validate_uploads(files):
    """Validate uploaded files for size and format."""
    if not files:
        return False
    
    valid_files = []
    total_size = 0
    
    for file in files:
        # Check file size
        if file.size > MAX_FILE_SIZE:
            st.error(f"❌ File too large: {file.name} ({format_size(file.size)}, max: {format_size(MAX_FILE_SIZE)})")
            continue
            
        # Check format
        suffix = Path(file.name).suffix.lower()
        if suffix not in SUPPORTED_FORMATS:
            st.error(f"❌ Unsupported format: {file.name} (supported: PDF, DOCX, CSV, TXT, EML)")
            continue
            
        # Check total size
        if total_size + file.size > MAX_TOTAL_SIZE:
            st.error(f"❌ Total size limit reached ({format_size(MAX_TOTAL_SIZE)})")
            return False
            
        total_size += file.size
        valid_files.append(file)
        
        # Show file info
        st.info(f"✅ {file.name} ({format_size(file.size)})")
    
    if not valid_files:
        st.error("No valid files to process. Please check the requirements and try again.")
        return False
        
    logger.info(f"Validated {len(valid_files)} files, total size: {format_size(total_size)}")
    return True

# ------------------ Main UI ------------------ #
uploaded_files = st.file_uploader(
    "Upload PDFs, DOCX, CSV, TXT, or Emails", 
    accept_multiple_files=True, 
    type=['pdf','docx','csv','txt','eml']
)

# Handle file upload and processing
if not uploaded_files:
    st.info("⬆️ Upload documents to start generating summaries and action items.")
    st.stop()

if not validate_uploads(uploaded_files):
    st.error("Please fix the upload issues and try again.")
    st.stop()

col1, col2 = st.columns([2,1])
with col1:
    process_button = st.button("🚀 Process Documents", type="primary")
    if not process_button:
        st.info("Click 'Process Documents' when ready to analyze your files.")
        st.stop()

# Process the files
progress_bar = st.progress(0)
status_text = st.empty()

doc_texts = {}
for idx, f in enumerate(uploaded_files):
    try:
        if f.name in st.session_state.processed_files:
            continue
            
        status_text.text(f"Processing {f.name}...")
        progress_bar.progress((idx + 1) / len(uploaded_files))
        
        suffix = Path(f.name).suffix.lower()
        if suffix == '.pdf':
            doc_texts[f.name] = parse_pdf(f)
        elif suffix == '.docx':
            doc_texts[f.name] = parse_docx(f)
        elif suffix == '.csv':
            doc_texts[f.name] = parse_csv(f)
        elif suffix == '.txt':
            doc_texts[f.name] = f.read().decode(errors="ignore")
        elif suffix == '.eml':
            doc_texts[f.name] = parse_email(f)
        
        st.session_state.processed_files.add(f.name)
        
        current_memory = check_memory()
        if current_memory > 500:
            logger.info(f"Memory usage after processing {f.name}: {current_memory:.1f}MB")
            gc.collect()
            
    except Exception as e:
        logger.error(f"Error processing {f.name}: {str(e)}")
        st.error(f"Failed to process {f.name}: {str(e)}")
        continue

progress_bar.empty()
status_text.empty()

# Validate content
if not doc_texts:
    st.error("No valid content was extracted from the uploaded files.")
    st.stop()

combined_text = "\n".join(text for text in doc_texts.values() if text.strip())
if not combined_text.strip():
    st.error("No readable text content was found in the uploaded files.")
    st.stop()

total_length = len(combined_text)
logger.info(f"Total text length: {total_length} characters")

if total_length > MAX_TEXT_LENGTH * 10:
    st.warning(f"Large document detected ({total_length/1000:.1f}K chars). Processing may take longer.")
elif total_length < 10:
    st.error("Not enough text content to generate a meaningful summary.")
    st.stop()

# Generate AI summary and actions
with st.spinner("Generating AI summary and action items..."):
    try:
        summary_progress = st.progress(0)
        summary_status = st.empty()
        
        summary_status.text("Generating summary...")
        summary = generate_summary_safe(combined_text)
        summary_progress.progress(0.5)
        
        summary_status.text("Extracting action items...")
        grouped_actions = generate_action_items_safe(combined_text)
        summary_progress.progress(1.0)
        
        summary_progress.empty()
        summary_status.empty()
        
        st.session_state.doc_texts = doc_texts
        st.session_state.summary = summary
        st.session_state.grouped_actions = grouped_actions
        st.session_state.processing_complete = True
        
    except Exception as e:
        logger.error(f"Error in AI processing: {str(e)}")
        st.error("❌ Error during AI processing. Please try again with a smaller document or contact support.")
        st.stop()

# ------------------ Results Display ------------------ #
tab1, tab2, tab3 = st.tabs(["Original Docs", "AI Summary", "Action Plan"])

with tab1:
    st.subheader("Uploaded Documents")
    if st.session_state.doc_texts:
        for doc_name, content in st.session_state.doc_texts.items():
            with st.expander(doc_name):
                st.text_area(f"Content of {doc_name}", content, height=150)
    else:
        st.info("No documents have been processed yet.")

with tab2:
    st.subheader("AI Summary")
    if st.session_state.summary:
        st.text_area("Summary", st.session_state.summary, height=300)
    else:
        st.info("No summary has been generated yet.")

with tab3:
    st.subheader("Action Items (Grouped & Numbered)")
    if st.session_state.grouped_actions:
        for group, items in st.session_state.grouped_actions.items():
            if items:
                st.markdown(f"**{group}:**")
                for idx, item in enumerate(items, 1):
                    st.checkbox(f"{idx}. {item}", key=f"{group}_{idx}")
    else:
        st.info("No action items have been generated yet.")

# ------------------ Export Section ------------------ #
if st.session_state.processing_complete and st.session_state.summary and st.session_state.grouped_actions:
    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("📥 Export Summary + Actions"):
            try:
                # Verify we have valid content
                if not st.session_state.doc_texts:
                    st.error("No content available for export.")
                    st.stop()
                
                processed_files = [name for name, content in st.session_state.doc_texts.items() if content.strip()]
                if not processed_files:
                    st.error("No valid content to export.")
                    st.stop()

                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"CipherMind_Summary_{timestamp}.txt"

                # Build export content with metadata
                export_text = "# CipherMind Summary Report\n"
                export_text += f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                export_text += f"Files Processed: {', '.join(processed_files)}\n\n"

                export_text += "## Summary\n" + st.session_state.summary + "\n\n"
                export_text += "## Action Items\n"

                for group, items in st.session_state.grouped_actions.items():
                    if items:
                        export_text += f"\n### {group}\n"
                        for idx, item in enumerate(items, 1):
                            export_text += f"{idx}. {item}\n"

                download_status = st.empty()
                download_status.info("⏳ Preparing download...")

                st.download_button(
                    "📄 Download Report",
                    data=export_text,
                    file_name=filename,
                    mime='text/plain',
                    help="Download the summary and action items as a text file"
                )

                download_status.success("✅ Ready to download!")
                logger.info(f"Export prepared: {filename}")

            except Exception as e:
                logger.error(f"Export error: {str(e)}")
                st.error("❌ Failed to prepare export. Please try again.")

# Footer
st.markdown("---")
st.markdown("CipherMind - Fully Anonymous AI Productivity Tool")
