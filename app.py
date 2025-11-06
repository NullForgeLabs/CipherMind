import streamlit as st

# Page setup
st.set_page_config(page_title="NullForge Ultimate Summarizer", layout="wide")

# Logo & Title
st.image("https://via.placeholder.com/150x150.png?text=NullForge", width=150)
st.title("NullForge Ultimate Multi-Doc AI Summarizer")
st.caption("Upload your documents, emails, and spreadsheets. AI generates summaries and actionable tasks.")

# Mock file uploader (for demonstration)
uploaded_files = st.file_uploader(
    "Drag & drop PDFs, Word docs, CSVs, or Emails here",
    accept_multiple_files=True, type=['pdf','docx','csv','txt','eml']
)

# Simulate some mock documents if none uploaded
if not uploaded_files:
    uploaded_files = [
        "ProjectPlan.pdf",
        "MeetingNotes.docx",
        "ClientEmails.eml"
    ]

# Mock parsed content
mock_contents = {
    "ProjectPlan.pdf": "This project involves developing a next-gen AI tool with zero investment...",
    "MeetingNotes.docx": "Discussed timelines, responsibilities, and potential risks...",
    "ClientEmails.eml": "Client requested faster delivery, include AI automation..."
}

# Tabs
tab1, tab2, tab3 = st.tabs(["Original Docs", "AI Summary", "Action Plan"])

with tab1:
    st.subheader("Uploaded Documents")
    for f in uploaded_files:
        doc_name = f.name if hasattr(f, "name") else f
        content = mock_contents.get(doc_name, "Sample content preview...")
        with st.expander(doc_name):
            st.text_area(f"Content of {doc_name}", content, height=150)

with tab2:
    st.subheader("AI Summary")
    mock_summary = (
        "This multi-document project aims to build a zero-investment AI summarizer tool. "
        "Key focus: multi-doc support, actionable insights, and local-first deployment."
    )
    st.text_area("Summary", mock_summary, height=300)

with tab3:
    st.subheader("Action Items")
    mock_actions = [
        "Define core AI summarization functions",
        "Implement multi-file parsing for PDFs, DOCX, CSV, Emails",
        "Design interactive UI with tabs and checkboxes",
        "Prepare local export functionality",
        "Deploy free demo on Streamlit or HuggingFace"
    ]
    for idx, action in enumerate(mock_actions):
        st.checkbox(action, key=f"action_{idx}")

# Export button (mock)
if st.button("Export Summary + Actions"):
    st.success("Summary + Action Items would be exported as a TXT or PDF file.")

# Footer
st.markdown("---")
st.markdown("NullForge - Prototype Mockup | 100% zero-investment concept")
