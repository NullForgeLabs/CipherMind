# CipherMind

CipherMind is a lightweight Streamlit app that summarizes uploaded documents (PDF, DOCX, CSV, TXT, EML) using a Transformer summarization pipeline and extracts actionable items.

## Setup

1. Create and activate a virtual environment (optional but recommended):

```powershell
C:/CipherMind/.venv/Scripts/python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
C:/CipherMind/.venv/Scripts/python.exe -m pip install -r requirements.txt
```

3. Run the app:

```powershell
streamlit run app.py
```

## Notes
- The first time the Transformer model downloads it may take several minutes and require internet and disk space.
- Export uses Streamlit's `st.download_button` so no server files are written.
- If you have memory or performance issues, use a smaller model or a hosted summarization service.
