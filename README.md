# StudyMate AI — RAG Application using LangGraph and Streamlit

## Features
- Upload multiple PDF documents.
- Load PDFs with PyPDFLoader and preserve page metadata.
- Split documents into chunks (1000 characters, 150 overlap).
- Generate local embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Store vectors persistently in ChromaDB.
- Retrieve the top 4 relevant chunks.
- Generate context-grounded answers with Groq.
- Orchestrate retrieval and generation using LangGraph.
- Display source filenames and page numbers in Streamlit.
- Includes three evaluation queries, including an out-of-scope question.

## Requirements
Python 3.10+ (Python 3.11 recommended), a Groq API key, and internet access for package/model downloads and Groq API calls.

## Setup — Windows PowerShell
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and add your real Groq API key:
```env
GROQ_API_KEY=your_actual_key
GROQ_MODEL=llama-3.3-70b-versatile
```
Do not commit or share `.env`.

## Setup — Linux / WSL / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
Edit `.env` with your real API key.

## Run
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit (usually http://localhost:8501).

## Use
1. Enter/configure your Groq API key in the sidebar.
2. Upload one or more PDFs.
3. Click **Index uploaded PDFs** and wait for indexing.
4. Ask questions in the Chat tab.
5. Expand Retrieved sources to inspect the source filename and page number.

## Workflow
```text
START → RETRIEVE NODE → GENERATE NODE → END
```
The retrieve node searches ChromaDB for the top four relevant chunks. The generate node inserts those chunks into a prompt and calls Groq. The prompt instructs the model to answer only from the retrieved context and to state when the documents do not contain sufficient information.

## Chunking justification
- Chunk size 1000 characters: retains a useful passage of context.
- Overlap 150 characters: reduces loss of meaning at chunk boundaries.
- Top-k 4: supplies four relevant passages without unnecessarily expanding the prompt.

## Evaluation queries
Use appropriate DBMS notes or another relevant PDF collection:
1. In-scope: "What is database normalization?"
2. In-scope: "Explain the difference between 2NF and 3NF."
3. Out-of-scope: "Who won the FIFA World Cup in 2022?"

For query 3, expected behavior is to say that the uploaded documents do not contain sufficient information, if they do not discuss the World Cup. Capture screenshots of the questions, answers and retrieved sources.

## Notes
- The first run downloads the embedding model and can take time.
- Scanned/image-only PDFs need OCR; this version expects selectable PDF text.
- PDF uploads are stored in `data/uploaded_pdfs/`; Chroma data is stored in `vectorstore/`.
- To start with a fresh index, stop Streamlit, delete the contents of `vectorstore/`, restart, and re-index PDFs.
- A context-only prompt reduces unsupported answers but cannot guarantee that an LLM will never hallucinate. Check answers against retrieved passages.
