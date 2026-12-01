# StudyMate AI – RAG Document Q&A

An AI-powered application that lets users upload PDFs and ask questions about their content using Retrieval-Augmented Generation (RAG).

## Tech Stack
Python · Streamlit · LangGraph · ChromaDB · HuggingFace · Groq

## Features
- Upload multiple PDF documents.
- Extract and split text into chunks.
- Generate embeddings using `all-MiniLM-L6-v2`.
- Store embeddings in ChromaDB.
- Retrieve top 4 relevant chunks.
- Generate context-based answers using Groq.
- Display source filenames and page numbers.

## Installation

```bash
git clone https://github.com/Vaishnavi-Chaudhari-10/StudyMate-AI.git
cd StudyMate-AI
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

## Run

```bash
streamlit run app.py
```

## Workflow

`PDF Upload → Text Extraction → Chunking → Embeddings → ChromaDB → Retrieval → LangGraph → Groq LLM → Answer`

## Configuration

- Chunk size: 1000 characters
- Chunk overlap: 150 characters
- Retrieval top-k: 4
- Vector database: ChromaDB

## Evaluation

Tested with factual, conceptual, and out-of-scope questions to assess retrieval and answer quality.

**Storage:** PDFs in `data/uploaded_pdfs/`; vectors in `vectorstore/`.

**Security:** Never commit your `.env` file or expose API keys.
