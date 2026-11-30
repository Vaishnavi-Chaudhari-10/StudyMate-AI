import os
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

class RAGState(TypedDict, total=False):
    """Shared state for retrieval and answer generation."""
    question: str
    context: str
    documents: List[Any]
    sources: List[Dict[str, Any]]
    answer: str

PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are StudyMate AI. Answer the user's question using ONLY the retrieved context below.

Rules:
- Do not use outside knowledge or assumptions.
- If the context does not contain enough information, respond exactly in substance:
  "I couldn't find sufficient information about this in the uploaded documents."
- Never invent facts, examples, page numbers, or sources.
- Explain supported information clearly and simply.

Retrieved context:
{context}
"""),
    ("human", "Question: {question}")
])

def build_rag_graph(vectorstore, model_name=None):
    """Construct and compile a LangGraph retrieve-then-generate RAG workflow."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY is not set. Configure it in .env or Streamlit Secrets.")

    # Normalize the retired Groq model even if an old .env value or sidebar
    # value is still present. This prevents stale configuration reaching Groq.
    model_name = (model_name or os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b").strip()
    if model_name == "llama-3.3-70b-versatile":
        model_name = "openai/gpt-oss-120b"
    llm = ChatGroq(model=model_name, temperature=0, api_key=api_key)

    def retrieve_node(state: RAGState):
        """Retrieve the top four semantically similar chunks from Chroma."""
        docs = vectorstore.similarity_search(state["question"], k=4)
        context_blocks, sources = [], []
        for doc in docs:
            filename = doc.metadata.get("file_name", doc.metadata.get("source", "Unknown"))
            page = doc.metadata.get("page_number", "Unknown")
            context_blocks.append(f"[Source: {filename}, page {page}]\n{doc.page_content}")
            sources.append({
                "file": filename,
                "page": page,
                "preview": doc.page_content[:300].replace("\n", " ")
            })
        return {
            "documents": docs,
            "context": "\n\n---\n\n".join(context_blocks),
            "sources": sources
        }

    def generate_node(state: RAGState):
        """Generate a context-grounded answer with the Groq chat model."""
        if not state.get("context", "").strip():
            return {"answer": "I couldn't find sufficient information about this in the uploaded documents."}
        prompt_value = PROMPT.invoke({
            "context": state["context"],
            "question": state["question"]
        })
        response = llm.invoke(prompt_value)
        return {"answer": response.content}

    workflow = StateGraph(RAGState)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    return workflow.compile()
