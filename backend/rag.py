import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from llm import create_llm

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PERSIST_DIR = os.path.join(BASE_DIR, "vector_db")
DEFAULT_PDF = os.path.join(BASE_DIR, "uploads", "resume.pdf")
COLLECTION_NAME = "agentrix_collection"

os.makedirs(PERSIST_DIR, exist_ok=True)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma(
    embedding_function=embeddings,
    collection_name=COLLECTION_NAME,
    persist_directory=PERSIST_DIR
)

def process_pdf(file_path: str = DEFAULT_PDF):
    loader = PyPDFLoader(file_path)
    document = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=150
    )
    return splitter.split_documents(document)

def ingest_data(file_path: str = DEFAULT_PDF):
    chunks = process_pdf(file_path)
    if not chunks:
        return 0
    vector_store.add_documents(chunks)
    return len(chunks)

def rag_chain(query: str):
    llm = create_llm()
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in docs) if docs else "No relevant document context found."

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful document Q&A assistant for agentrix ai - AGENTZ. "
            "Answer the user's question accurately using ONLY the provided context. "
            "If the answer is not in the context, state that clearly."
        ),
        ("human", "Context:\n{context}\n\nQuestion: {query}")
    ])

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "query": query})
    return {
        "result": answer,
        "source_documents": docs
    }

def summarize_pdf(file_path: str, summary_type: str = "exam_3_points"):
    llm = create_llm(temperature=0.1)
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    if not docs:
        return {"output_text": "No readable text found in the uploaded PDF."}

    full_text = "\n\n".join(doc.page_content for doc in docs)
    # Keep prompt within reasonable context limits for small local models
    if len(full_text) > 12000:
        full_text = full_text[:12000]

    if summary_type == "exam_3_points":
        template = """You are an academic exam distillation engine. Read the document context:
{text}

Extract and output EXACTLY THREE (3) key revision points for an examination.
Format each point strictly as:
Point 1: [Core Concept Title] - [Clear explanation in simple English] - Key Cue: [Formula/Keywords]
Point 2: [Core Concept Title] - [Clear explanation in simple English] - Key Cue: [Formula/Keywords]
Point 3: [Core Concept Title] - [Clear explanation in simple English] - Key Cue: [Formula/Keywords]

Do not add greetings, disclaimers, or extra closing text.
"""
    else:
        template = """Summarize the core takeaways, methodology, and skills demonstrated in the following document:
{text}
Provide a crisp, bulleted academic and career-focused executive summary.
"""

    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()
    output_text = chain.invoke({"text": full_text})
    return {"output_text": output_text}
