import os
import pytesseract
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.vectorstores.utils import filter_complex_metadata

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


def clean_and_load_pdf(path):
    loader = UnstructuredPDFLoader(
        path,
        strategy="auto",
        mode="elements",
        extract_images_in_pdf=True
    )

    raw_docs = loader.load()
    cleaned_documents = []

    for doc in raw_docs:
        text = doc.page_content.strip()
        category = doc.metadata.get("category", "")

        if len(text) < 25:
            continue

        if category == "Title":
            continue

        doc.metadata["page"] = doc.metadata.get("page_number", "N/A")

        #  tagging 
        text_lower = text.lower()

        if any(x in text_lower for x in ["risk", "legal", "uncertainty"]):
            doc.metadata["section_type"] = "risk"
            doc.metadata["priority"] = 0  #  ignored later
        elif any(x in text_lower for x in ["revenue", "income", "earnings", "eps"]):
            doc.metadata["section_type"] = "financial"
            doc.metadata["priority"] = 2  #  high priority
        else:
            doc.metadata["section_type"] = "other"
            doc.metadata["priority"] = 1

        doc.page_content = text
        cleaned_documents.append(doc)

    return cleaned_documents


def format_table(doc):
    return f"""
FINANCIAL TABLE:
{doc.page_content}
"""


def get_retriever(file_path, persist_dir="./db"):
    file_name = os.path.basename(file_path)
    db_path = os.path.join(persist_dir, file_name)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    #  load existing DB
    if os.path.exists(db_path):
        vector_db = Chroma(
            persist_directory=db_path,
            embedding_function=embeddings
        )
    else:
        docs = clean_and_load_pdf(file_path)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=80
        )

        chunks = []

        for doc in docs:
            if doc.metadata.get("category") == "table":
                chunks.append(doc)
            else:
                chunks.extend(splitter.split_documents([doc]))

        cleaned = filter_complex_metadata(chunks)

        vector_db = Chroma.from_documents(
            documents=cleaned,
            embedding=embeddings,
            persist_directory=db_path
        )

    # Retriever أقوى
    return vector_db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 6,
            "fetch_k": 30
        }
    )
