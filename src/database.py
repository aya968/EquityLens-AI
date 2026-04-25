from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_community.vectorstores.utils import filter_complex_metadata

def create_vector_db(final_cleaned_data, persist_directory="./chroma_db_equity"):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    final_docs = []
    for title, content in final_cleaned_data.items():
        if len(content) > 50:
            chunks = text_splitter.split_text(content)
            for i, chunk_text in enumerate(chunks):
                final_docs.append(
                    Document(
                        page_content=chunk_text,
                        metadata={"section": title, "chunk_index": i}
                    )
                )

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    final_chunks_cleaned = filter_complex_metadata(final_docs)
    
    vector_db = Chroma.from_documents(
        documents=final_chunks_cleaned, 
        embedding=embeddings,
        persist_directory=persist_directory
    )
    return vector_db

def load_existing_db(persist_directory="./chroma_db_equity"):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return Chroma(persist_directory=persist_directory, embedding_function=embeddings)