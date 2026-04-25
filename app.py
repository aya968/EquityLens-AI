import streamlit as st
import os
from dotenv import load_dotenv

# Import custom modules from the src folder
from src.processor import get_final_cleaned_data
from src.database import create_vector_db
from src.engine import build_rag_chain

# Load API Keys from .env file
load_dotenv()

# --- Page Configuration ---
st.set_page_config(
    page_title="EquityLens AI", 
    layout="wide", 
    page_icon="📊"
)

# Custom CSS for a professional look
st.markdown("""
    <style>
    .stChatMessage { border-radius: 15px; margin-bottom: 10px; }
    .source-box { background-color: #f0f2f6; padding: 10px; border-radius: 5px; font-size: 0.8rem; }
    .stSpinner { color: #007bff; }
    </style>
    """, unsafe_allow_html=True)

st.title("📊 EquityLens AI: Financial Insights")

# --- Session State Initialization ---
# Initialize chat history, retriever, and engine only once per session
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None

if "retriever" not in st.session_state:
    st.session_state.retriever = None

# --- Sidebar: User Controls & Info ---
with st.sidebar:
    st.header("📂 Document Center")
    uploaded_file = st.file_uploader("Upload SEC 10-K (PDF)", type="pdf")
    
    # Action to clear chat memory
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
    
    st.divider()
    # Highlighting the model choice for transparency
    st.info("Core Model: **Llama-3.1-8b-instant**\n\nOptimized for Financial Retrieval.")

# --- PDF Ingestion & Processing Logic ---
if uploaded_file and st.session_state.rag_engine is None:
    # Create a temporary directory to store the uploaded file
    if not os.path.exists("./temp"): 
        os.makedirs("./temp")
        
    file_path = os.path.join("./temp", uploaded_file.name)
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner("🧠 Analyzing Financial Structure and Cleaning Data..."):
        # 1. Clean and Structure the PDF text
        cleaned_data = get_final_cleaned_data(file_path)
        
        # 2. Create the Vector Database (Granular Chunking)
        # Using the first 5 chars of filename for unique DB storage
        db_path = f"./db_{uploaded_file.name[:5]}"
        vector_db = create_vector_db(cleaned_data, persist_directory=db_path)
        
        # 3. Initialize Retriever and the RAG Chain
        st.session_state.retriever = vector_db.as_retriever(search_kwargs={"k": 5})
        st.session_state.rag_engine = build_rag_chain(st.session_state.retriever)
        
        st.success("✅ Document Ingested! You can now query the report.")

# --- Chat Interface & User Interaction ---

# Display chat history from session state
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Capture user input from the chat bar
query = st.chat_input("Ex: What are the specific models included in the iPhone 17 line?")

if query:
    # Check if a document has been processed
    if st.session_state.rag_engine is None:
        st.warning("⚠️ Please upload a financial report first.")
    else:
        # Add user question to history and UI
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # Generate the AI response using the RAG Engine
        with st.chat_message("assistant"):
            with st.spinner("🔍 Scanning Financial Records..."):
                try:
                    # Invoke the engine
                    result = st.session_state.rag_engine.invoke(query)
                    
                    # Logic to handle both dictionary and string outputs from the chain
                    if isinstance(result, dict):
                        answer = result.get('answer', 'No answer returned.')
                        sources = result.get('context', [])
                    else:
                        answer = result
                        sources = []

                    # Render the main response
                    st.markdown(answer)
                    
                    # Render Sources in an expandable box if they exist
                    if sources:
                        with st.expander("📍 View Document Evidence (Sources)"):
                            for i, doc in enumerate(sources):
                                section_name = doc.metadata.get('section', 'Relevant Section')
                                st.markdown(f"**[{i+1}] {section_name}**")
                                st.caption(f"Context Snippet: {doc.page_content[:200]}...")

                    # Save the assistant's response to history
                    st.session_state.messages.append({"role": "assistant", "content": answer})

                except Exception as e:
                    st.error(f"Error during inference: {str(e)}")