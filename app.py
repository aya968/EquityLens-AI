import streamlit as st
import os
from dotenv import load_dotenv

# Import custom modules from the src folder
from src.processor import get_final_cleaned_data
from src.database import create_vector_db
from src.engine import build_rag_chain
from src.evaluator import evaluate_with_judge  # Import the evaluation logic

# Load API Keys from .env file
load_dotenv()

# --- Page Configuration ---
st.set_page_config(
    page_title="EquityLens AI", 
    layout="wide", 
    page_icon="📊"
)

# Custom CSS for a professional and modern look
st.markdown("""
    <style>
    .stChatMessage { border-radius: 15px; margin-bottom: 10px; }
    .source-box { background-color: #f0f2f6; padding: 10px; border-radius: 5px; font-size: 0.8rem; }
    .eval-box { border-left: 5px solid #007bff; background-color: #f8f9fa; padding: 15px; margin-top: 10px; color: #1a1a1a; }
    .stSpinner { color: #007bff; }
    </style>
    """, unsafe_allow_html=True)

st.title("📊 EquityLens AI: Financial Insights")

# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None

if "retriever" not in st.session_state:
    st.session_state.retriever = None

# --- Sidebar: User Controls & System Info ---
with st.sidebar:
    st.header("📂 Document Center")
    uploaded_file = st.file_uploader("Upload SEC 10-K (PDF)", type="pdf")
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
    
    st.divider()
    st.info("Core Model: **Llama-3.1-8b**\n\nAudit Model: **Llama-3.3-70b**")

# --- PDF Ingestion & Processing Logic ---
if uploaded_file and st.session_state.rag_engine is None:
    if not os.path.exists("./temp"): 
        os.makedirs("./temp")
        
    file_path = os.path.join("./temp", uploaded_file.name)
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner("🧠 Analyzing Financial Structure and Cleaning Data..."):
        # 1. Clean and Structure PDF
        cleaned_data = get_final_cleaned_data(file_path)
        
        # 2. Create Vector DB
        db_path = f"./db_{uploaded_file.name[:5]}"
        vector_db = create_vector_db(cleaned_data, persist_directory=db_path)
        
        # 3. Build RAG Chain
        st.session_state.retriever = vector_db.as_retriever(search_kwargs={"k": 5})
        st.session_state.rag_engine = build_rag_chain(st.session_state.retriever)
        
        st.success("✅ Document Ingested Successfully!")

# --- Chat Interface ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

query = st.chat_input("Ex: What are the primary risk factors in Item 1A?")

if query:
    if st.session_state.rag_engine is None:
        st.warning("⚠️ Please upload a financial report first.")
    else:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            # 1. Generate RAG Answer
            answer_placeholder = st.empty()
            with st.spinner("🔍 Scanning Financial Records..."):
                try:
                    result = st.session_state.rag_engine.invoke(query)
                    answer = result if isinstance(result, str) else result.get('answer', '')
                    answer_placeholder.markdown(answer)
                    
                    # 2. Real-time Audit (The Fix: Calling it explicitly here)
                    with st.expander("⚖️ AI Audit & Quality Report", expanded=True):
                        audit_placeholder = st.empty()
                        with st.spinner("Auditor is reviewing the response..."):
                            # Get relevant docs for the judge
                            docs = st.session_state.retriever.invoke(query)
                            # Run evaluation
                            eval_report = evaluate_with_judge(query, docs, answer)
                            # Render report
                            audit_placeholder.markdown(f"<div class='eval-box'>{eval_report}</div>", unsafe_allow_html=True)
                    
                    # 3. Sources
                    with st.expander("📍 View Document Evidence"):
                        sources = st.session_state.retriever.invoke(query)
                        for i, doc in enumerate(sources):
                            st.markdown(f"**[{i+1}] {doc.metadata.get('section', 'Source')}**")
                            st.caption(f"{doc.page_content[:200]}...")

                    st.session_state.messages.append({"role": "assistant", "content": answer})

                except Exception as e:
                    st.error(f"Analysis Error: {str(e)}")