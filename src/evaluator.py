import os
from langchain_groq import ChatGroq

def evaluate_with_judge(query, retrieved_docs, ai_response):
    GROQ_KEY = os.getenv("GROQ_API_KEY")
    judge_llm = ChatGroq(model_name="llama-3.3-70b-versatile", groq_api_key=GROQ_KEY, temperature=0)
    
    eval_template = """
    You are a Senior Financial Auditor. Rate the RAG system's output (1-10):
    
    Context: {context}
    Question: {query}
    AI Answer: {response}
    
    Evaluate:
    1. Faithfulness: No hallucinations.
    2. Numerical Accuracy: Correct figures.
    3. Professionalism: Expert tone.
    """
    
    context_text = "\n".join([doc.page_content for doc in retrieved_docs])
    full_eval_prompt = eval_template.format(context=context_text, query=query, response=ai_response)
    
    return judge_llm.invoke(full_eval_prompt).content