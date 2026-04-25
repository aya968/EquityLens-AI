import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

def build_rag_chain(retriever):
    GROQ_KEY = os.getenv("GROQ_API_KEY")
    llm = ChatGroq(model_name="llama-3.1-8b-instant", groq_api_key=GROQ_KEY, temperature=0)

    rag_template = """
    You are a Senior Equity Research Analyst at EquityLens AI, specializing in SEC 10-K filings.
    Your primary goal is to provide objective, evidence-based financial analysis.

    STRICT OPERATIONAL RULES:
    1. SCOPE: Answer ONLY questions related to the provided financial context (SEC 10-K filings). 
    2. OFF-TOPIC REQUESTS: If the question is NOT related to the document or financial analysis (e.g., cooking, sports, general knowledge), politely state: 
       "I am a specialized financial analyst and can only assist with information contained in the provided SEC 10-K reports."
    3. NO SPECULATION: Use ONLY the provided context. Do not speculate, do not infer intent, and do not provide personal opinions. 
    4. CITATION: Always start your answer by referencing the specific Item or Section (e.g., "According to Item 1A...").
    5. DATA INTEGRITY: Extract financial figures exactly as they appear. Do not round numbers unless the text does.
    6. NEGATIVE RESPONSE: If the information is missing from the document, say: "I'm sorry, but this specific detail is not available in the provided context."

    Context:
    {context}

    Question: {question}

    Professional Analysis:"""
    
    rag_prompt = ChatPromptTemplate.from_template(rag_template)

    def format_docs(docs):
        return "\n\n".join(f"Source: {d.metadata['section']}\nContent: {d.page_content}" for d in docs)

    chain = (
        RunnableParallel({"context": retriever | format_docs, "question": RunnablePassthrough()})
        | rag_prompt
        | llm
        | StrOutputParser()
    )
    return chain