import re
from langchain_community.document_loaders import UnstructuredPDFLoader

def load_and_structure_pdf(file_path):
    loader = UnstructuredPDFLoader(file_path, mode="elements", strategy="auto")
    elements = loader.load()
    
    structured_data = {}
    current_section = "Front_Matter"

    for el in elements:
        content = el.page_content
        category = el.metadata.get('category')
        if category == "Title" and re.match(r'ITEM\s+\d+[A-Z]?\.', content.upper()):
            current_section = content.strip()
            structured_data[current_section] = []
        else:
            if current_section in structured_data:
                structured_data[current_section].append(content)
    
    return {k: "\n".join(v) for k, v in structured_data.items()}

def power_cleaner(text):
    text = re.sub(r'Apple Inc\. \| 2025 Form 10-K \| \d+', '', text)
    text = re.sub(r'[®™©■□☒☐•●○*◦]', '', text)
    text = re.sub(r'\((\d[\d,.]*)\)', r'-\1', text) # 
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'\n\s*\n', '\n\n', text)
    return text.strip()

def get_final_cleaned_data(file_path):
    raw_sections = load_and_structure_pdf(file_path)
    return {title: power_cleaner(content) for title, content in raw_sections.items()}