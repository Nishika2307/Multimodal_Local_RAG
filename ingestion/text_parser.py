import fitz  # PyMuPDF
from docx import Document
import re

class TextParser:
    def __init__(self):
        pass

    def clean_text(self, text):
        """Removes extra whitespace and special symbols."""
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def parse_pdf(self, file_path):
        text = ""
        with fitz.open(file_path) as doc:
            for page in doc:
                text += page.get_text()
        return self.clean_text(text)

    def parse_docx(self, file_path):
        doc = Document(file_path)
        text = "\n".join([para.text for para in doc.paragraphs])
        return self.clean_text(text)