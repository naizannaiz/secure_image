import pypdf
import sys

def extract_text(pdf_path):
    try:
        with open(pdf_path, 'rb') as file:
            reader = pypdf.PdfReader(file)
            text = ""
            for page_num in range(min(15, len(reader.pages))): # read up to 15 pages
                page = reader.pages[page_num]
                text += f"--- Page {page_num + 1} ---\n"
                text += page.extract_text() + "\n"
            return text
    except Exception as e:
        return f"Error reading {pdf_path}: {e}"

if __name__ == '__main__':
    if len(sys.argv) > 1:
        print(extract_text(sys.argv[1]))
    else:
        print("Provide PDF path")
