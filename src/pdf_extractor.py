import pymupdf
import os

pdf_path = "data/sample_paper.pdf"
output_path = "data/extracted_text.txt"

document = pymupdf.open(pdf_path)

full_text = ""

for page in document:
    full_text += page.get_text()

document.close()

os.makedirs("data", exist_ok=True)

with open(output_path, "w", encoding="utf-8") as file:
    file.write(full_text)

print("PDF extracted successfully!")
print("Number of characters:", len(full_text))
print("Text saved to:", output_path)