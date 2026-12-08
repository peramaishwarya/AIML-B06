import re

input_path = "data/extracted_text.txt"
output_path = "data/structured_text.txt"

with open(input_path, "r", encoding="utf-8") as file:
    text = file.read()

# Normalize Windows line endings
text = text.replace("\r\n", "\n")

# Fix words broken across lines
text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

# Remove excessive spaces within each line
lines = []

for line in text.split("\n"):
    line = re.sub(r"[ \t]+", " ", line).strip()

    if line:
        lines.append(line)

# Remove excessive consecutive blank lines
text = "\n".join(lines)

# Save structured text
with open(output_path, "w", encoding="utf-8") as file:
    file.write(text)

print("Structured text cleaning completed!")
print("Original characters:", len(open(input_path, encoding="utf-8").read()))
print("Structured characters:", len(text))
print("Text saved to:", output_path)