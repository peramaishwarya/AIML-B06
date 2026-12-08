import json

input_path = "data/sections.json"
output_path = "data/chunks.json"

CHUNK_SIZE = 1000
OVERLAP = 200

with open(input_path, "r", encoding="utf-8") as file:
    sections = json.load(file)

chunks = []
chunk_id = 0

for section_name, section_data in sections.items():

    text = section_data["text"]

    start = 0

    while start < len(text):

        end = start + CHUNK_SIZE

        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                "chunk_id": chunk_id,
                "section": section_name,
                "text": chunk_text
            })

            chunk_id += 1

        start += CHUNK_SIZE - OVERLAP

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(chunks, file, indent=4, ensure_ascii=False)

print("Chunking completed!")
print("Total chunks:", len(chunks))
print("Chunk size:", CHUNK_SIZE)
print("Overlap:", OVERLAP)
print("Chunks saved to:", output_path)