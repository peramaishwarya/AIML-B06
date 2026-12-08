import re
import json

input_path = "data/structured_text.txt"
output_path = "data/sections.json"

with open(input_path, "r", encoding="utf-8") as file:
    lines = file.readlines()

section_patterns = {
    "abstract": r"^(abstract)$",
    "introduction": r"^(?:\d+\.?\s*)?introduction$",
    "related_work": r"^(?:\d+\.?\s*)?(?:related work|literature review|background)$",
    "methodology": r"^(?:\d+\.?\s*)?(?:methodology|methods|method|proposed approach)$",
    "experiments": r"^(?:\d+\.?\s*)?(?:experiments|experimental setup)$",
    "results": r"^(?:\d+\.?\s*)?results$",
    "discussion": r"^(?:\d+\.?\s*)?discussion$",
    "conclusion": r"^(?:\d+\.?\s*)?(?:conclusion|conclusions)$",
    "references": r"^(?:\d+\.?\s*)?references$"
}

detected_sections = {}

current_section = None

for line in lines:
    line = line.strip()

    if not line:
        continue

    matched_section = None

    for section_name, pattern in section_patterns.items():
        if re.match(pattern, line, re.IGNORECASE):
            matched_section = section_name
            break

    if matched_section:
        current_section = matched_section

        if current_section not in detected_sections:
            detected_sections[current_section] = []
    else:
        if current_section:
            detected_sections[current_section].append(line)

sections = {}

for section_name, content in detected_sections.items():
    sections[section_name] = {
        "found": True,
        "text": " ".join(content)
    }

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(sections, file, indent=4, ensure_ascii=False)

print("Section content extraction completed!")

print("\nExtracted sections:")

for section_name, details in sections.items():
    print(f"✓ {section_name}: {len(details['text'])} characters")

print("\nSection data saved to:", output_path)