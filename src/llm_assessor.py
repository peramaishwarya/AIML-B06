
import ollama


def generate_novelty_analysis(candidate_text, retrieved_evidence):
    prompt = f"""
You are a research assistant helping researchers assess paper novelty.

CANDIDATE PAPER:
{candidate_text}

RETRIEVED REFERENCE EVIDENCE:
{retrieved_evidence}

Prepare a report with these sections:

1. Main contribution of the candidate paper
2. Similarities with existing research
3. Meaningful differences
4. Potential research gaps
5. Limitations and evidence requiring verification

Rules:
- Use only the supplied evidence.
- Do not invent facts, citations, or research gaps.
- Clearly distinguish evidence from assumptions.
- If evidence is insufficient, say so.
- Do not assign a novelty percentage.
- Require human expert verification.
"""

    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]