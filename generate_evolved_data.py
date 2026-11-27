"""Create Evol-Instruct-inspired variants using transparent rule-based transformations."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "dataset" / "cleaned_questions.csv"
OUTPUT = ROOT / "dataset" / "evolved_instructions.csv"

def evolve(row, variant):
    q = row["question"].strip()
    topic = row["topic"]
    subject = row["subject"]
    if variant == "analytical":
        instruction = f"Analyze the engineering significance of {topic} in {subject}. {q} Support your response with a clear explanation."
    elif variant == "scenario":
        instruction = f"Consider a realistic engineering scenario involving {topic} in {subject}. Apply the concept to the situation and answer: {q}"
    elif variant == "reasoning":
        instruction = f"Answer the following {subject} question about {topic}. Explain the key reasoning steps before giving a concise final answer: {q}"
    else:
        instruction = f"Explain the underlying concept of {topic} in {subject}, define important terms, and answer: {q}"
    return instruction

def main():
    if not SOURCE.exists():
        raise FileNotFoundError("Run: python prepare_data.py")
    df = pd.read_csv(SOURCE).fillna("")
    rows = []
    variants = ["analytical", "scenario", "reasoning", "conceptual"]
    for _, r in df.iterrows():
        for v in variants:
            rows.append({
                "subject": r.subject, "topic": r.topic, "difficulty": r.difficulty,
                "evolution_type": v, "instruction": evolve(r, v),
                "answer": r.answer
            })
    out = pd.DataFrame(rows).drop_duplicates(subset=["instruction"]).reset_index(drop=True)
    out.to_csv(OUTPUT, index=False)
    print(f"Created {len(out)} evolved instruction examples: {OUTPUT}")
    print("Method: analytical framing, scenario application, explicit reasoning request, and conceptual expansion.")
    print("These are rule-based Evol-Instruct-inspired transformations, not a reproduction of the original algorithm.")

if __name__ == "__main__":
    main()
