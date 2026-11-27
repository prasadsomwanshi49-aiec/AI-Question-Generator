"""Generate outputs for both models and collect human rubric scores."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from generate_questions import generate

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "cleaned_questions.csv"
RESULTS = ROOT / "results"
FIELDS = ["relevance_score","difficulty_score","correctness_score"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if not DATA.exists():
        raise FileNotFoundError("Run python prepare_data.py first.")
    df = pd.read_csv(DATA).sample(min(args.samples, len(pd.read_csv(DATA))), random_state=42)
    rows = []
    for i, r in df.reset_index(drop=True).iterrows():
        prompt_topic = r["topic"]
        for model_name, adapter in [("base", False), ("lora", True)]:
            try:
                output = generate(r["subject"], prompt_topic, r["difficulty"], 1,
                                  use_adapter=adapter, max_new_tokens=args.max_new_tokens)
            except Exception as exc:
                output = f"GENERATION_ERROR: {exc}"
            rows.append({
                "sample_id": i, "model": model_name, "subject": r["subject"],
                "topic": r["topic"], "requested_difficulty": r["difficulty"],
                "reference_question": r["question"], "reference_answer": r["answer"],
                "generated_output": output,
                "relevance_score": "", "difficulty_score": "", "correctness_score": "",
                "reviewer_notes": ""
            })
    result = pd.DataFrame(rows)
    out = RESULTS / "evaluation_scores.csv"
    result.to_csv(out, index=False)
    print(f"Generated evaluation file: {out}")
    print("Human scoring required: enter integer scores 1-5 in the three score columns.")
    print("1=Poor, 2=Weak, 3=Acceptable, 4=Good, 5=Excellent.")
    print("Then run: python evaluate_model.py --summarize")

    # Summarize only after human scores have been entered.
    if False:
        pass

def summarize():
    path = RESULTS / "evaluation_scores.csv"
    if not path.exists():
        raise FileNotFoundError("Run evaluation generation first.")
    df = pd.read_csv(path)
    for col in FIELDS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    summary = df.groupby("model")[FIELDS].mean().round(2)
    summary.to_csv(RESULTS / "model_comparison.csv")
    if summary.notna().any().any():
        ax = summary.plot(kind="bar", ylim=(0,5), ylabel="Mean human score (1-5)", rot=0)
        ax.set_title("Base vs LoRA: Human Evaluation")
        plt.tight_layout()
        plt.savefig(RESULTS / "model_comparison.png", dpi=160)
        plt.close()
    print(summary)
    print(f"Saved summary: {RESULTS / 'model_comparison.csv'}")

if __name__ == "__main__":
    import sys
    if "--summarize" in sys.argv:
        summarize()
    else:
        main()
