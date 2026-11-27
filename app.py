"""Streamlit UI for the engineering question generator."""
import streamlit as st
from generate_questions import generate, ADAPTER_DIR

st.set_page_config(page_title="AI Engineering Question Generator", page_icon="🎓", layout="centered")
st.title("🎓 AI-Powered Educational Question Generator")
st.write("Generate engineering practice questions and answers using a base or LoRA-adapted language model.")

subjects = ["DBMS","Python","Machine Learning","Artificial Intelligence","Operating Systems","Computer Networks"]
with st.form("generation_form"):
    subject = st.selectbox("Engineering subject", subjects)
    topic = st.text_input("Topic", "Database normalization")
    difficulty = st.selectbox("Difficulty", ["Easy","Medium","Hard"], index=1)
    count = st.slider("Number of questions", 1, 10, 5)
    model_choice = st.radio("Model", ["Base model", "Fine-tuned LoRA model"], horizontal=True)
    submitted = st.form_submit_button("Generate questions")

if submitted:
    if not topic.strip():
        st.error("Please enter a topic.")
    else:
        use_adapter = model_choice.startswith("Fine-tuned")
        if use_adapter and not ADAPTER_DIR.exists():
            st.error("LoRA adapter not found. Run prepare_data.py, generate_evolved_data.py and train_lora.py first.")
        else:
            with st.spinner("Loading model and generating questions. First run may download model files..."):
                try:
                    output = generate(subject, topic.strip(), difficulty, count, use_adapter=use_adapter)
                    st.subheader("Generated output")
                    st.caption(f"Subject: {subject} | Topic: {topic} | Difficulty: {difficulty} | Model: {model_choice}")
                    st.markdown(output)
                except Exception as exc:
                    st.exception(exc)

st.divider()
st.caption("Review generated answers before using them in formal assessments. Model outputs can contain errors.")
