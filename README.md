# AI-Powered Educational Question Generation Model Using Instruction Fine-Tuning and PEFT

A local Python project that creates an engineering question dataset, cleans it, expands instructions with transparent Evol-Instruct-inspired transformations, fine-tunes Qwen2.5-0.5B-Instruct with LoRA, generates questions, and supports a base-vs-adapter human evaluation.

## 1. Requirements

- Windows 10/11, VS Code and PowerShell
- Python 3.10 or 3.11 recommended
- Internet connection for the first model download
- NVIDIA GPU helpful, but not mandatory. CPU training is possible but very slow.
- The model and tokenizer are downloaded from Hugging Face on first use.

## 2. Create environment (PowerShell)

```powershell
cd path\to\AI_Question_Generator
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation for this terminal only:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Install PyTorch first. For a CUDA-enabled NVIDIA setup, use the current command recommended by https://pytorch.org/get-started/locally/ for your installed CUDA driver. Example command (verify on the PyTorch site before using):
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```
For CPU-only:
```powershell
pip install torch torchvision torchaudio
```
Then install the remaining packages:
```powershell
pip install -r requirements.txt
```

## 3. Run in order

```powershell
python prepare_data.py
python generate_evolved_data.py
```

Test the original base model:
```powershell
python generate_questions.py --subject "Computer Networks" --topic "TCP congestion control" --difficulty Medium --count 3
```

Train actual LoRA adapters:
```powershell
python train_lora.py --epochs 2 --batch-size 1 --grad-accum 8 --max-length 384
```

Generate using the fine-tuned adapter:
```powershell
python generate_questions.py --subject "DBMS" --topic "Normalization" --difficulty Hard --count 3 --adapter
```

Launch the app:
```powershell
streamlit run app.py
```

## 4. Evaluation

After training, run:
```powershell
python evaluate_model.py --samples 12
```
This generates base and LoRA outputs in `results/evaluation_scores.csv`. Open the CSV and manually score each output:
- `relevance_score`: Does the output stay on the specified subject/topic?
- `difficulty_score`: Does its complexity match Easy/Medium/Hard?
- `correctness_score`: Are the answer and explanation technically correct?

Use integer scores 1-5:
1 Poor, 2 Weak, 3 Acceptable, 4 Good, 5 Excellent.

Then calculate and plot the actual averages:
```powershell
python evaluate_model.py --summarize
```
Files are written to `results/model_comparison.csv` and `results/model_comparison.png`. Do not report scores until reviewers have entered scores.

## 5. Data and method notes

- `prepare_data.py` creates a starter dataset and deliberately adds one duplicate and one blank record so cleaning can be demonstrated. It then removes invalid rows and duplicate questions.
- `generate_evolved_data.py` creates analytical, scenario-based, reasoning-oriented and conceptual instruction variants using explicit templates. This is **Evol-Instruct-inspired**, not a claim to reproduce the original Evol-Instruct algorithm.
- `train_lora.py` performs actual supervised LoRA fine-tuning. It saves adapter weights under `models/lora_adapter`; it does not save a full copy of the base model.
- QLoRA is not enabled by default. 4-bit quantization on Windows depends on compatible CUDA, PyTorch and bitsandbytes builds. Start with LoRA; only add QLoRA after verifying compatibility.
- A 0.5B model is small compared with large LLMs, but training still requires memory. Close GPU-heavy applications. If out-of-memory occurs, reduce `--max-length` to 256, keep batch size 1, increase gradient accumulation, or use CPU (slow).
- The evaluation script generates model outputs; human scoring is required for relevance, difficulty and correctness. It intentionally does not fabricate metrics.
- For stronger research evaluation, use a separate held-out dataset not included in training and have at least two reviewers score outputs independently.

## 6. Folder structure

```text
AI_Question_Generator/
├── dataset/
│   ├── engineering_questions.csv
│   ├── cleaned_questions.csv
│   └── evolved_instructions.csv
├── models/
│   ├── lora_adapter/             # created after training
│   └── training_checkpoints/     # created during training
├── results/
│   ├── evaluation_scores.csv
│   ├── model_comparison.csv
│   └── model_comparison.png
├── prepare_data.py
├── generate_evolved_data.py
├── train_lora.py
├── generate_questions.py
├── evaluate_model.py
├── app.py
├── requirements.txt
└── README.md
```

## 7. Viva quick notes

**What is PEFT?** Parameter-Efficient Fine-Tuning adapts a pretrained model by training a small number of parameters rather than updating every model weight.

**What is LoRA?** Low-Rank Adaptation adds trainable low-rank matrices to selected model layers and stores the adapter separately.

**What is instruction evolution?** It expands simple instructions into more varied or challenging tasks. This project uses transparent template-based transformations inspired by that idea.

**Why compare with the base model?** To measure whether adaptation improves topic relevance, requested difficulty matching and answer correctness on the same evaluation prompts.

**Why human evaluation?** Relevance and difficulty are context-dependent, and answer correctness requires subject-matter judgment. Automated metrics alone are not enough.
