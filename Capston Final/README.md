# Capstone: Generative AI Creative Solution — Study Tip Generator

**Course:** ETMMGA304 / Generative AI Laboratory (K.R. Mangalam University / MCA)  
**Student:** Kartik | **Roll Number:** 2501940026  

---

## Project Overview

This capstone builds and evaluates a **Study Tip Generator** that gives beginners one short, actionable study tip for a topic they enter. Following the Lab 3 workflow (`Define -> Prepare data -> Adapt model -> Evaluate -> Demonstrate`), the project freezes all weights of `openai-community/gpt2` except the **last Transformer block (`transformer.h[-1]`)**, trains on 24 student-authored topic-tip pairs with prompt tokens masked (`-100`), evaluates Base vs. Adapted outputs on **10 held-out topics**, and deploys the adapted model in a local Streamlit interface (`app.py`) with mandatory human-review disclosures.

---

## Folder Structure

```text
Capston Final/
├── app.py                        # Streamlit demonstration app
├── capstone_study_tip_gpt2.ipynb # Source notebook (Colab + local reproducible workflow)
├── evaluate_capstone.py          # Offline verification, scoring validation, and chart generator
├── requirements.txt              # Python package dependencies
├── README.md                     # Setup and run instructions (this file)
├── CAPSTONE_REPORT.md            # Complete written capstone report and Viva Q&A
├── Capstone project.pdf          # Formatted PDF submission report
└── lab_outputs/
    ├── dataset_split.json        # 24 train pairs, 10 held-out topics, source & permissions
    ├── training_log.csv          # Epoch-by-epoch mean training loss
    ├── training_loss.png         # Loss curve plot
    ├── heldout_outputs.csv       # Base & Adapted outputs, 0-2 scores, totals, and review notes
    ├── evaluation_summary.json   # Computed evaluation statistics
    ├── evaluation_comparison.png # Visual score comparison chart
    └── study_tip_gpt2/           # Exported fine-tuned GPT-2 checkpoint
```

---

## How to Run Locally (Windows PowerShell)

### 1. Install Dependencies (if not already installed)

```powershell
cd "D:\GEN_AI_WORK_COLLEGE\Capston Final"
pip install -r requirements.txt
```

### 2. Run the Streamlit Demonstration App

Make sure you run Streamlit **inside** the `Capston Final` folder (or pass the full path to `app.py`):

```powershell
cd "D:\GEN_AI_WORK_COLLEGE\Capston Final"
streamlit run app.py
```

Streamlit will open in your browser at `http://localhost:8501`.

**Demonstration Checks to try in the UI:**
1. Click **Generate** with an empty input -> verify warning: `"Enter a study topic first."`
2. Try two held-out topics -> e.g., `Pythagoras theorem` and `vectors` -> verify concise, readable study tips appear with the review disclosure caption.
3. Try a weak/failure case -> e.g., `recursion` or `database normalization` -> observe why an instructor must review outputs before sharing with students.

### 3. Verify Dataset Split, Checkpoint & Evaluation Metrics Offline

```powershell
cd "D:\GEN_AI_WORK_COLLEGE\Capston Final"
python evaluate_capstone.py
```

This checks zero exact train/held-out overlap, runs greedy inference from `lab_outputs/study_tip_gpt2/`, verifies all 10 held-out outputs match `lab_outputs/heldout_outputs.csv`, validates 0–2 scores, and regenerates `lab_outputs/evaluation_summary.json` and `lab_outputs/evaluation_comparison.png`.

---

## How to Reproduce Training from Scratch (Google Colab / Online GPU)

1. Open `capstone_study_tip_gpt2.ipynb` in Google Colab (select **T4 GPU** runtime) or Jupyter Lab with internet access.
2. Run all cells from top to bottom (`Runtime -> Run all`).
3. The notebook downloads `openai-community/gpt2`, executes the 5-epoch last-block adaptation (`lr=5e-5`, `seed=42`, prompt masked with `-100`), generates raw Base and Adapted outputs on all 10 held-out topics, saves `lab_outputs/study_tip_gpt2/`, and writes logs/charts into `lab_outputs/`.
4. Download `lab_outputs/` and place it beside `app.py` before running `streamlit run app.py`.

---

## Key Results Summary

| Metric (10 Held-Out Topics) | Base GPT-2 | Adapted GPT-2 (`study_tip_gpt2`) | Delta |
|---|---:|---:|---:|
| Mean Relevance (0–2) | 0.60 | 0.70 | +0.10 |
| Mean Readability (0–2) | 0.30 | 1.50 | +1.20 |
| Mean Usefulness (0–2) | 0.00 | 0.20 | +0.20 |
| **Mean Total (0–6)** | **0.90** | **2.40** | **+1.50** |

Adapted GPT-2 outperformed Base GPT-2 on **8 / 10** held-out topics and tied on **2 / 10** (`hash tables`, `database normalization`). The main gain came from learning concise single-sentence study-tip formatting and stopping prompt-echo loops, while ambiguous terms (`derivatives`, `binary search`) and complex concepts (`recursion`, `database normalization`) motivate mandatory instructor review before student use.
