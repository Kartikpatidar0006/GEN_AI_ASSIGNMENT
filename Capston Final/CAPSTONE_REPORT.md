# CAPSTONE: Generative AI Creative Solution
**K.R. Mangalam University / MCA — ETMMGA304 Laboratory Manual (Pages 15–16)**  
**Project Title:** Beginner Study Tip Generator Using Last-Block Fine-Tuned GPT-2  
**Student Name:** Kartik | **Roll Number:** 2501940026  

---

## Stage 1: Define the Problem

**User Problem & Success Criteria:**  
Beginner computer science and mathematics students often know the name of a topic they need to revise—such as *recursion*, *vectors*, or *Pythagoras theorem*—but do not know what small first exercise to perform with pen, paper, or code. Our solution provides a lightweight **Study Tip Generator** that returns **one short, beginner-friendly, actionable study tip** for any entered topic, framed as an instructor-reviewed learning aid. Success criteria were fixed prior to training and evaluation: every output across at least **10 unseen held-out topics** is scored from `0` to `2` on **Relevance**, **Readability**, and **Usefulness** (total out of `6`), and the adapted model must achieve a **higher mean total score** than the base GPT-2 model under identical greedy decoding, with at least one documented failure analysis and explicit conditions for classroom use.

---

## Stage 2: Prepare Data, Source & Permissions

- **Dataset Source:** 24 original beginner CS and mathematics topic–tip pairs authored by Kartik specifically for this capstone lab (no external copyrighted textbooks, web scrapes, or student PII).
- **Permissions & Licensing:** Self-authored academic classroom dataset with full student authorship permission for coursework evaluation and local demonstration; instructor approval is required before any downstream student deployment.
- **Train / Held-Out Split:** Stored reproducibly in `lab_outputs/dataset_split.json`:
  - **Training Set (`24` pairs):** `graphs`, `Python loops`, `fractions`, `sets`, `sorting`, `probability`, `stacks`, `queues`, `linked lists`, `functions`, `variables`, `arrays`, `strings`, `dictionaries`, `algebra`, `percentages`, `angles`, `mean and median`, `logic gates`, `SQL select`, `binary numbers`, `exceptions`, `file handling`, `recursion basics`.
  - **Held-Out Evaluation Set (`10` unseen topics):** `recursion`, `matrices`, `binary search`, `trees`, `hash tables`, `derivatives`, `big-O notation`, `vectors`, `database normalization`, `Pythagoras theorem`.
- **Overlap Audit:** Exact topic-string overlap between `train` and `held_out` is **0**. One training item (`recursion basics`) shares the root word `"recursion"` with held-out `recursion`; empirical testing confirmed no memorization occurred because the adapted model still omitted base-case advice and scored `0/2` Relevance on `recursion`. (Future clean re-runs can replace `recursion basics` with `conditional statements` for zero stem overlap.)

---

## Stage 3: Adapt the Model (Lab 3 Workflow)

- **Base Model:** `openai-community/gpt2` (`124M` parameters, `12` Transformer blocks, `tokenizer.pad_token = tokenizer.eos_token`).
- **Parameter-Efficient Adaptation:** All model weights were frozen (`requires_grad_(False)`) except the **final Transformer block (`transformer.h[-1]`)**, matching Lab 3.
- **Formatting & Loss Masking:** Each pair was formatted as:
  `Topic: {topic}\nStudy tip: {tip}<|endoftext|>`
  Prompt tokens (`Topic: ...\nStudy tip:`) were masked with `-100` in `labels` so cross-entropy loss trained the model solely on generating the study tip and stopping cleanly at `<|endoftext|>`.
- **Hyperparameters:** `epochs = 5`, `optimizer = AdamW`, `lr = 5e-5`, per-epoch deterministic shuffling with `SEED = 42`, batch size `1` (online per-example updates).
- **Training Loss Log (`lab_outputs/training_log.csv`):**

| Epoch | Mean Training Loss |
|---:|---:|
| 1 | 4.5378 |
| 2 | 4.1806 |
| 3 | 3.9849 |
| 4 | 3.8797 |
| 5 | 3.4784 |

Loss dropped monotonically from `4.5378` to `3.4784` (`-23.3%`), confirming the single unfrozen block adapted to the concise single-sentence study-tip structure.

---

## Stage 4: Evaluate Base vs. Adapted Models

Both **Base GPT-2** and **Adapted GPT-2 (`lab_outputs/study_tip_gpt2`)** were evaluated on the exact same **10 held-out prompts** using identical greedy decoding (`do_sample=False`, `max_new_tokens=45`). Each output was scored using the manual's rubric: `0` = poor, `1` = partial, `2` = strong.

### Mean Summary Scores

| Criterion | Base GPT-2 | Adapted GPT-2 | Delta (Adapted − Base) |
|---|---:|---:|---:|
| Mean Relevance (0–2) | 0.60 | 0.70 | +0.10 |
| Mean Readability (0–2) | 0.30 | 1.50 | +1.20 |
| Mean Usefulness (0–2) | 0.00 | 0.20 | +0.20 |
| **Mean Total (0–6)** | **0.90** | **2.40** | **+1.50** |

Adapted GPT-2 scored **higher than Base on 8/10 topics** and **tied on 2/10** (`hash tables`, `database normalization`), with **0 regressions**.

### Complete Held-Out Evaluation Record (`lab_outputs/heldout_outputs.csv`)

| Topic | Model | Output Excerpt | Rel | Read | Use | Total (/6) | Review Notes |
|---|---|---|---:|---:|---:|---:|---|
| recursion | Base | `Use the recursion keyword... class Recursion { public: Recursion(int i)...` | 1 | 0 | 0 | **1** | Invents bogus `recursion` keyword; truncated malformed code. |
| recursion | Adapted | `Write a function that takes a list of values and returns a list of values.` | 0 | 2 | 0 | **2** | **Failure Analysis:** Fluent style, but omits recursion & base cases completely. |
| matrices | Base | `Use the matrices to create a matrix of the same size as the input... (repeats)` | 1 | 0 | 0 | **1** | Phrase repetition loop; cuts off mid-sentence. |
| matrices | Adapted | `Write a matrix and check the return value.` | 1 | 2 | 0 | **3** | Concise and readable, though treats a matrix like a function call. |
| binary search | Base | `Use the search box to find the search term... Study tip: Use the search box...` | 0 | 0 | 0 | **0** | Confuses algorithm with web search bar; repeats prompt 3 times. |
| binary search | Adapted | `Use the search box at the top of the page to find the search term.` | 0 | 2 | 0 | **2** | Stops prompt repetition, but still retains website search-box sense. |
| trees | Base | `1. Use a tree-growing kit. 2. Use a tree-growing kit that is easy to` | 0 | 1 | 0 | **1** | Misinterprets CS trees as botanical gardening; truncates. |
| trees | Adapted | `Use a tree as a base for your tree.` | 1 | 1 | 0 | **2** | Avoids gardening drift, but circular tautology gives no study action. |
| hash tables | Base | `Use the hash table to find the most common hash tables. The hash table is...` | 1 | 1 | 0 | **2** | Mentions data storage, but conflates with SQL tables and repeats. |
| hash tables | Adapted | `Use the hash table to find the hash table for your table.` | 1 | 1 | 0 | **2** | Concise, yet circular phrasing fails to teach hashing/buckets. |
| derivatives | Base | `...look at the derivatives market. Source: http://www.bibdsl.co.uk/...` | 0 | 1 | 0 | **1** | Confuses calculus with financial derivatives; emits random URL. |
| derivatives | Adapted | `Use a small amount of the money to buy a small amount of derivatives.` | 0 | 2 | 0 | **2** | Clean imperative format, yet still wrong domain (finance vs. calculus). |
| big-O notation | Base | `Use the following notation to write the following: A = A + B (x5)` | 0 | 0 | 0 | **0** | Immediate five-line `A = A + B` degenerate loop. |
| big-O notation | Adapted | `Write a small number in front of each letter and write the number...` | 0 | 1 | 0 | **1** | Single line, but factually wrong rule and internal clause repetition. |
| vectors | Base | `vector<int> v = new Vector<int>(); ... Example` | 1 | 0 | 0 | **1** | Mixed invalid C++/Java snippet; truncated. |
| vectors | Adapted | `Use the vector to find the nearest point.` | 1 | 2 | 1 | **4** | Clean, concise tip grounded in a valid geometric/vector application. |
| database normalization | Base | `Use the "normalize" command to normalize a database... (repeats)` | 1 | 0 | 0 | **1** | Hallucinates non-existent `"normalize"` command; repetitive. |
| database normalization | Adapted | `Use the table below... Field Name Description Date of Publication (repeats)` | 1 | 0 | 0 | **1** | Collapses into `"Date of Publication"` repetition loop. |
| Pythagoras theorem | Base | `Use the Pythagorean theorem to prove that the Pythagorean theorem is true...` | 1 | 0 | 0 | **1** | Circular tautology + repeated `"Study tip:"` prompt echo. |
| Pythagoras theorem | Adapted | `Write down the theorem and write down the proof.` | 2 | 2 | 1 | **5** | Strongest adapted output: relevant, fluent, valid starting action. |

### Failure Analysis (Required Weak Output Review)

- **Primary Failure Case (`recursion` — Adapted, `2/6`):**  
  - *Observed output:* `"Write a function that takes a list of values and returns a list of values."`  
  - *What went wrong:* Fine-tuning only `transformer.h[-1]` on 24 short pairs taught GPT-2 the surface pattern of beginner coding instructions (`"Write a function..."`), but 5 epochs at `lr=5e-5` on one block lacked capacity to inject domain knowledge about self-referential calls or base cases. Even with `"recursion basics"` present in training, the model defaulted to a generic Python list-function pattern, scoring `0/2` on Relevance and `0/2` on Usefulness.  
- **Secondary Failure Case (`database normalization` — Adapted, `1/6`, and `binary search` / `derivatives` — `2/6`):**  
  - *What went wrong:* Multi-word or polysemous technical terms triggered pretraining web/finance priors (`"Date of Publication"`, `"search box"`, `"buy a small amount of derivatives"`), because frozen blocks `h[0..10]` still steer early semantic disambiguation.  
- **How a Human Reviewer Handles These Outputs:**  
  1. Reject or rewrite off-topic/repetitive tips before students ever see them (e.g., replace the `recursion` output with `"Write a base case first, then trace one recursive call on a small input"`).  
  2. Flag polysemous terms (`derivatives` -> `calculus derivatives`, `trees` -> `binary trees`) in the UI or prompt wrapper so domain ambiguity is resolved.

### Conditions for Use

1. **Instructor-in-the-Loop Gate:** Outputs are **draft suggestions for instructor review only**, never unmoderated student advice.
2. **Scope Restriction:** Suitable only for single-line conceptual starter prompts in introductory CS/math; unsuitable for syntax, proofs, or safety-critical instructions.
3. **Explicit Topic Framing:** Users should supply unambiguous academic topics (e.g., `"calculus derivatives"` rather than `"derivatives"`).

---

## Stage 5: Demonstration, Ethics, Disclosure & Viva Preparation

### Demonstration Interface (`app.py`) & Verification Checks

The Streamlit application (`streamlit run app.py`) loads `lab_outputs/study_tip_gpt2/` locally and runs greedy generation (`do_sample=False`, `max_new_tokens=45`):
1. **Empty Topic Check:** Clicking `Generate` on an empty/whitespace topic triggers `st.warning("Enter a study topic first.")` and halts generation.
2. **Two Held-Out Topics Check:** `Pythagoras theorem` returns `"Write down the theorem and write down the proof."` (`5/6`), and `vectors` returns `"Use the vector to find the nearest point."` (`4/6`), both concise and readable.
3. **Weak Output Check:** Entering `recursion` returns a generic list-function tip (`2/6`), demonstrating why the UI includes mandatory disclosure captions (`"AI-generated study tips for instructor review."` and `"AI-generated text. Review before sharing with students."`).

### Privacy, Bias & Limitations

- **Privacy:** The training dataset contains zero personal or student-identifiable data, and inference runs 100% locally without calling external APIs. Users are instructed not to type student names or private records into the topic box.
- **Bias & Domain Drift:** Pretrained GPT-2 carries web-text frequency biases—defaulting `"trees"` toward gardening, `"binary search"` toward website search bars, and `"derivatives"` toward finance—which can mislead beginners if unreviewed.
- **Limitations:** Training only `transformer.h[-1]` on 24 pairs for 5 epochs improves surface formatting (`Readability: 0.30 -> 1.50/2`) and stops `<|endoftext|>` loops on most prompts, but cannot guarantee factual accuracy (`Usefulness: 0.20/2`) or prevent occasional token repetition (`database normalization`).

### Viva Questions & Concise Answers

1. **Why did you select this dataset and model?**  
   GPT-2 (`124M`) is compact, open-weights, runs locally on CPU for live Streamlit demos, and exposes clean Transformer blocks (`transformer.h[-1]`) matching Lab 3. A 24-pair self-authored beginner CS/math dataset ensures clean formatting, zero copyright issues, and controlled comparison against 10 unseen held-out topics.
2. **Which results show whether adaptation improved the outputs?**  
   Mean total score across the 10 held-out topics increased from **0.90 / 6** (Base) to **2.40 / 6** (Adapted), winning on **8/10** topics and tying on **2/10**. Training loss fell from `4.5378` to `3.4784`, and Readability rose from `0.30` to `1.50` out of `2` as prompt-echo loops disappeared—while low Usefulness (`0.20/2`) honestly reveals the limits of 1-block adaptation on 24 samples.
3. **What human review would you require before students use the app?**  
   An instructor must verify every tip for **topic accuracy** (catching finance/web-UI sense drift), **conceptual correctness** (rejecting tautologies or hallucinations), and **beginner clarity** before publishing it to a study guide or LMS.

---

## Technical References

- Hugging Face Transformers Text Generation: https://huggingface.co/docs/transformers/main_classes/text_generation
- OpenAI GPT-2 Model Card (`openai-community/gpt2`): https://huggingface.co/openai-community/gpt2
- Streamlit Documentation: https://docs.streamlit.io/
- ETMMGA304 Laboratory Manual (Lab 3 & Capstone Pages 15–16), K.R. Mangalam University
