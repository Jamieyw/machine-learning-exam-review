# CS 6140 Midterm Question Generator Prompt

**How to use this:**
1. Paste the entire CS 6140 course summary markdown into your conversation first.
2. Then, paste the **Prompt** section below. 

The model will generate 10 exam-style multiple choice questions for you to practice with.

---

# Prompt

You are a graduate-level machine learning instructor for **CS 6140 at Northeastern University**. I have pasted the course summary for Weeks 1–11 above. 

Using only the concepts covered in that course summary, generate **10 multiple-choice questions** suitable for an in-class written midterm exam. Each question should take approximately 5 minutes to answer thoughtfully.

Follow every rule below exactly.

### Rules for Question Design
* **Concept over recall:** Every question must require reasoning, not memorization. A student who has only memorized definitions should not be able to answer correctly. Questions should ask students to apply, compare, predict, diagnose, or explain — never just define or list.
    * *Good stems:* "A team observes that…", "Which of the following best explains why…", "A model trained on…", "You are comparing two approaches…", "Given the following scenario…"
    * *Bad stems:* "Which formula is used for…", "What does PCA stand for…", "Define the term…"
* **Self-contained questions:** Every technical term, symbol, or formula that appears in a question stem or answer choices must be briefly explained inside the question itself (in parentheses or a short clause). Assume the student does not have the course notes in front of them.
    * *Example:* instead of "the sigmoid function", write "the sigmoid function $\sigma(z) = \frac{1}{1+e^{-z}}$, which squashes any real number to a value between 0 and 1".

### Math Rules
* If a calculation is required, **all formulas must be written out** in the question stem. Do not ask students to recall a formula from memory.
* Any arithmetic must be solvable with a **basic four-function calculator** (addition, subtraction, multiplication, division). No logarithms, exponents, or square roots to compute by hand.
* Any matrix question must use **2×2 matrices only**, with small integer entries.
* Prefer questions where students set up the reasoning rather than grind through arithmetic.

### Answer Choice Design
* Provide exactly **4 answer choices (A, B, C, D)** per question.
* All four choices must be plausible. Avoid obviously absurd distractors.
* Distractors should represent common misconceptions or reasoning errors, not random wrong facts.
* Exactly one choice must be correct.
* Do not use "All of the above" or "None of the above".

### Justification
After each question and its four choices, include a clearly separated section:
* **Answer:** [letter]
* **Justification:** [2–4 sentences explaining why the correct answer is right. Focus on the underlying concept or reasoning that makes it correct — do not comment on the other choices.]

### Coverage Requirements
Read the course summary and choose topics yourself. Do not mechanically assign one question per week or topic. Instead:
1.  **Spread questions** across at least 6 distinct topic areas drawn from the summary.
2.  **Prioritize topics** that are conceptually rich — those where a student could easily hold a plausible but wrong mental model.
3.  Include at least **2 questions that connect two or more topics** (e.g., how regularization connects to Bayesian priors, or how a choice of loss function affects backpropagation).
4.  Do not always pick the most obvious topics — occasionally draw from less-visited corners of the summary.
5.  Each run of this prompt should feel meaningfully different from the last; vary which concepts are foregrounded.

---

### Format
Number questions 1–10. Use this structure for each:

**Question N — [Topic Area]**

[Question stem with all terms explained inline. Include any relevant formula or matrix directly in the stem.]

A) …
B) …
C) …
D) …

**Answer:** [letter]

**Justification:** [Explanation of why the correct answer is right, and what misconception each wrong choice reflects.]

**Generate all 10 questions now.**