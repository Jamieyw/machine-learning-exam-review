# CS 6140 — Machine Learning: Exam Review & Study Guide

### Comprehensive Preparation for the April 6 Midterm

> **Exam format reminder:** Paper-based, written justification required. A correct answer with no justification earns **at most 3 points**. The justification is what is being tested.

---

# TABLE OF CONTENTS

1. [Week 1 — Foundations: Vectors, Similarity, Cost Functions](#1-week-1--foundations-vectors-similarity-cost-functions)
2. [Week 2 — Linear Algebra, Eigen-everything, Covariance](#2-week-2--linear-algebra-eigen-everything-covariance)
3. [Week 3 — PCA and K-Means](#3-week-3--pca-and-k-means)
4. [Week 4 — Probability, Distributions, Bayes' Theorem](#4-week-4--probability-distributions-bayes-theorem)
5. [Week 5 — Logistic Regression and MLE](#5-week-5--logistic-regression-and-mle)
6. [Weeks 6–7 — Metrics, Overfitting, Regularization, MAP](#6-weeks-67--metrics-overfitting-regularization-map)
7. [Week 8 — From Logistic Regression to Neural Networks](#7-week-8--from-logistic-regression-to-neural-networks)
8. [Weeks 9–10 — Backpropagation and PyTorch Autograd](#8-weeks-910--backpropagation-and-pytorch-autograd)
9. [Cross-Topic Connections (Exam Favorites)](#9-cross-topic-connections-exam-favorites)
10. [Formula Sheet — Everything in One Place](#10-formula-sheet--everything-in-one-place)
11. [Practice Questions with Model Answers](#11-practice-questions-with-model-answers)

---

# 1. Week 1 — Foundations: Vectors, Similarity, Cost Functions

## 1.1 Types of ML Problems

There are three fundamental task types. Know the difference and be able to give an example of each.

**Classification** predicts a discrete label. The output is a category like "spam" or "not spam." Voice Activity Detection (the course project) is binary classification — each audio frame gets the label 1 (speech) or 0 (silence).

**Regression** predicts a continuous number. The output is a real value like "the house price is $340,000."

**Clustering** finds groups in data with no labels at all. You don't tell the algorithm what the groups are; it discovers them. K-Means (Week 3) is the primary clustering method in this course.

## 1.2 Vector Representations

**One-hot vectors** are binary vectors with exactly one entry set to 1 and all others set to 0. If you have a vocabulary of 10,000 words, each word is a 10,000-dimensional vector. Key property: any two different one-hot vectors are **orthogonal** (their dot product is 0), meaning one-hot encoding treats every pair of words as equally unrelated.

**Word embeddings** are dense, low-dimensional vectors (e.g., 300 dimensions instead of 10,000) where similar words end up with similar vectors. The dot product between two embedding vectors measures semantic similarity — "king" and "queen" have a high dot product, while "king" and "refrigerator" have a low one.

## 1.3 Core Linear Algebra Operations

**Dot product:**

```
a · b = a₁b₁ + a₂b₂ + ... + aₙbₙ = Σᵢ aᵢbᵢ
```

The dot product is zero if and only if the two vectors are orthogonal (perpendicular). A positive dot product means the vectors roughly point in the same direction; negative means roughly opposite.

> **Example walkthrough:** a = [1, 2, 3], b = [4, 5, 6]
> a · b = (1)(4) + (2)(5) + (3)(6) = 4 + 10 + 18 = 32

**p-Norm (measuring vector length):**

```
‖x‖ₚ = (Σᵢ |xᵢ|ᵖ)^(1/p)
```

The two norms you need to know:
- **L1 norm** (p=1): sum of absolute values. `‖[3, −4]‖₁ = |3| + |−4| = 7`. Think of it as "Manhattan distance" — walking along grid streets.
- **L2 norm** (p=2): square root of sum of squares. `‖[3, −4]‖₂ = √(9 + 16) = √25 = 5`. This is ordinary Euclidean distance — the straight-line distance.

**Cosine similarity:**

```
cos(θ) = (a · b) / (‖a‖ · ‖b‖)
```

This measures the angle between two vectors, ignoring their magnitudes. A value of 1 means identical direction, 0 means perpendicular, −1 means opposite. It is **scale-invariant**: doubling vector `a` doesn't change the cosine similarity.

> **Example:** a = [1, 0], b = [1, 1]
> cos(θ) = (1·1 + 0·1) / (1 · √2) = 1/√2 ≈ 0.707 → 45° angle

## 1.4 Cost Function for Linear Regression

The model is a straight line: **ŷ = wx + b**, where w is the slope (weight) and b is the intercept (bias). The cost function measures how far off the predictions are from the true values:

```
C = Σᵢ (yᵢ − ŷᵢ)²
```

This is the **sum of squared errors** (SSE). Squaring does two important things: it makes all errors positive, and it penalizes large errors much more heavily than small ones (an error of 10 contributes 100, while an error of 1 contributes only 1).

---

# 2. Week 2 — Linear Algebra, Eigen-everything, Covariance

## 2.1 Training vs. Inference Pipelines

This distinction comes up repeatedly in the course and project.

**Training pipeline:** data → preprocessing → forward pass through model → compute loss → compute gradients → update parameters. This loop repeats many times. It requires storing intermediate activations (for backpropagation) and gradient tensors, which is why training uses much more memory than inference.

**Inference pipeline:** new data → same preprocessing → forward pass through trained model → output prediction. No gradients are computed, no parameters are updated, intermediate activations can be discarded immediately. This is what happens when you deploy a model.

## 2.2 Eigenvalues and Eigenvectors

**Definition:** For a square matrix A, a vector v is an **eigenvector** and λ is its **eigenvalue** if:

```
Av = λv
```

In plain English: when you multiply A by v, the result points in the **same direction** as v — it just gets scaled by the factor λ. Most vectors get both rotated and scaled by a matrix multiplication, but eigenvectors only get scaled.

**Why this matters for ML:** The eigenvectors of the **covariance matrix** point in the directions of maximum variance in your data. The eigenvalue tells you *how much* variance is in that direction. PCA is built on this.

> **Example walkthrough:**
> Let A = [[2, 1], [1, 2]].
> Try v = [1, 1]: Av = [2+1, 1+2] = [3, 3] = 3·[1, 1]. ✓ So v = [1,1] is an eigenvector with λ = 3.
> Try v = [1, −1]: Av = [2−1, 1−2] = [1, −1] = 1·[1, −1]. ✓ So v = [1,−1] is an eigenvector with λ = 1.

## 2.3 Eigendecomposition

Any symmetric matrix A (and covariance matrices are always symmetric) can be decomposed as:

```
A = Q Λ Qᵀ
```

- **Q** is the matrix whose columns are the eigenvectors
- **Λ** is a diagonal matrix with the eigenvalues on the diagonal
- **Qᵀ** is the transpose of Q

This is important because it lets us express a complex matrix transformation as: rotate into eigenvector coordinates (Qᵀ), scale each axis independently (Λ), and rotate back (Q).

## 2.4 Mean Vector and Covariance Matrix

**Mean vector** μ: the average of all data points, computed per feature.

```
μⱼ = (1/N) Σᵢ xᵢⱼ
```

**Mean-centering:** Subtract the mean from every data point: x̃ᵢ = xᵢ − μ. This shifts the data so that its center is at the origin.

**Covariance matrix** (computed from mean-centered data X̃):

```
Σ = (1/N) X̃ᵀ X̃
```

- **Diagonal entries** Σⱼⱼ = variance of feature j (how spread out that feature is)
- **Off-diagonal entries** Σⱼₖ = covariance between features j and k (do they increase together, or does one go up when the other goes down?)
- The covariance matrix is **always symmetric**: Σⱼₖ = Σₖⱼ
- Its eigenvectors are **always orthogonal** (perpendicular to each other)

> **Hand calculation example:**
> Data points: x₁ = [2, 4], x₂ = [4, 6], x₃ = [6, 8]
> Mean: μ = [(2+4+6)/3, (4+6+8)/3] = [4, 6]
> Centered: x̃₁ = [−2, −2], x̃₂ = [0, 0], x̃₃ = [2, 2]
> Σ = (1/3) · [[(-2)²+0²+2², (-2)(-2)+0·0+2·2], [same, (-2)²+0²+2²]]
>   = (1/3) · [[8, 8], [8, 8]] = [[8/3, 8/3], [8/3, 8/3]]
> Variance in both features is 8/3, covariance is also 8/3 (features are perfectly correlated here).

## 2.5 The Gram Matrix

```
G = X X̃ᵀ    (shape: N × N instead of D × D)
```

The Gram matrix is useful when **D >> N** (more features than samples). Instead of computing the D×D covariance matrix (huge), you compute the N×N Gram matrix (small) and extract PCA directions from it. The eigenvectors of G can be mapped back to recover the eigenvectors of the covariance matrix.

**When to use:** Text processing (vocabulary size D = 50,000, documents N = 500), genomics, etc.

---

# 3. Week 3 — PCA and K-Means

## 3.1 PCA as Encode-Decode

PCA is a dimension reduction technique that compresses high-dimensional data into fewer dimensions while preserving as much information (variance) as possible.

**Encoder** (compress):
```
z = Wᵀ(x − μ)
```
Take the data point x, subtract the mean μ, and project it onto the top-k eigenvectors (columns of W). The result z is a k-dimensional "code."

**Decoder** (reconstruct):
```
x̂ = Wz + μ
```
Reconstruct an approximation of the original data point from the code.

**PCA minimizes reconstruction error:**
```
‖x − x̂‖² = ‖x − decode(encode(x))‖²
```

The optimal W is the matrix of the top-k eigenvectors of the covariance matrix (the ones with the largest eigenvalues).

**Key fact for exams:** PCA is the **globally optimal linear autoencoder**. No other linear compression scheme can do better.

> **Example walkthrough:**
> Suppose 2D data has covariance eigenvectors u₁ = [0.71, 0.71] (eigenvalue 9) and u₂ = [−0.71, 0.71] (eigenvalue 1).
> To reduce to 1D, keep only u₁ (the direction of maximum variance).
> For a point x = [5, 3] with μ = [2, 2]:
> Encode: z = u₁ᵀ · (x − μ) = [0.71, 0.71] · [3, 1] = 0.71·3 + 0.71·1 = 2.84
> Decode: x̂ = z · u₁ + μ = 2.84 · [0.71, 0.71] + [2, 2] = [2.02, 2.02] + [2, 2] = [4.02, 4.02]
> Original was [5, 3], reconstruction is [4.02, 4.02] — we lost some information (the u₂ component).

## 3.2 PCA Limitations — EXAM FAVORITE

**PCA maximizes variance, NOT class separability.** This is a critical distinction.

Imagine two classes of data where the direction that best separates them (a narrow gap between two clusters) has very low variance, but the direction with the most variance has data from both classes completely mixed together. PCA will keep the high-variance direction and throw away the separating direction. Your classification accuracy *drops* after PCA.

**How to detect this problem:** Compare classification accuracy before and after applying PCA. If accuracy decreases significantly, PCA is discarding discriminative information.

**Additional limitation:** PCA assumes the data follows a **multivariate Gaussian distribution**. If your data lies on a curved surface (manifold), PCA will not capture the structure well.

## 3.3 K-Means Clustering

K-Means partitions N data points into K clusters by minimizing the **global distortion**:

```
D = Σₙ ‖xₙ − μ_c(n)‖²
```

where c(n) is the cluster assignment for point n, and μ_c(n) is the centroid of that cluster.

**Algorithm:**
1. **Initialize** K centroids (randomly, or using K-Means++)
2. **Assign** each point to its nearest centroid: `c(n) = argminⱼ ‖xₙ − μⱼ‖²`
3. **Update** each centroid to the mean of its assigned points: `μⱼ = (1/|Cⱼ|) Σ_{n ∈ Cⱼ} xₙ`
4. **Repeat** steps 2–3 until assignments stop changing

**K-Means++ initialization:** Instead of choosing initial centroids randomly, K-Means++ picks them to be spread out. The first centroid is random; each subsequent centroid is chosen with probability proportional to the squared distance from the nearest existing centroid. This avoids the problem of random initialization sometimes placing all centroids near the same cluster.

**K-Means converges but may find a local minimum** — not necessarily the global best clustering. Running K-Means multiple times with different initializations and picking the result with the lowest distortion D is standard practice.

> **Example walkthrough:**
> Data: [1, 2], [1.5, 1.8], [5, 8], [8, 8], [1, 0.6], [9, 11]
> K = 2. Random initial centroids: μ₁ = [1, 2], μ₂ = [5, 8]
>
> **Iteration 1 — Assign:**
> [1, 2] → μ₁ (distance 0 vs 7.21) → cluster 1
> [1.5, 1.8] → μ₁ (distance 0.54 vs 7.25) → cluster 1
> [5, 8] → μ₂ (distance 7.21 vs 0) → cluster 2
> [8, 8] → μ₂ (distance 9.22 vs 3.0) → cluster 2
> [1, 0.6] → μ₁ (distance 1.4 vs 8.32) → cluster 1
> [9, 11] → μ₂ (distance 12.0 vs 5.0) → cluster 2
>
> **Iteration 1 — Update:**
> μ₁ = mean([1,2], [1.5,1.8], [1,0.6]) = [1.17, 1.47]
> μ₂ = mean([5,8], [8,8], [9,11]) = [7.33, 9.0]
>
> Repeat until convergence.

## 3.4 PCA vs K-Means

| | PCA | K-Means |
|---|---|---|
| Output | Continuous low-dimensional code | Discrete cluster assignment (integer) |
| Compression analogy | Lossy continuous compression | Codebook / vector quantization |
| Use case | Continuous latent structure | Distinct groupings |
| Supervised? | No | No |

Both are unsupervised, but PCA produces a continuous representation while K-Means produces a discrete one. The course connects them through signal compression: PCA is like MP3 (continuous approximation) while K-Means is like a codebook (replace each signal chunk with the nearest codeword).

**Neural autoencoders** are the nonlinear generalization of PCA — they use nonlinear encode/decode functions and can capture curved structure that PCA misses.

---

# 4. Week 4 — Probability, Distributions, Bayes' Theorem

## 4.1 The Core Assumption of ML

Every training example (xᵢ, yᵢ) is treated as a sample drawn from an underlying joint probability distribution p(x, y). The entire point of machine learning is to approximate this distribution well enough to make good predictions on new data.

## 4.2 Probability Distributions

**Gaussian (Normal) distribution** — for continuous real-valued data (audio features, pixel intensities, sensor readings). Characterized by mean μ and variance σ². The bell curve.

**Bernoulli distribution** — for binary outcomes (speech/silence, spam/not-spam). Has one parameter p = probability of the outcome being 1. The coin flip.

**Categorical distribution** — for multi-class outcomes (digit 0–9, animal species). Generalizes Bernoulli to more than two classes. Parameters are the probabilities of each class.

## 4.3 Bayes' Theorem

```
P(H | D) = P(D | H) · P(H) / P(D)
```

The terms:
- **P(H)** = **prior** — your belief about hypothesis H before seeing any data
- **P(D|H)** = **likelihood** — how probable is the observed data if H is true?
- **P(H|D)** = **posterior** — your updated belief about H after seeing the data
- **P(D)** = **evidence** — the total probability of the data across all hypotheses (often just a normalizing constant)

> **Example walkthrough — Medical test:**
> - Disease prevalence: P(Disease) = 0.01 (prior)
> - Test sensitivity: P(Positive | Disease) = 0.99 (likelihood)
> - False positive rate: P(Positive | No Disease) = 0.05
>
> What is P(Disease | Positive)?
>
> P(Positive) = P(Pos|Dis)·P(Dis) + P(Pos|NoDis)·P(NoDis) = 0.99·0.01 + 0.05·0.99 = 0.0099 + 0.0495 = 0.0594
>
> P(Disease | Positive) = (0.99 · 0.01) / 0.0594 = 0.0099/0.0594 ≈ 0.167
>
> Even with a positive test, there's only about a 17% chance of having the disease! The low prior (1% prevalence) is the reason — most positive results come from the 99% of healthy people who get false positives.

Bayes' theorem is the foundation for MAP estimation (Weeks 6–8) and the generative vs. discriminative model distinction (Week 5).

---

# 5. Week 5 — Logistic Regression and MLE

## 5.1 Logistic Regression Forward Pass

```
z = wᵀx + b         (linear combination)
ŷ = σ(z) = 1 / (1 + e⁻ᶻ)    (sigmoid squashes to (0,1))
```

The output ŷ is interpreted as **P(y = 1 | x)** — the probability that the input belongs to class 1.

**The sigmoid function** turns any real number into a value between 0 and 1:
- z = 0 → σ(0) = 0.5
- z = +∞ → σ → 1
- z = −∞ → σ → 0
- z = +2 → σ ≈ 0.88
- z = −2 → σ ≈ 0.12

**Sigmoid derivative** (important for backprop): σ'(z) = σ(z) · (1 − σ(z)). The maximum value of this derivative is **0.25** (at z = 0). This is the source of the vanishing gradient problem.

## 5.2 Maximum Likelihood Estimation (MLE)

MLE asks: "What parameters w make the observed data most probable?"

**Step 1 — Write the per-sample likelihood.** Model each label yᵢ as a Bernoulli random variable with parameter ŷᵢ:

```
p(yᵢ | xᵢ; w) = ŷᵢ^{yᵢ} · (1 − ŷᵢ)^{1−yᵢ}
```

This formula works because:
- If yᵢ = 1: p = ŷᵢ¹ · (1−ŷᵢ)⁰ = ŷᵢ (we want ŷᵢ to be close to 1)
- If yᵢ = 0: p = ŷᵢ⁰ · (1−ŷᵢ)¹ = 1−ŷᵢ (we want ŷᵢ to be close to 0)

**Step 2 — Write the joint likelihood (assuming i.i.d. data):**

```
L(w) = ∏ᵢ p(yᵢ | xᵢ; w)
```

**Step 3 — Take the log (turns products into sums):**

```
log L(w) = Σᵢ [yᵢ log ŷᵢ + (1 − yᵢ) log(1 − ŷᵢ)]
```

**Step 4 — Negate to get the loss (because we minimize):**

```
C = −log L(w) = −Σᵢ [yᵢ log ŷᵢ + (1 − yᵢ) log(1 − ŷᵢ)]
```

This is the **binary cross-entropy (BCE) loss**. It is NOT an arbitrary choice — it is the mathematically principled loss derived from MLE under a Bernoulli model.

> **Example walkthrough:**
> Suppose y = 1 (true label is "speech"), and ŷ = 0.9 (model is 90% confident it's speech).
> Loss = −[1·log(0.9) + 0·log(0.1)] = −log(0.9) = −(−0.105) = 0.105 (low loss — good!)
>
> Now suppose ŷ = 0.1 (model is only 10% confident — badly wrong).
> Loss = −[1·log(0.1) + 0·log(0.9)] = −log(0.1) = −(−2.303) = 2.303 (high loss — bad!)
>
> The loss skyrockets when the model is confidently wrong.

## 5.3 Gradient Descent

To minimize the cost C, move parameters in the negative gradient direction:

```
w ← w − η · ∂C/∂w
```

- **η (eta)** = learning rate, a hyperparameter you choose
- **Too large η** → the updates overshoot the minimum and the cost diverges
- **Too small η** → convergence is extremely slow
- A good practice is to plot the **learning curve** (cost vs. iteration) to verify that the cost is decreasing

## 5.4 Generative vs. Discriminative Models

| | Discriminative | Generative |
|---|---|---|
| What it models | P(y\|x) directly | P(x\|y) and P(y), then derives P(y\|x) via Bayes |
| Example | Logistic regression | Naive Bayes, Gaussian Discriminant Analysis |
| Can generate new data? | No | Yes — can sample new x from P(x\|y) |
| Data efficiency | Needs more data | Can work with less data |
| Typical accuracy | Higher with large datasets | Lower, but useful for generation |

**Exam tip:** Be ready to explain *why* a generative model can generate data but a discriminative model cannot.

---

# 6. Weeks 6–7 — Metrics, Overfitting, Regularization, MAP

## 6.1 Evaluation Metrics

**Accuracy** = (TP + TN) / (TP + TN + FP + FN). Fraction of all predictions that were correct. **Misleading on imbalanced data:** if 99% of emails are not spam, a model that always predicts "not spam" gets 99% accuracy but catches zero spam.

**Precision** = TP / (TP + FP). Of everything the model labeled as positive, how many actually were? "When I say positive, how often am I right?" High precision means few false alarms.

**Recall (TPR, Sensitivity)** = TP / (TP + FN). Of all the actual positives, how many did the model find? "Of all the real positives, how many did I catch?" High recall means few missed detections.

**F1 Score** = 2 · Precision · Recall / (Precision + Recall). The harmonic mean of precision and recall. It is high only when both precision and recall are high.

> **Example walkthrough — Spam detector on 100 emails:**
> 10 are actually spam, 90 are not spam.
> Model predicts 8 emails as spam. Of those 8, 7 are truly spam and 1 is not (false alarm).
> Of the 92 predicted as not-spam, 89 are truly not-spam and 3 are spam that were missed.
>
> TP = 7, FP = 1, FN = 3, TN = 89
> Precision = 7/8 = 0.875 ("when I say spam, I'm right 87.5% of the time")
> Recall = 7/10 = 0.70 ("I caught 70% of the spam")
> F1 = 2(0.875)(0.70) / (0.875 + 0.70) = 1.225 / 1.575 ≈ 0.778

## 6.2 ROC Curves and AUC

An ROC curve plots **TPR (recall) vs. FPR** as you sweep the classification threshold from 0 to 1.

**FPR (False Positive Rate)** = FP / (FP + TN). Of all actual negatives, how many did you falsely flag?

**Key property:** Both TPR and FPR normalize by their own class total, so the ROC curve is **invariant to class prevalence** (class imbalance doesn't distort it).

**AUC (Area Under the ROC Curve):** The probability that the model ranks a randomly chosen positive example higher than a randomly chosen negative example. AUC = 1.0 is perfect, AUC = 0.5 is random guessing.

**Threshold tuning:** The ROC curve shows all possible operating points. You choose a threshold based on the relative cost of false alarms vs. missed detections. In the VAD project, missing speech may be worse than a false alarm, so you'd pick a threshold with higher recall even at the cost of more false positives.

## 6.3 Bias-Variance Tradeoff

**Bias** = error from wrong assumptions or a model that's too simple. High bias → **underfitting** (the model can't capture the pattern even in training data). Think: fitting a straight line to obviously curved data.

**Variance** = error from a model that's too sensitive to the specific training data. High variance → **overfitting** (the model memorizes noise in the training data and performs poorly on new data). Think: fitting a wiggly 20th-degree polynomial to 10 data points.

The tradeoff: increasing model complexity reduces bias but increases variance, and vice versa. The sweet spot minimizes **total error = bias² + variance**.

**How to diagnose:**
- Training loss low, validation loss high → overfitting (high variance)
- Both training and validation loss high → underfitting (high bias)
- Both losses low and similar → good fit

## 6.4 Regularization: L1 and L2

Regularization adds a penalty to the cost function to discourage overly complex models.

**L2 regularization (Ridge):**

```
C_L2 = C_original + λ‖w‖² = C_original + λ Σⱼ wⱼ²
```

- Penalizes large weights
- Shrinks all weights toward zero, but they never reach exactly zero
- Produces a **smooth**, spread-out weight distribution
- The gradient of the penalty term is 2λw — a force always proportional to the current weight, pulling it toward zero

**L1 regularization (LASSO):**

```
C_L1 = C_original + λ‖w‖₁ = C_original + λ Σⱼ |wⱼ|
```

- Also penalizes large weights
- Drives some weights to **exactly zero** → automatic **feature selection** (sparsity)
- Produces a **spiky** weight distribution with many zeros and a few large values
- The gradient of |w| is ±1 (constant regardless of w), so even tiny weights get the same push toward zero, and once they reach zero, the subdifferential includes zero — there's no force to push them back

> **Why L1 produces sparsity but L2 does not — EXAM FAVORITE:**
> L2's gradient is proportional to w: as w approaches zero, the gradient also approaches zero, so the penalty "eases off" and w never quite reaches zero. L1's gradient is constant (±λ): the push toward zero never weakens, and the subdifferential at w=0 allows the weight to stay exactly at zero.

**λ (lambda)** is the regularization strength hyperparameter:
- λ = 0 → no regularization (pure MLE)
- λ → ∞ → all weights forced to zero (underfitting)
- You tune λ using a validation set

## 6.5 MAP Estimation — The Bayesian View of Regularization

**MAP (Maximum A Posteriori)** is like MLE but with a prior belief about the parameters:

```
θ_MAP = argmax  P(θ | D)
       = argmax  P(D | θ) · P(θ)           [Bayes' rule, P(D) is constant]
       = argmax  log P(D | θ) + log P(θ)   [take log]
```

The first term `log P(D|θ)` is the log-likelihood (same as MLE). The second term `log P(θ)` is the **log-prior** — our belief about what θ should look like before seeing any data.

**Gaussian prior → L2 regularization:**
If we believe weights are normally distributed around zero (P(θ) ~ N(0, σ₀²)), then:
`log P(θ) = constant − (1/2σ₀²) Σⱼ θⱼ²`
Maximizing this is equivalent to minimizing `C + λ‖θ‖²` where λ = 1/(2σ₀²).

**Laplace prior → L1 regularization:**
If we believe weights follow a Laplace distribution (peaked at zero with heavy tails), then:
`log P(θ) = constant − (1/b) Σⱼ |θⱼ|`
Maximizing this is equivalent to minimizing `C + λ‖θ‖₁`.

**MLE vs. MAP:**
- MLE = maximize likelihood only = no regularization → prone to overfitting with small data
- MAP = maximize likelihood × prior = regularization → more robust with small data
- As N → ∞, the data overwhelms the prior, and MAP → MLE
- MLE vs MAP explained using an Example: https://aiml.com/explain-the-difference-between-maximum-likelihood-estimate-mle-and-maximum-a-posteriori-map-estimate/

> **Exam justification template:** "L2 regularization is equivalent to MAP estimation with a Gaussian prior on the weights. The Gaussian prior places higher probability on small weights, which penalizes large weights in the objective, preventing overfitting."

## 6.6 Curse of Dimensionality

As the number of features D grows, the volume of the feature space grows exponentially. To maintain the same "density" of data (enough points per region to make reliable estimates), you need exponentially more data. In high dimensions:

- Most of the space is empty
- All points become roughly equidistant from each other
- Distance-based methods (K-Means, KNN) break down

This motivates dimensionality reduction (PCA) before applying distance-based algorithms.

---

# 7. Week 8 — From Logistic Regression to Neural Networks

## 7.1 The Key Insight: Composition

Logistic regression is a **single linear layer** followed by a sigmoid activation. A neural network is **multiple layers** of (linear transformation + nonlinear activation) stacked together.

```
Logistic regression:  x → [linear] → [sigmoid] → ŷ
Neural network:       x → [linear] → [ReLU] → [linear] → [ReLU] → ... → [linear] → [sigmoid] → ŷ
```

## 7.2 Why Nonlinearity Is Essential — EXAM FAVORITE

A composition of linear transformations is itself linear:

```
W₂(W₁x) = (W₂W₁)x = W_combined · x
```

No matter how many linear layers you stack, the result is still a single linear transformation. Without nonlinear activation functions, a 100-layer network is no more powerful than a 1-layer network.

Nonlinear activations (ReLU, sigmoid) between layers allow the network to represent complex, nonlinear decision boundaries — like the XOR problem, circle datasets, or spiral datasets.

## 7.3 Activation Functions

| Activation | Formula | Gradient | When to use |
|---|---|---|---|
| Sigmoid | σ(z) = 1/(1+e⁻ᶻ) | σ(z)(1−σ(z)), max 0.25 | Binary output layer |
| Softmax | σₖ(z) = eᶻᵏ / Σⱼeᶻʲ | Jacobian matrix | Multi-class output layer |
| ReLU | max(0, z) | 0 or 1 | Hidden layers (default choice) |
| Linear | z | 1 | Regression output layer |

**Why ReLU dominates hidden layers:** Its gradient is either 0 or 1 — it never shrinks the gradient (unlike sigmoid's max of 0.25). Through a 10-layer network, sigmoid gradients can shrink to 0.25¹⁰ ≈ 10⁻⁶, making early layers nearly untrainable. ReLU gradients in the active region remain exactly 1, regardless of depth.

## 7.4 Hierarchical Feature Learning

Deep networks learn increasingly abstract features in later layers:
- **Layer 1:** Low-level features (edges, frequency patterns)
- **Layer 2:** Combinations of edges (corners, textures)
- **Layer 3+:** Higher-level concepts (shapes, objects, semantic content)

This is why depth matters: each layer composes the previous layer's features into something more abstract.

## 7.5 TensorFlow Playground Observations

These observations are testable. Know them:
- Linear activation → cannot learn nonlinear decision boundaries (regardless of depth)
- Sigmoid activation → can learn nonlinear boundaries, but training is slow on deep networks (vanishing gradients)
- The circle dataset requires ≥ 1 hidden layer with nonlinearity
- The spiral dataset requires a deeper network or more neurons per layer
- Adding more neurons to a single hidden layer increases width; adding more layers increases depth. Both increase capacity, but depth enables hierarchical feature composition.

---

# 8. Weeks 9–10 — Backpropagation and PyTorch Autograd

## 8.1 The Four Backpropagation Equations (BP1–BP4)

These are the heart of neural network training. Know what each one means and how to apply it.

**Setup notation:** Layer l has weights wˡ, biases bˡ, pre-activation zˡ = wˡ aˡ⁻¹ + bˡ, and activation aˡ = σ(zˡ). The cost is C. The error signal at layer l is δˡ.

**BP1 — Output layer error:**
```
δᴸ = (∂C/∂aᴸ) ⊙ σ'(zᴸ)
```
"How sensitive is the cost to changes in the output layer's pre-activation?" It's the product of (how sensitive the cost is to the output) times (how sensitive the activation is to the pre-activation). The ⊙ symbol means element-wise multiplication.

**BP2 — Hidden layer error (the recursive step):**
```
δˡ = ((wˡ⁺¹)ᵀ δˡ⁺¹) ⊙ σ'(zˡ)
```
"Propagate the error backwards." The error at layer l depends on the error at layer l+1, transported back through the weights, and then scaled by the local gradient σ'(zˡ). This is the chain rule applied layer by layer.

**BP3 — Bias gradient:**
```
∂C/∂bˡ = δˡ
```
The gradient with respect to the bias is simply the error signal. (Because z = w·a + b, so ∂z/∂b = 1.)

**BP4 — Weight gradient:**
```
∂C/∂wˡ = δˡ · (aˡ⁻¹)ᵀ
```
The gradient with respect to the weight matrix is the outer product of the error signal and the input to that layer.

## 8.2 The BCE+Sigmoid Cancellation — EXAM FAVORITE

When using binary cross-entropy loss with a sigmoid output:

```
∂C/∂aᴸ = −y/a + (1−y)/(1−a)
σ'(z)   = a(1−a)

BP1: δᴸ = [−y/a + (1−y)/(1−a)] · a(1−a)
         = −y(1−a) + (1−y)a
         = −y + ya + a − ya
         = a − y
```

**The σ'(z) factor cancels completely.** The output error is simply `a − y` — the difference between prediction and truth. This is enormously important:

1. No σ'(z) term means no vanishing gradient at the output layer
2. The gradient is large when the prediction is far from the truth (which is exactly when you want fast learning)
3. This is why BCE+sigmoid is preferred over MSE+sigmoid in practice

## 8.3 MSE+Sigmoid vs BCE+Sigmoid vs CE+Softmax

| | MSE + Sigmoid | BCE + Sigmoid | CE + Softmax |
|---|---|---|---|
| Output δ | (a−y) · σ'(z) — **σ' does NOT cancel** | a − y — **σ' cancels** | a − y — **Jacobian cancels** |
| Vanishing gradient? | YES (when a ≈ 0 or 1) | NO | NO |
| MLE principled? | No (Gaussian likelihood) | Yes (Bernoulli NLL) | Yes (Categorical NLL) |
| Used for | Pedagogical (Nielsen, 3B1B) | Binary classification (VAD) | Multi-class (MNIST digits) |

**Why Nielsen uses MSE+sigmoid:** It's a deliberate pedagogical choice that keeps the derivation simpler. But BCE+sigmoid is strictly better in practice because σ' cancels.

## 8.4 Vanishing Gradient Problem

The sigmoid derivative σ'(z) has a maximum of 0.25. In BP2, each hidden layer multiplies the error by σ'(zˡ). Through L layers:

```
Gradient ∝ σ'(z₁) · σ'(z₂) · ... · σ'(zₗ)  ≤  0.25ᴸ
```

| Layers | Max gradient factor |
|---|---|
| 5 | 0.25⁵ ≈ 10⁻³ |
| 10 | 0.25¹⁰ ≈ 10⁻⁶ |
| 20 | 0.25²⁰ ≈ 10⁻¹² |

Early layers receive near-zero gradients and cannot learn. **This is why deep networks with sigmoid activations fail.**

**ReLU solves this:** ReLU's derivative is either 0 (dead) or 1 (active). In the active region, 1ᴸ = 1 regardless of depth — no vanishing gradient.

## 8.5 How `.backward()` Works in PyTorch

1. During the **forward pass**, PyTorch builds a **computation graph** recording every operation
2. Calling `.backward()` traverses this graph in **reverse topological order**
3. At each node, it applies the chain rule using the **stored backward function**
4. It uses **cached activations from the forward pass** — it does NOT recompute them
5. This is why training uses much more memory than inference — all activations must be kept in GPU memory

## 8.6 Training vs. Inference Memory — EXAM FAVORITE

| | Training | Inference |
|---|---|---|
| Activations | Kept in memory (needed for BP2/BP4) | Discarded immediately |
| Gradients | Computed and stored | Not computed |
| Optimizer state (Adam) | 2 extra tensors per parameter (m, v) | None |
| Memory multiplier | ~4× weights (with Adam) | ~1× weights |

**Example:** A 7B-parameter model in FP32 (4 bytes per parameter):
- Inference: 7B × 4 bytes = 28 GB
- Training with Adam: ~112+ GB (weights + gradients + 2 optimizer states)

## 8.7 The `zero_grad()` Bug

```python
predictions = model(batch)
loss = criterion(predictions, y)
optimizer.zero_grad()     # ← MUST clear old gradients
loss.backward()
optimizer.step()
```

If you forget `optimizer.zero_grad()`, gradients **accumulate** across training steps. The effective learning rate grows without bound, causing **divergence** (not just slow convergence — the loss explodes).

## 8.8 Transfer Learning and Frozen Encoders

`requires_grad = False` on a module stops gradient flow at that boundary. The weights in that module do not update.

In the VAD project: a pre-trained **speech encoder** is frozen (it already knows how to extract speech features). Only the **classification head** (a small layer on top) is trained. This is **transfer learning** — reusing knowledge from a model trained on a larger task.

Benefits:
- Much less training data needed
- Much less training memory (no gradients stored for the frozen encoder)
- Much faster training

## 8.9 Gradient Checking

To verify your backprop implementation is correct, compare the analytical gradient to a numerical approximation:

```
∂C/∂θ ≈ [C(θ + ε) − C(θ − ε)] / (2ε)
```

Use a small ε (e.g., 10⁻⁷). Compute the relative error between the analytical and numerical gradients. A relative error below 10⁻⁵ is acceptable.

---

# 9. Cross-Topic Connections (Exam Favorites)

The Piazza threads reveal these are the most-asked and likely-tested connection points:

## 9.1 MLE → Loss Function → Regularization → MAP

This is one unified chain:

```
MLE: maximize P(D|θ) → minimize −log P(D|θ) → that IS the loss function
                                                  (BCE for Bernoulli, CE for Categorical, MSE for Gaussian)

MAP: maximize P(D|θ)·P(θ) → minimize −log P(D|θ) − log P(θ) → loss + regularization
                                                                  (Gaussian prior → L2, Laplace prior → L1)
```

**Exam answer template:** "The choice of loss function is not arbitrary — it follows from the MLE principle. Assuming labels follow a Bernoulli distribution, maximizing the log-likelihood is equivalent to minimizing the binary cross-entropy loss. Adding a Gaussian prior on the weights and using MAP instead of MLE is equivalent to adding an L2 regularization term."

## 9.2 PCA Limitations → Discriminative vs. Generative

PCA is unsupervised — it doesn't use labels. It maximizes variance, which is a property of P(x), not P(y|x). A direction with low variance but high class separability will be discarded. This connects to the discriminative vs. generative distinction: PCA models data (like a generative approach), not the decision boundary (discriminative).

## 9.3 Sigmoid → Vanishing Gradient → ReLU → BCE Cancellation

The sigmoid derivative maxes at 0.25, which causes vanishing gradients in deep hidden layers (use ReLU to fix). At the output layer, combining BCE loss with sigmoid causes σ' to cancel (δ = a − y), eliminating the vanishing gradient at the output. MSE+sigmoid does NOT have this cancellation, which is why it's worse in practice despite being used in pedagogical texts.

## 9.4 Neural Network = Nonlinear PCA

PCA encodes with a linear projection and decodes with a linear reconstruction. A neural autoencoder does the same thing with nonlinear functions. PCA is the globally optimal *linear* autoencoder. Neural autoencoders can capture nonlinear structure that PCA misses.

## 9.5 Training Pipeline Memory Chain

Forward pass stores activations → backward pass needs those activations for BP2 and BP4 → this is why training uses ~4× more memory than inference → frozen encoders (requires_grad=False) skip storing activations for those layers → transfer learning saves memory AND data.

---

# 10. Formula Sheet — Everything in One Place

## Linear Algebra
| Formula | Name |
|---|---|
| `a·b = Σᵢ aᵢbᵢ` | Dot product |
| `cos(θ) = (a·b) / (‖a‖·‖b‖)` | Cosine similarity |
| `‖x‖₁ = Σᵢ \|xᵢ\|` | L1 norm |
| `‖x‖₂ = √(Σᵢ xᵢ²)` | L2 norm |
| `Av = λv` | Eigenvalue equation |
| `A = QΛQᵀ` | Eigendecomposition |
| `Σ = (1/N) X̃ᵀX̃` | Covariance matrix |
| `G = X̃X̃ᵀ` | Gram matrix (for D >> N) |

## PCA
| Formula | Name |
|---|---|
| `encode(x) = Wᵀ(x − μ)` | PCA encoder |
| `decode(z) = Wz + μ` | PCA decoder |
| W = top-k eigenvectors of Σ | Optimal projection |

## K-Means
| Formula | Name |
|---|---|
| `c(n) = argminⱼ ‖xₙ − μⱼ‖²` | Assignment step |
| `μⱼ = (1/\|Cⱼ\|) Σ_{n∈Cⱼ} xₙ` | Update step |
| `D = Σₙ ‖xₙ − μ_{c(n)}‖²` | Distortion / objective |

## Probability
| Formula | Name |
|---|---|
| `P(H\|D) = P(D\|H)·P(H) / P(D)` | Bayes' theorem |

## Logistic Regression & MLE
| Formula | Name |
|---|---|
| `ŷ = σ(wᵀx + b) = 1/(1+e⁻ᶻ)` | Forward pass |
| `σ'(z) = σ(z)(1−σ(z)) ≤ 0.25` | Sigmoid derivative |
| `C = −Σᵢ[yᵢ log ŷᵢ + (1−yᵢ) log(1−ŷᵢ)]` | Binary cross-entropy (= NLL) |
| `C = −Σₖ yₖ log aₖ` | Cross-entropy with softmax |
| `C = ½‖a−y‖²` | MSE loss |
| `w ← w − η · ∂C/∂w` | Gradient descent |

## Regularization & MAP
| Formula | Name |
|---|---|
| `C_L2 = C + λ‖w‖²` | L2 (Ridge) |
| `C_L1 = C + λ‖w‖₁` | L1 (LASSO) |
| `θ_MAP = argmax P(D\|θ)·P(θ)` | MAP estimation |
| Gaussian prior → `−log P(θ) ∝ ‖θ‖²` | L2 derivation |
| Laplace prior → `−log P(θ) ∝ ‖θ‖₁` | L1 derivation |

## Metrics
| Formula | Name |
|---|---|
| `Precision = TP / (TP + FP)` | Precision |
| `Recall = TP / (TP + FN)` | Recall (= TPR) |
| `F1 = 2·P·R / (P + R)` | F1 score |
| `FPR = FP / (FP + TN)` | False positive rate |
| `AUC = P(rank pos > rand neg)` | Area under ROC |

## Backpropagation
| Equation | Formula |
|---|---|
| `zˡ = wˡ aˡ⁻¹ + bˡ` | Pre-activation |
| `aˡ = σ(zˡ)` | Activation |
| **BP1** | `δᴸ = (∂C/∂aᴸ) ⊙ σ'(zᴸ)` |
| **BP2** | `δˡ = ((wˡ⁺¹)ᵀ δˡ⁺¹) ⊙ σ'(zˡ)` |
| **BP3** | `∂C/∂bˡ = δˡ` |
| **BP4** | `∂C/∂wˡ = δˡ (aˡ⁻¹)ᵀ` |
| BCE+sigmoid | `δᴸ = a − y` (σ' cancels) |
| Gradient check | `∂C/∂θ ≈ [C(θ+ε) − C(θ−ε)] / (2ε)` |

## PyTorch Training Loop
```python
predictions = model(batch)
loss = criterion(predictions, y)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

---

# 11. Practice Questions with Model Answers

These questions are designed to mimic the exam format: they require written justification.

---

**Q1.** Why does L1 regularization produce sparse weights (some weights become exactly zero) while L2 does not?

**Model answer:** The L2 penalty gradient is 2λw, which is proportional to w itself. As a weight approaches zero, the gradient also approaches zero, so the "push" toward zero weakens and the weight settles at a small but nonzero value. In contrast, the L1 penalty has a constant subgradient of ±λ, regardless of how small w is. The push toward zero never weakens. Furthermore, the subdifferential of |w| at w=0 includes zero, meaning once a weight reaches zero, there is no restoring force — it stays at zero. This is why L1 produces exactly zero weights (sparsity) and L2 does not.

---

**Q2.** Explain why stacking two linear layers without a nonlinear activation between them is equivalent to a single linear layer.

**Model answer:** A linear layer computes y = W₁x. Stacking a second linear layer computes y = W₂(W₁x) = (W₂W₁)x. Since the product of two matrices is itself a matrix, this is equivalent to y = W_combined · x, which is a single linear transformation. No matter how many linear layers you stack, the result remains a linear mapping. Without nonlinear activations, a deep network has no more representational power than a single layer.

---

**Q3.** Why does the binary cross-entropy loss pair better with sigmoid than the MSE loss does? Explain in terms of the output-layer gradient.

**Model answer:** With BCE+sigmoid, the output-layer error signal is δ = a − y. The sigmoid derivative σ'(z) = a(1−a) appears in both ∂C/∂a and in the activation gradient, and it cancels completely during BP1. This means the gradient is simply the prediction error, which is large when the model is wrong (enabling fast learning) and small when correct. With MSE+sigmoid, the output-layer error is δ = (a−y) · σ'(z). The σ'(z) factor does NOT cancel. When the prediction a is close to 0 or 1 (i.e., the model is confidently wrong), σ'(z) ≈ 0, making the gradient near zero. The model learns very slowly precisely when it is most wrong — a pathological behavior. BCE+sigmoid avoids this and is also the principled MLE loss under a Bernoulli model.

---

**Q4.** A colleague applies PCA to reduce a 500-dimensional dataset to 10 dimensions before running a classifier. The classifier's accuracy drops from 92% to 74%. Explain what likely happened and how to diagnose it.

**Model answer:** PCA selects the directions of maximum variance, not the directions of maximum class separability. It is likely that the features distinguishing the two classes lie along directions with relatively low variance. PCA discarded these directions because they didn't explain much total variance, even though they were critical for classification. To diagnose: compare the classification accuracy on the original 500-dimensional data vs. the PCA-reduced 10-dimensional data (which was already done — 92% vs 74%). Additionally, you could examine the eigenvalue spectrum to see how much total variance is captured by 10 components, and inspect whether the discarded components correlate with the class labels.

---

**Q5.** What is the relationship between MLE, MAP, and regularization?

**Model answer:** MLE finds parameters that maximize the likelihood P(D|θ) — it considers only how well the model fits the data. MAP finds parameters that maximize the posterior P(θ|D) = P(D|θ)·P(θ)/P(D), which incorporates a prior belief P(θ) about what "good" parameters look like. In log space, MAP maximizes log P(D|θ) + log P(θ). The first term is the log-likelihood (the MLE objective). The second term, log P(θ), acts as a regularizer: a Gaussian prior centered at zero gives −log P(θ) ∝ ‖θ‖², which is L2 regularization. A Laplace prior gives −log P(θ) ∝ ‖θ‖₁, which is L1 regularization. The regularization strength λ corresponds to the inverse variance of the prior — a tighter prior (smaller variance) means stronger regularization. As the dataset grows (N → ∞), the likelihood dominates the prior, and MAP converges to MLE.

---

**Q6.** Why does training a neural network require ~4× the memory of inference (assuming Adam optimizer)?

**Model answer:** During inference, the model only performs a forward pass: each layer's activations are computed and immediately discarded. Memory usage ≈ 1× the model weights. During training, three additional costs arise: (1) All intermediate activations must be stored in memory because BP2 and BP4 require them to compute gradients — activations cannot be discarded until the backward pass is complete. (2) Gradients (∂C/∂w) are computed and stored for every parameter. (3) The Adam optimizer maintains two additional tensors per parameter (the first moment m and second moment v). So the total is approximately: 1× (weights) + 1× (gradients) + 2× (Adam states) = 4× the model weights. This is why freezing an encoder (`requires_grad=False`) saves so much memory — no activations or gradients are stored for those layers.

---

**Q7.** Walk through one complete forward pass and gradient computation for logistic regression with a single training example where x = [2, 3], w = [0.1, −0.2], b = 0.5, and y = 1.

**Model answer:**

**Forward pass:**
z = wᵀx + b = (0.1)(2) + (−0.2)(3) + 0.5 = 0.2 − 0.6 + 0.5 = 0.1
ŷ = σ(0.1) = 1/(1 + e⁻⁰·¹) = 1/(1 + 0.905) = 1/1.905 ≈ 0.525

**Loss (BCE):**
C = −[y log ŷ + (1−y) log(1−ŷ)]
  = −[1·log(0.525) + 0·log(0.475)]
  = −log(0.525)
  = −(−0.6446)
  = 0.6446

**Gradient (using the BCE+sigmoid cancellation):**
δ = ŷ − y = 0.525 − 1 = −0.475

∂C/∂w₁ = δ · x₁ = (−0.475)(2) = −0.950
∂C/∂w₂ = δ · x₂ = (−0.475)(3) = −1.425
∂C/∂b = δ = −0.475

**Update (with η = 0.1):**
w₁ ← 0.1 − 0.1·(−0.950) = 0.1 + 0.095 = 0.195
w₂ ← −0.2 − 0.1·(−1.425) = −0.2 + 0.1425 = −0.0575
b ← 0.5 − 0.1·(−0.475) = 0.5 + 0.0475 = 0.5475

The weights moved in a direction that would make the model more confident about y = 1 (w₁ increased because x₁ was positive and we wanted a higher z; w₂ became less negative because x₂ was positive).

# Logistic Regression: Step-by-Step Walkthrough

This walkthrough explains a single forward pass and gradient computation using a single training example to illustrate **how** the model learns.

### **Initial Parameters**
* **Input:** $x = [2, 3]$
* **Weights:** $w = [0.1, -0.2]$
* **Bias:** $b = 0.5$
* **Target (True Label):** $y = 1$
* **Learning Rate:** $\eta = 0.1$

---

## 1. The Forward Pass: "What does the model think?"

### **Step A: Linear Combination ($z$)**
We calculate the weighted sum of inputs plus the bias. This is the **raw evidence score**.
$$z = w^T x + b$$
$$z = (0.1 \times 2) + (-0.2 \times 3) + 0.5 = 0.1$$

> **The "Why":** $z$ tells us the direction. Since $z = 0.1$ is slightly positive, the model "leans" toward class 1 but is very uncertain.

### **Step B: Sigmoid Activation ($\hat{y}$)**
We squash the raw score $z$ into a probability between 0 and 1.
$$\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}$$
$$\hat{y} = \frac{1}{1 + e^{-0.1}} \approx 0.525$$

> **The "Why":** We can't use a score of "0.1" as a probability. The Sigmoid function ensures the output is a valid probability. Here, the model is **52.5% confident** the answer is 1.

### **Step C: Loss Function (Binary Cross-Entropy)**
We measure the error between the prediction ($\hat{y}$) and the true label ($y$).
$$C = -[y \log(\hat{y}) + (1-y) \log(1-\hat{y})]$$
$$C = -[1 \cdot \log(0.525) + 0 \cdot \log(0.475)] \approx 0.6446$$

---

## 2. Gradient Computation: "Who is to blame for the error?"

### **Step D: The Error Signal ($\delta$)**
This is the difference between our prediction and the truth.
$$\delta = \hat{y} - y$$
$$\delta = 0.525 - 1 = -0.475$$

> **The "Why":** The negative sign is a signal: "Your guess was too low. You need to increase the score to get closer to 1."

### **Step E: Calculating Gradients**
We determine how much each parameter contributed to the error.
* **Weight Gradients:** $\frac{\partial C}{\partial w_j} = \delta \cdot x_j$
* **Bias Gradient:** $\frac{\partial C}{\partial b} = \delta$

**Calculations:**
* $\frac{\partial C}{\partial w_1} = (-0.475)(2) = -0.950$
* $\frac{\partial C}{\partial w_2} = (-0.475)(3) = -1.425$
* $\frac{\partial C}{\partial b} = -0.475$

---

## 3. The Weight Update: "Fixing the mistake"

We update the parameters by moving them in the opposite direction of the gradient.
$$w_{new} = w_{old} - \eta \cdot \frac{\partial C}{\partial w}$$

* **Update $w_1$:** $0.1 - 0.1(-0.950) = \mathbf{0.195}$
* **Update $w_2$:** $-0.2 - 0.1(-1.425) = \mathbf{-0.0575}$
* **Update $b$:** $0.5 - 0.1(-0.475) = \mathbf{0.5475}$

---

### **Intuition Summary**

| Parameter | Change | Why it happened |
| :--- | :--- | :--- |
| **$w_1$** | Increased | $x_1$ was positive; increasing $w_1$ makes $z$ higher next time. |
| **$w_2$** | Increased | $w_2$ became "less negative," which also helps push $z$ higher. |
| **$b$** | Increased | The model increases its "baseline" preference for class 1. |

**Final Result:** If you ran the forward pass again with these new weights, $z$ would be higher than 0.1, $\hat{y}$ would be closer to 1, and the Loss would decrease. This is how the model "learns."

---

**Q8.** Explain why `optimizer.zero_grad()` is critical in the PyTorch training loop. What happens if you forget it?

**Model answer:** PyTorch accumulates gradients by default — calling `loss.backward()` ADDS the new gradients to whatever is already stored in each parameter's `.grad` attribute. If `zero_grad()` is not called before `backward()`, the gradients from previous iterations remain, and the new gradients are added on top. This means the effective gradient grows with each step, as if the learning rate were increasing without bound. The consequence is divergence, not just slower convergence. The loss will explode. `optimizer.zero_grad()` resets all `.grad` attributes to zero before computing fresh gradients for the current batch.

---

*Good luck on the midterm! Focus on justifications — the reasoning matters more than the final answer.*
