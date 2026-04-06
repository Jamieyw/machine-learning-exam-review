# CS 6140 — Machine Learning Midterm Practice Exam

### 50 Multiple-Choice Questions with Answers and Justifications

> **Instructions:** Each question is designed to take approximately 5 minutes. Read the stem carefully — all formulas and definitions you need are provided inline. Select exactly one answer (A, B, C, or D) and be prepared to justify your reasoning.

---

## Question 1 — Bias-Variance Tradeoff / Diagnostics

A team trains a logistic regression model on a dataset of 10,000 labeled examples. On the training set the model achieves 97% accuracy, but on a held-out validation set it achieves only 74% accuracy. A second, simpler model (fewer features) achieves 82% on training and 79% on validation.

Which of the following best explains the situation?

* A) The first model is underfitting — it has too much bias and should be made more complex.
* B) The first model is overfitting — the large gap between training and validation accuracy indicates high variance, and the simpler model generalizes better despite lower training accuracy.
* C) The second model is overfitting — its lower training accuracy proves it has memorized noise in a different way.
* D) Both models are underfitting — neither achieves 100% training accuracy, so both have excessive bias.

**Answer:** B
**Justification:** A hallmark of overfitting (high variance) is a large gap between training performance and validation performance. The first model fits the training data almost perfectly (97%) but fails to generalize (74%), indicating it has learned noise specific to the training set. The second model has a much smaller train-validation gap (82% vs 79%), which is the signature of a model that generalizes well. Not reaching 100% training accuracy does not indicate underfitting — some irreducible error is expected.

---

## Question 2 — MLE and Loss Function Derivation

In logistic regression, we model each binary label yᵢ ∈ {0, 1} as drawn from a Bernoulli distribution with parameter ŷᵢ (the model's predicted probability). The per-sample likelihood is p(yᵢ | xᵢ) = ŷᵢ^{yᵢ} · (1 − ŷᵢ)^{1−yᵢ}. When we take the negative log of the product of all per-sample likelihoods, we obtain the loss function used to train the model.

Which loss function does this MLE derivation produce?

* A) Mean squared error: C = (1/2) Σᵢ (yᵢ − ŷᵢ)²
* B) Binary cross-entropy: C = −Σᵢ [yᵢ log ŷᵢ + (1 − yᵢ) log(1 − ŷᵢ)]
* C) Hinge loss: C = Σᵢ max(0, 1 − yᵢ · ŷᵢ)
* D) L2 regularization penalty: C = λ Σⱼ wⱼ²

**Answer:** B
**Justification:** Taking the log of the Bernoulli likelihood ŷᵢ^{yᵢ} · (1 − ŷᵢ)^{1−yᵢ} gives yᵢ log ŷᵢ + (1 − yᵢ) log(1 − ŷᵢ). Summing over all samples and negating (because we minimize the negative log-likelihood) yields the binary cross-entropy loss. This derivation is why BCE is not an arbitrary design choice — it is the mathematically principled loss under a Bernoulli model of binary labels. MSE corresponds to a Gaussian likelihood assumption, not a Bernoulli one; hinge loss comes from SVMs; L2 penalty is a regularizer, not a data-fit term.

---

## Question 3 — Eigenvalues and PCA

A team computes the covariance matrix of a two-feature dataset (after mean-centering) and finds it has eigenvalues λ₁ = 25 and λ₂ = 1. They apply PCA (Principal Component Analysis — a method that projects data onto the directions of maximum variance) to reduce the data to one dimension by keeping only the eigenvector associated with the largest eigenvalue.

What fraction of the total variance in the data is retained after this reduction?

* A) 25%
* B) 50%
* C) approximately 96%
* D) 100%

**Answer:** C
**Justification:** The total variance is the sum of all eigenvalues: 25 + 1 = 26. The variance retained by keeping only the first principal component (eigenvalue 25) is 25/26 ≈ 0.9615, or approximately 96%. Each eigenvalue of the covariance matrix represents the variance along its corresponding eigenvector direction. PCA preserves the top-k eigenvalues' share of total variance.

---

## Question 4 — PCA Limitations / Classification

A researcher has a 500-dimensional dataset with two classes. Before applying PCA, a logistic regression classifier achieves 91% accuracy. After reducing to 20 dimensions using PCA (keeping the 20 eigenvectors with the largest eigenvalues, which together capture 98% of total variance), the same classifier achieves only 68% accuracy.

Which of the following best explains this drop?

* A) PCA introduced numerical rounding errors that corrupted the data.
* B) PCA maximizes variance, not class separability — the directions that best distinguish the two classes may have low variance and were discarded, even though 98% of total variance was retained.
* C) Logistic regression cannot operate on PCA-reduced data because PCA outputs are not linearly separable.
* D) PCA should have been applied after training the classifier, not before.

**Answer:** B
**Justification:** PCA is an unsupervised method: it selects directions of maximum variance in the data without considering class labels. A direction with very low variance can still be the direction that best separates two classes. Discarding that direction removes the discriminative signal. Retaining 98% of total variance does not guarantee retaining the information needed for classification. This is one of the most important conceptual pitfalls of PCA, and the course summary explicitly flags it.

---

## Question 5 — K-Means Convergence

A data scientist runs K-Means clustering (an algorithm that assigns each point to its nearest centroid, then recomputes centroids as the mean of assigned points, repeating until convergence) with K = 3 on a dataset. After 15 iterations, no point changes its cluster assignment.

Which of the following is true?

* A) The algorithm has found the globally optimal clustering — no other assignment of points to 3 clusters has lower total distortion.
* B) The algorithm has converged to a local minimum — the distortion cannot decrease further with this initialization, but a different random initialization might find a lower-distortion solution.
* C) The algorithm has failed — 15 iterations is too few for K-Means to produce meaningful results.
* D) The algorithm should continue running because centroids may still shift even when assignments are stable.

**Answer:** B
**Justification:** K-Means is guaranteed to converge (each step either decreases distortion or leaves it unchanged), but it converges to a local minimum that depends on the initial centroid placement. Different initializations can produce different clusterings with different distortion values. There is no guarantee of finding the global optimum. When assignments stop changing, the centroids also stop changing (since centroids are computed as the mean of assigned points), so continuing would not help.

---

## Question 6 — Sigmoid Derivative and Vanishing Gradients

The sigmoid activation function σ(z) = 1/(1 + e^{−z}) has a derivative σ'(z) = σ(z) · (1 − σ(z)). The maximum value of this derivative occurs at z = 0, where σ(0) = 0.5.

In a neural network with 8 hidden layers, all using sigmoid activations, a gradient signal must pass through all 8 layers during backpropagation (the process of computing how much each weight contributed to the error, using the chain rule to multiply local gradients layer by layer).

In the worst case, approximately how much is the gradient signal reduced by the time it reaches the first hidden layer?

* A) Reduced to about 1/8 of its original magnitude (multiplied by 0.25 eight times is incorrect; this answer divides by 8 instead)
* B) Reduced by a factor of approximately 0.25⁸ ≈ 0.000015 — about one hundred-thousandth of its original magnitude
* C) Not reduced at all, because the chain rule preserves gradient magnitude
* D) Reduced to exactly zero, because sigmoid always produces zero gradients in deep networks

**Answer:** B
**Justification:** The maximum value of σ'(z) is σ(0.5)·(1 − 0.5) = 0.25. During backpropagation, the gradient at layer l is multiplied by σ'(zˡ) at each layer (this appears in the BP2 equation). Passing through 8 layers multiplies the gradient by at most 0.25⁸ ≈ 1.5 × 10⁻⁵. This is the vanishing gradient problem: early layers receive near-zero gradients and cannot learn effectively. The gradient is not literally zero (D is too extreme) and the chain rule multiplies (not divides by 8, ruling out A). ReLU activation (max(0, z), which has derivative 0 or 1) avoids this because 1⁸ = 1.

---

## Question 7 — ReLU vs Sigmoid in Hidden Layers

Two identical neural networks are trained on the same dataset. Network A uses the sigmoid activation σ(z) = 1/(1+e^{−z}) in every hidden layer. Network B uses the ReLU activation ReLU(z) = max(0, z) in every hidden layer. Both have 12 hidden layers.

After training, Network B has learned useful features in its early layers while Network A's early layers have barely changed from initialization.

Which of the following best explains this difference?

* A) ReLU is a smoother function than sigmoid, allowing gradients to flow more easily.
* B) The sigmoid derivative is at most 0.25, so gradients shrink exponentially through many layers (vanishing gradient problem). ReLU's derivative is 1 in its active region, so gradients pass through without shrinking.
* C) Sigmoid outputs are between 0 and 1, which limits the range of possible weight values in early layers.
* D) ReLU networks always converge to the global optimum, while sigmoid networks get stuck in local minima.

**Answer:** B
**Justification:** The sigmoid derivative σ'(z) = σ(z)(1 − σ(z)) has a maximum of 0.25. Through 12 layers, the gradient is multiplied by σ' at each layer, potentially shrinking by 0.25¹² ≈ 6 × 10⁻⁸. Early layers receive near-zero gradients and cannot update their weights. ReLU's derivative is exactly 1 for positive inputs, so 1¹² = 1 — no shrinkage. ReLU is actually less smooth (it has a kink at z = 0), so A is incorrect. Neither activation guarantees global optima (D is false). The issue is gradient magnitude, not output range (C is misleading).

---

## Question 8 — BCE+Sigmoid Cancellation

In a neural network with a sigmoid output layer σ(z) = 1/(1+e^{−z}) and binary cross-entropy loss C = −[y log a + (1−y) log(1−a)], the output-layer error signal δ (used in backpropagation) is computed as:

δ = (∂C/∂a) · σ'(z)

where ∂C/∂a = −y/a + (1−y)/(1−a) and σ'(z) = a(1−a).

What does δ simplify to after the algebra?

* A) δ = y − a (the true label minus the prediction)
* B) δ = a − y (the prediction minus the true label)
* C) δ = a · (1 − a) · (a − y) (the sigmoid derivative remains as a factor)
* D) δ = −y · log(a) (the logarithmic term survives)

**Answer:** B
**Justification:** Multiplying out: δ = [−y/a + (1−y)/(1−a)] · a(1−a) = −y(1−a) + (1−y)·a = −y + ya + a − ya = a − y. The sigmoid derivative a(1−a) cancels completely with the denominators from the cross-entropy derivative. This cancellation is crucial: it means the output error signal is simply the prediction error (a − y), with no sigmoid derivative factor. This eliminates vanishing gradients at the output layer. Choice C would apply if MSE loss were used with sigmoid, where σ' does not cancel.

---

## Question 9 — MSE vs BCE with Sigmoid Output

Two neural networks are identical except for their loss function. Both have a sigmoid output neuron for binary classification. Network A uses mean squared error loss C = ½(a − y)². Network B uses binary cross-entropy loss C = −[y log a + (1 − y) log(1 − a)].

Both networks encounter a training example where the true label is y = 1 but the model predicts a = 0.01 (highly confident and wrong). The sigmoid derivative at this point is σ'(z) = a(1 − a) = 0.01 · 0.99 = 0.0099.

Which of the following best describes the difference in learning behavior for this example?

* A) Both networks produce the same gradient magnitude because the prediction error (a − y) is the same.
* B) Network A (MSE) learns faster because squared error amplifies large mistakes.
* C) Network B (BCE) learns faster because its output-layer error is δ = a − y = −0.99 (no sigmoid derivative), while Network A's error is δ = (a − y) · σ'(z) = (−0.99)(0.0099) ≈ −0.0098 — nearly 100 times smaller due to the non-cancelling sigmoid derivative.
* D) Network B (BCE) learns slower because the logarithm in cross-entropy compresses large errors.

**Answer:** C
**Justification:** With BCE+sigmoid, the σ' cancels and δ = a − y = −0.99. With MSE+sigmoid, σ' does NOT cancel and δ = (a − y) · σ'(z) = (−0.99)(0.0099) ≈ −0.0098. The MSE network's gradient is ~100× smaller despite the prediction being terribly wrong. This is because σ'(z) ≈ 0 when the sigmoid output is near 0 or 1. The MSE network learns very slowly precisely when it is most confidently wrong — a pathological behavior. This is why BCE is the principled (MLE-derived) loss for binary classification with sigmoid outputs.

---

## Question 10 — MAP Estimation and Regularization

A student derives the MAP (Maximum A Posteriori) estimate by maximizing the posterior probability of parameters θ given data D. Using Bayes' rule, the posterior is proportional to the likelihood times the prior: P(θ|D) ∝ P(D|θ) · P(θ). Taking the logarithm, the MAP objective becomes:

θ_MAP = argmax [log P(D|θ) + log P(θ)]

If the prior P(θ) is a Gaussian distribution centered at zero with variance σ₀², then −log P(θ) is proportional to Σⱼ θⱼ² (the sum of squared parameter values).

What regularization technique does this MAP formulation correspond to?

* A) L1 regularization (LASSO), which adds λ Σⱼ |θⱼ| to the cost function
* B) L2 regularization (Ridge), which adds λ Σⱼ θⱼ² to the cost function
* C) Dropout, which randomly sets neurons to zero during training
* D) Early stopping, which halts training before the model overfits

**Answer:** B
**Justification:** The negative log of a Gaussian prior centered at zero produces a term proportional to ‖θ‖² = Σⱼ θⱼ². Adding this to the negative log-likelihood transforms the MLE objective into the MAP objective, which is equivalent to minimizing the original loss plus λ‖θ‖² — exactly L2 (Ridge) regularization. The regularization strength λ is inversely related to the prior variance σ₀²: a tighter prior (smaller σ₀²) means stronger regularization. A Laplace prior (not Gaussian) would yield L1 regularization.

---

## Question 11 — L1 vs L2 Sparsity Mechanism

Both L1 and L2 regularization add a penalty term to the cost function to prevent overfitting. L1 adds λ Σⱼ |wⱼ| and L2 adds λ Σⱼ wⱼ². In practice, L1 drives some weights to exactly zero (producing sparsity and automatic feature selection), while L2 shrinks weights toward zero but they never reach exactly zero.

Which of the following best explains why L1 produces exact zeros but L2 does not?

* A) L1 uses a larger penalty coefficient λ than L2 by convention.
* B) The L2 gradient is 2λw, which approaches zero as w approaches zero — the push toward zero weakens and the weight stalls at a small nonzero value. The L1 subgradient is ±λ (constant), so the push toward zero never weakens, and the subdifferential at w = 0 includes zero, allowing the weight to remain there.
* C) L2 applies the penalty only to the largest weights, while L1 applies it uniformly to all weights.
* D) L1 clips weights to zero whenever they fall below a threshold, while L2 has no such clipping mechanism.

**Answer:** B
**Justification:** The L2 penalty gradient is 2λw — proportional to the weight itself. As w shrinks toward zero, so does the gradient, meaning the regularization "eases off" and w asymptotically approaches but never reaches zero. The L1 penalty has a subgradient of +λ when w > 0 and −λ when w < 0, regardless of magnitude. The constant push doesn't weaken as w shrinks. At w = 0, the subdifferential of |w| is the interval [−λ, λ], which includes zero — meaning the optimization can "rest" at exactly zero with no restoring force. There is no clipping mechanism; the sparsity arises naturally from the geometry of the L1 penalty.

---

## Question 12 — Covariance Matrix Interpretation

A team mean-centers a dataset with two features (height and weight of 1,000 people) and computes the 2×2 covariance matrix:

```
Σ = [[16, 12],
     [12, 25]]
```

Which of the following correctly interprets this matrix?

* A) Height has variance 16 and weight has variance 25. The features are negatively correlated because the off-diagonal entries are smaller than the diagonal entries.
* B) Height has variance 16 and weight has variance 25. The positive off-diagonal entry (12) indicates that height and weight tend to increase together — they are positively correlated.
* C) The matrix indicates that height and weight are independent because the off-diagonal entries are not zero but are smaller than the diagonals.
* D) The off-diagonal value of 12 is the average product of height and weight, not a measure of their relationship.

**Answer:** B
**Justification:** In a covariance matrix, the diagonal entries are the variances of each feature (Σ₁₁ = variance of feature 1, Σ₂₂ = variance of feature 2). The off-diagonal entry Σ₁₂ = Σ₂₁ = 12 is the covariance between the two features. A positive covariance means the features tend to move in the same direction: when height is above its mean, weight also tends to be above its mean. Independence would require the covariance to be exactly zero, not merely smaller than the variances.

---

## Question 13 — Eigendecomposition Verification

Consider the 2×2 matrix A = [[5, 2], [2, 5]]. A student claims that v = [1, 1] is an eigenvector of A (meaning Av = λv for some scalar λ, i.e., multiplying A by v only scales v without changing its direction).

To check, we compute Av = [[5·1 + 2·1], [2·1 + 5·1]] = [[7], [7]] = 7 · [1, 1].

Is the student correct, and what is the eigenvalue?

* A) The student is wrong — [7, 7] is not a scalar multiple of [1, 1].
* B) The student is correct — v = [1, 1] is an eigenvector with eigenvalue λ = 7.
* C) The student is correct — v = [1, 1] is an eigenvector with eigenvalue λ = 5.
* D) The student is wrong — eigenvectors must have unit length (length 1), and [1, 1] does not.

**Answer:** B
**Justification:** Av = [7, 7] = 7 · [1, 1], which is exactly the form Av = λv with λ = 7. The matrix A scales the vector [1, 1] by a factor of 7 without changing its direction, confirming it is an eigenvector. Eigenvectors do not need to have unit length — any nonzero scalar multiple of an eigenvector is also an eigenvector. The eigenvalue is 7, not 5 (5 is a diagonal element of A, not the eigenvalue for this eigenvector).

---

## Question 14 — Gram Matrix Use Case

A text classification dataset has N = 200 documents and D = 50,000 features (vocabulary words). To perform PCA, one could compute the covariance matrix Σ = (1/N) X̃ᵀX̃ (where X̃ is the mean-centered data matrix), which would be 50,000 × 50,000.

Alternatively, one could compute the Gram matrix G = X̃ X̃ᵀ, which would be 200 × 200, and extract PCA directions from G.

Why is the Gram matrix approach preferable here?

* A) The Gram matrix captures different information than the covariance matrix, specifically inter-document similarity rather than feature variance.
* B) The Gram matrix is 200 × 200 instead of 50,000 × 50,000, making eigendecomposition vastly more computationally feasible, and PCA directions can be recovered from its eigenvectors because the two matrices share the same nonzero eigenvalues.
* C) The Gram matrix does not require mean-centering, saving a preprocessing step.
* D) The Gram matrix always produces more accurate PCA results because it avoids numerical issues with large matrices.

**Answer:** B
**Justification:** The key insight is computational feasibility. Eigendecomposition of a 50,000 × 50,000 matrix is extremely expensive, while a 200 × 200 matrix is trivial. Mathematically, the nonzero eigenvalues of X̃ᵀX̃ and X̃X̃ᵀ are identical, and the eigenvectors of one can be mapped to the eigenvectors of the other through a simple linear transformation. Both matrices require mean-centering (C is wrong). The Gram matrix doesn't produce "more accurate" results — it produces mathematically equivalent results more efficiently.

---

## Question 15 — K-Means++ Initialization

Standard K-Means initializes centroids by choosing K random data points. K-Means++ improves on this by choosing the first centroid randomly, then selecting each subsequent centroid with probability proportional to its squared distance from the nearest existing centroid.

Why does K-Means++ tend to produce better results than random initialization?

* A) K-Means++ guarantees finding the global optimum, while random initialization does not.
* B) K-Means++ ensures initial centroids are spread apart across the data, reducing the chance that multiple centroids start in the same dense region and converge to the same cluster — thereby avoiding poor local minima.
* C) K-Means++ uses more iterations than standard K-Means, giving the algorithm more time to converge.
* D) K-Means++ changes the assignment rule (which point belongs to which cluster), not just the initialization.

**Answer:** B
**Justification:** K-Means++ only changes how centroids are initialized — the iterative assign-then-update loop is identical to standard K-Means. By selecting centroids that are far from already-chosen centroids (high squared distance → high selection probability), K-Means++ ensures the initial centroids are well-spread across the data space. This avoids the common failure mode where random initialization places two centroids in the same dense cluster, leaving another cluster entirely uncovered. K-Means++ does NOT guarantee the global optimum (K-Means is inherently a local optimization), but empirically it leads to significantly lower distortion on average.

---

## Question 16 — Training vs Inference Memory

A team deploys a 4-billion parameter neural network. During training with the Adam optimizer (which stores two additional running-average tensors per parameter), all intermediate activations (layer outputs) must be kept in memory for backpropagation. During inference (prediction only), activations can be discarded immediately after each layer.

If each parameter is stored as a 4-byte floating-point number, approximately how much more memory does training require compared to inference?

* A) About 2× — training just adds the gradient tensor.
* B) About 4× — training stores weights, gradients, and two Adam optimizer states, each the same size as the weights.
* C) About the same — modern GPUs handle both equally.
* D) About 10× — training requires storing 10 copies of the weights for different learning rates.

**Answer:** B
**Justification:** During inference, memory ≈ 1× weights (the model parameters alone). During training with Adam, memory includes: (1) the weights themselves, (2) the gradient tensor (same size as weights), (3) the first-moment estimate m (same size), and (4) the second-moment estimate v (same size). That's 4× the weight storage, plus the cached activations (which add further overhead). The ~4× multiplier (before accounting for activations) explains why a 7B-parameter FP32 model needs ~28 GB for inference but ~112+ GB for training with Adam.

---

## Question 17 — The zero_grad() Bug

Consider the following PyTorch training loop:

```python
for batch_x, batch_y in dataloader:
    predictions = model(batch_x)
    loss = criterion(predictions, batch_y)
    # optimizer.zero_grad()  ← THIS LINE IS COMMENTED OUT
    loss.backward()
    optimizer.step()
```

The line `optimizer.zero_grad()` (which resets all gradient accumulators to zero) is accidentally commented out. The `.backward()` method adds the current batch's gradients to whatever is already stored in each parameter's `.grad` attribute.

What is the most likely consequence?

* A) The model trains more slowly because gradients from different batches partially cancel each other out.
* B) The model trains normally — PyTorch automatically resets gradients between calls to `.backward()`.
* C) The effective gradient grows with every step because gradients accumulate. This causes the effective learning rate to increase without bound, leading to divergent training (exploding loss).
* D) The model converges to the same solution but uses more memory.

**Answer:** C
**Justification:** PyTorch accumulates gradients by default — each call to `.backward()` ADDS to the existing `.grad` tensors. Without `zero_grad()`, gradients from step 1 persist at step 2, and step 2's gradients are added on top. By step N, the accumulated gradient is roughly N times the single-batch gradient. Since the weight update is w ← w − η · grad, the effective learning rate grows proportionally to N. This causes the model to take increasingly wild steps, and the loss diverges. This is not just slow convergence — it is divergent behavior.

---

## Question 18 — Frozen Encoders and Transfer Learning

In the course's Voice Activity Detection (VAD) project, a pre-trained speech encoder is frozen (its parameters are set with `requires_grad=False`, preventing gradient computation and weight updates for those layers). A small classification head is trained on top.

Which of the following is NOT a benefit of freezing the encoder?

* A) Reduced training memory — no activations from the encoder need to be cached for backpropagation.
* B) Faster training — fewer parameters to update means each optimization step is cheaper.
* C) The encoder's pre-trained features are preserved — they won't be corrupted by noisy gradients from a small labeled dataset.
* D) The frozen encoder automatically adapts to the new task without any labeled data.

**Answer:** D
**Justification:** A frozen encoder does NOT adapt — that is the whole point. Its weights are fixed and do not change during training. The benefits of freezing are exactly A, B, and C: no activations need to be cached for the frozen layers (reducing memory), fewer parameters are updated (faster training), and the pre-trained features are preserved from being overwritten by noisy updates. The adaptation to the new task is handled entirely by the trainable classification head on top, not by the frozen encoder.

---

## Question 19 — Bayes' Theorem Application

A hospital uses a machine learning model to screen for a rare disease. The disease affects 2% of the population (prior probability P(Disease) = 0.02). The model has a true positive rate (TPR, also called recall) of 95%: P(Positive | Disease) = 0.95. The false positive rate is 10%: P(Positive | No Disease) = 0.10.

Using Bayes' theorem — P(Disease | Positive) = P(Positive | Disease) · P(Disease) / P(Positive), where P(Positive) = P(Pos|Dis)·P(Dis) + P(Pos|NoDis)·P(NoDis) — what is the approximate probability that a patient who tests positive actually has the disease?

* A) About 95%, because the model's recall is 95%.
* B) About 16%, because the low base rate means most positive results come from the large healthy population.
* C) About 50%, because the model is essentially flipping a coin.
* D) About 2%, because the test result doesn't change the prior probability.

**Answer:** B
**Justification:** P(Positive) = (0.95)(0.02) + (0.10)(0.98) = 0.019 + 0.098 = 0.117. Then P(Disease | Positive) = 0.019 / 0.117 ≈ 0.162 or about 16%. Despite the model's high recall (95%), the low base rate (2%) means that the majority of positive predictions come from the 98% of healthy patients who trigger false positives (0.10 × 0.98 = 0.098 false positives vs. 0.019 true positives). This is a classic illustration of why precision matters and why base rates dominate in rare-event classification.

---

## Question 20 — Generative vs Discriminative Models

A team compares two approaches for classifying emails as spam or not-spam. Model A is a logistic regression classifier that directly estimates P(spam | email features). Model B is a Naive Bayes classifier that estimates P(email features | spam) and P(email features | not-spam) separately, then uses Bayes' rule to compute P(spam | email features).

Which of the following statements is correct?

* A) Model A (logistic regression) is a generative model because it generates a probability for each class.
* B) Model B (Naive Bayes) is a discriminative model because it ultimately discriminates between classes.
* C) Model B (Naive Bayes) is a generative model — it models the data distribution within each class, which means it can, in principle, generate synthetic email feature vectors for each class.
* D) Both models are generative because both produce probability outputs.

**Answer:** C
**Justification:** The defining difference is what each model learns. A discriminative model (logistic regression) directly estimates P(y|x) — the decision boundary. A generative model (Naive Bayes) estimates P(x|y) — what the data looks like within each class. Because the generative model has learned a distribution over the features conditioned on each class, it can sample from that distribution to generate new synthetic examples. Producing a probability output does not make a model generative; what matters is whether the model can generate new data points.

---

## Question 21 — Logistic Regression Forward Pass Computation

A logistic regression model has weights w = [0.5, −1.0] and bias b = 0.2. Given input x = [2, 1], the forward pass computes z = wᵀx + b (a weighted sum of inputs plus bias), then applies the sigmoid σ(z) = 1/(1+e^{−z}) to produce a predicted probability.

Computing z: z = (0.5)(2) + (−1.0)(1) + 0.2 = 1.0 − 1.0 + 0.2 = 0.2.

Given that σ(0.2) ≈ 0.55, and using a classification threshold of 0.5 (predict class 1 if ŷ > 0.5), what is the prediction?

* A) Class 0, because z = 0.2 is close to zero, indicating uncertainty.
* B) Class 1, because σ(0.2) ≈ 0.55 > 0.5.
* C) Class 0, because the weight for feature 2 is negative, indicating that feature pushes toward class 0.
* D) The model cannot make a prediction because the weights have opposite signs.

**Answer:** B
**Justification:** The sigmoid of z = 0.2 is approximately 0.55, which exceeds the 0.5 threshold. Therefore the model predicts class 1. The prediction is determined entirely by whether σ(z) exceeds the threshold, not by the sign of individual weights or the magnitude of z. A negative weight for one feature simply means that feature pushes the prediction toward class 0, but the combined effect of all features (the total z value) determines the final prediction.

---

## Question 22 — Learning Rate Diagnosis

A student trains a logistic regression model using gradient descent (the update rule w ← w − η · ∂C/∂w, where η is the learning rate). They plot the cost function over training iterations and observe that the cost oscillates wildly, increasing and decreasing unpredictably without converging.

Which of the following is the most likely cause?

* A) The training data has too many features, causing the curse of dimensionality.
* B) The learning rate η is too large — the parameter updates overshoot the minimum, causing the cost to bounce around.
* C) The learning rate η is too small — the model is converging so slowly that it appears to oscillate.
* D) The dataset is not shuffled, causing the model to cycle through clusters of similar examples.

**Answer:** B
**Justification:** Wild oscillation in the cost function is the hallmark of an excessively large learning rate. Each gradient step overshoots the minimum, landing on the other side at a higher cost, then the next step overshoots back. A too-small learning rate would show smooth but extremely slow decrease, not oscillation. The curse of dimensionality affects the quality of distance-based methods, not the stability of gradient descent directly. Unshuffled data can cause noisy cost curves but not the characteristic wild bouncing of an oversized learning rate.

---

## Question 23 — Why Nonlinearity Is Essential

A student builds a neural network with 5 hidden layers but uses no activation function between layers (equivalently, uses a linear activation f(z) = z). Each layer computes y = Wx + b (a matrix multiplication plus bias).

Which of the following is true about this network?

* A) The 5-layer network can represent any function that a single-layer network can, but it can also represent more complex nonlinear functions because of its depth.
* B) The 5-layer network is mathematically equivalent to a single linear layer — no matter how many linear layers are stacked, the composition is still a linear transformation, and it cannot learn nonlinear decision boundaries.
* C) The 5-layer network is more powerful than a single layer because each layer can learn a different linear subspace.
* D) The network cannot be trained because backpropagation requires nonlinear activation functions.

**Answer:** B
**Justification:** A composition of linear functions is itself linear: W₅(W₄(W₃(W₂(W₁x)))) = (W₅W₄W₃W₂W₁)x = W_combined · x. No matter how many layers are stacked, the result is a single matrix multiplied by x — a linear transformation. This network can only learn linear decision boundaries. Backpropagation works on any differentiable computation graph, including purely linear ones — the issue is not trainability but representational power. Nonlinear activations (like ReLU or sigmoid) between layers are essential to break the linearity and enable the network to learn complex patterns.

---

## Question 24 — Cosine Similarity vs Dot Product

A team has two word embedding vectors: a = [3, 4] (with L2 norm ‖a‖ = 5) and b = [6, 8] (with L2 norm ‖b‖ = 10). The dot product is a·b = (3)(6) + (4)(8) = 18 + 32 = 50. The cosine similarity is cos(θ) = (a·b)/(‖a‖·‖b‖) = 50/(5·10) = 1.0.

A colleague argues that since the dot product is 50, the vectors are somewhat similar, and since vector c = [0.3, 0.4] has a much lower dot product with b (c·b = 1.8 + 3.2 = 5.0), c is much less similar to b than a is.

What is wrong with this reasoning?

* A) Nothing is wrong — the dot product is the correct measure of semantic similarity.
* B) The dot product conflates magnitude and direction. Vector a and vector b point in exactly the same direction (cosine similarity = 1.0), and so does c = [0.3, 0.4] (since c is just a scaled version of a). The dot product difference (50 vs 5) reflects only the difference in vector lengths, not in direction or meaning.
* C) Cosine similarity is always inferior to the dot product for measuring similarity.
* D) The dot product should be divided by the number of dimensions (2), which would make both similarities equal.

**Answer:** B
**Justification:** Vectors a = [3, 4] and c = [0.3, 0.4] point in exactly the same direction — c is just a/10. Both have cosine similarity of 1.0 with b = [6, 8], which also points in the same direction (b = 2a). The dot product difference (50 vs 5) is entirely due to vector magnitude, not directional similarity. Cosine similarity is scale-invariant: it measures only the angle between vectors, which is why it is preferred for comparing word embeddings where the magnitude may reflect frequency rather than meaning.

---

## Question 25 — One-Hot Vectors and Orthogonality

In a vocabulary of 5 words, each word is represented as a one-hot vector: word₁ = [1,0,0,0,0], word₂ = [0,1,0,0,0], etc. The dot product of any two different one-hot vectors is always zero (because they have 1s in different positions).

What limitation does this create for measuring word similarity?

* A) One-hot vectors cannot be used as input to neural networks.
* B) Because the dot product between any two different words is always zero, one-hot encoding treats every pair of words as equally unrelated — "king" and "queen" are just as dissimilar as "king" and "refrigerator." The representation captures no semantic similarity.
* C) One-hot vectors take up too much memory for large vocabularies, but they capture similarity perfectly.
* D) The limitation is that one-hot vectors always have norm 1, which prevents them from representing important words as larger vectors.

**Answer:** B
**Justification:** Every pair of distinct one-hot vectors is orthogonal (dot product = 0), which means the representation encodes no notion of semantic closeness between words. "King" and "queen" should be more similar to each other than "king" and "refrigerator," but one-hot encoding represents both pairs as equally dissimilar. This is the fundamental motivation for dense word embeddings, which map words into a lower-dimensional space where semantically similar words have similar (non-orthogonal) vectors. One-hot vectors can be used as neural network inputs — they are just a poor representation for capturing meaning.

---

## Question 26 — Precision vs Recall Tradeoff

A hospital deploys a cancer screening model. The consequences of a false negative (missing a real cancer case) are potentially fatal, while the consequences of a false positive (flagging a healthy patient for further testing) are an unnecessary biopsy — stressful and costly but not dangerous.

Precision is TP/(TP+FP) — what fraction of flagged patients actually have cancer. Recall is TP/(TP+FN) — what fraction of actual cancer cases are caught.

Which metric should the hospital prioritize?

* A) Precision — the hospital should minimize unnecessary biopsies.
* B) Recall — missing a cancer case could be fatal, so the model should catch as many true positives as possible, even if this means more false alarms.
* C) Accuracy — the overall fraction of correct predictions is the most balanced metric.
* D) Specificity — the hospital should focus on correctly identifying healthy patients.

**Answer:** B
**Justification:** When the cost of a false negative (missed diagnosis) is far greater than the cost of a false positive (unnecessary follow-up test), the system should prioritize recall. High recall means the model catches nearly all true cancer cases, even at the expense of flagging some healthy patients (lower precision). Accuracy would be misleading if cancer is rare (e.g., 99% of patients are healthy — a model that never flags anyone has 99% accuracy but 0% recall). The tradeoff between precision and recall is controlled by the classification threshold; lowering the threshold increases recall but decreases precision.

---

## Question 27 — ROC Curve Interpretation

Two models are evaluated on the same binary classification task. Model A has AUC (Area Under the ROC Curve — the probability that the model ranks a random positive example higher than a random negative example) = 0.92. Model B has AUC = 0.75.

However, at the specific operating threshold currently in use, Model B has higher recall than Model A.

Is it possible for Model B to outperform Model A at one threshold despite having a lower AUC?

* A) No — a higher AUC means Model A is better at every possible threshold.
* B) Yes — AUC summarizes performance across all thresholds. A model with lower AUC can outperform at specific thresholds even though it is worse on average across all thresholds. The choice of threshold depends on the application's cost tradeoffs.
* C) No — AUC directly measures recall, so a higher AUC always means higher recall.
* D) Yes — but only if the dataset is imbalanced.

**Answer:** B
**Justification:** AUC is a summary of the entire ROC curve — it measures overall ranking ability across all possible thresholds. It does not guarantee that one model dominates another at every single threshold. Two ROC curves can cross, meaning one model is better at some operating points and worse at others. AUC does not directly measure recall (recall varies with threshold). Dataset imbalance is not the determining factor — ROC curves can cross regardless of class balance.

---

## Question 28 — F1 Score and Imbalanced Data

A fraud detection model is evaluated on a dataset where 98% of transactions are legitimate and 2% are fraudulent. The model labels every single transaction as "legitimate" — it never predicts fraud.

The confusion matrix is: TP = 0, FP = 0, FN = 200 (all fraud missed), TN = 9,800.

What are the accuracy and F1 score of this model? (F1 = 2TP / (2TP + FP + FN))

* A) Accuracy = 98%, F1 = 98%
* B) Accuracy = 98%, F1 = 0%
* C) Accuracy = 50%, F1 = 50%
* D) Accuracy = 0%, F1 = 0%

**Answer:** B
**Justification:** Accuracy = (TP + TN) / total = (0 + 9800) / 10000 = 98%. The model gets high accuracy simply by always predicting the majority class. However, F1 = 2(0) / (2(0) + 0 + 200) = 0 / 200 = 0%. Since the model catches zero fraud (TP = 0), both precision and recall are 0, making F1 = 0. This example illustrates why accuracy is misleading on imbalanced datasets and why F1 (or precision/recall) is essential when the minority class matters.

---

## Question 29 — Gradient Descent Update Direction

In gradient descent, parameters are updated using the rule w ← w − η · (∂C/∂w), where C is the cost function and η is the learning rate. The negative sign means we move in the opposite direction of the gradient.

Suppose ∂C/∂w₁ = +3.0 for a particular weight w₁. This means increasing w₁ slightly would increase the cost.

In which direction will gradient descent update w₁?

* A) Increase w₁, because the gradient is positive and we want to follow the gradient uphill.
* B) Decrease w₁, because the update rule subtracts η · (∂C/∂w₁) — since the gradient is positive, this subtracts a positive number from w₁, making it smaller.
* C) Leave w₁ unchanged, because a gradient of 3.0 indicates the weight is at a local minimum.
* D) The direction depends on the sign of the learning rate η.

**Answer:** B
**Justification:** The update is w₁ ← w₁ − η · 3.0. Since η > 0 (learning rates are always positive), this subtracts a positive number from w₁, decreasing it. This makes sense: if increasing w₁ increases the cost (positive gradient), we should decrease w₁ to reduce the cost. Gradient descent always moves opposite to the gradient direction — "downhill" on the cost surface. A gradient of 3.0 means the surface slopes upward in the +w₁ direction, not that we're at a minimum.

---

## Question 30 — PCA Encode-Decode Pipeline

PCA (Principal Component Analysis) compresses data using the encode step z = Wᵀ(x − μ), where μ is the mean of the training data, W is the matrix of top-k eigenvectors, and z is the low-dimensional code. The decode step reconstructs an approximation: x̂ = Wz + μ.

A 100-dimensional data point x is encoded into a 5-dimensional code z, then decoded back to x̂. Which of the following is always true?

* A) x̂ = x — PCA is a lossless compression.
* B) x̂ ≠ x in general — information along the 95 discarded eigenvector directions is lost. The reconstruction minimizes ‖x − x̂‖² but cannot recover discarded components.
* C) x̂ has only 5 nonzero entries, with the other 95 set to zero.
* D) x̂ lies in a 5-dimensional space, not the original 100-dimensional space.

**Answer:** B
**Justification:** PCA projects 100-dimensional data onto a 5-dimensional subspace, discarding 95 dimensions. The reconstruction x̂ lives in the original 100-dimensional space (not 5-dimensional — D is wrong) but is constrained to lie in the 5-dimensional subspace spanned by the selected eigenvectors. All 100 entries of x̂ can be nonzero (C is wrong). PCA is lossy unless k equals the full dimensionality. The reconstruction minimizes squared error over all possible rank-k approximations — it is the best linear compression — but it cannot recover information that was projected away.

---

## Question 31 — Bernoulli Distribution and Binary Classification

In the course, binary labels (such as speech = 1, silence = 0) are modeled using a Bernoulli distribution with parameter ŷ, which represents the probability of the label being 1. The likelihood of a single observation is:

p(y | x) = ŷ^y · (1 − ŷ)^{1−y}

A student claims that when y = 0 and ŷ = 0.9, the likelihood is 0.9, because "ŷ is 0.9 and that's the model's confidence."

Is the student correct?

* A) Yes — the likelihood equals ŷ regardless of the true label.
* B) No — when y = 0, the likelihood is (1 − ŷ) = 1 − 0.9 = 0.1. The model assigns only 10% probability to the correct label, indicating a poor prediction.
* C) No — the likelihood is ŷ · (1 − ŷ) = 0.9 · 0.1 = 0.09.
* D) No — the likelihood is 0.9⁰ = 0, because any number raised to the power 0 is 0.

**Answer:** B
**Justification:** Substituting y = 0 into the Bernoulli likelihood: p(0 | x) = ŷ⁰ · (1 − ŷ)¹ = 1 · (1 − ŷ) = 1 − 0.9 = 0.1. The model predicted 90% probability of class 1, but the true label is 0. The likelihood of the correct label under the model is only 10% — the model is confidently wrong. Note that any number raised to the power 0 is 1, not 0 (D confuses x⁰ = 1). The likelihood is not the product ŷ(1 − ŷ) — the exponents ensure only the relevant branch contributes.

---

## Question 32 — Cross-Entropy with Softmax for Multi-Class

For multi-class classification with K classes, the softmax function converts raw scores (logits) z = [z₁, z₂, ..., zₖ] into probabilities: aₖ = e^{zₖ} / Σⱼ e^{zⱼ}, and the cross-entropy loss is C = −Σₖ yₖ log aₖ, where y is a one-hot vector (1 for the true class, 0 for all others).

A model produces softmax probabilities [0.7, 0.2, 0.1] for a 3-class problem. The true label is class 1 (y = [1, 0, 0]).

What is the cross-entropy loss? (Use the approximation log(0.7) ≈ −0.36)

* A) C ≈ 0.36
* B) C ≈ −0.36
* C) C ≈ 0.70
* D) C ≈ 1.97

**Answer:** A
**Justification:** Since y = [1, 0, 0], only the first term contributes: C = −[1 · log(0.7) + 0 · log(0.2) + 0 · log(0.1)] = −log(0.7) ≈ −(−0.36) = 0.36. The zero entries in y eliminate all terms except the one corresponding to the true class. The loss is the negative log of the predicted probability for the correct class. If the model were perfectly confident (a₁ = 1.0), the loss would be −log(1) = 0. The loss is always non-negative (B is impossible for a valid loss function).

---

## Question 33 — Curse of Dimensionality

A team applies K-Nearest Neighbors (a classification method that predicts based on the majority label of the k closest training points) on a dataset with 10 features and 10,000 training examples, achieving 93% accuracy. They then expand the feature set to 1,000 features without adding more training examples. Accuracy drops to 68%.

Which of the following best explains the drop?

* A) KNN cannot handle more than a few hundred features due to implementation limits.
* B) In 1,000 dimensions, the data is so sparse that all points become roughly equidistant from each other, making the "nearest neighbor" concept meaningless. This is the curse of dimensionality.
* C) Adding more features always reduces accuracy because the model must learn more parameters.
* D) The new features introduced label noise that corrupted the training data.

**Answer:** B
**Justification:** The curse of dimensionality means that as the number of dimensions grows, the volume of the feature space grows exponentially. With a fixed number of data points, the space becomes increasingly empty. In high dimensions, distances between all pairs of points converge to similar values, so the distinction between "nearest" and "farthest" neighbors becomes negligible. KNN relies fundamentally on meaningful distance comparisons, which break down in this regime. This is a key motivation for dimensionality reduction (PCA) before applying distance-based methods. KNN has no inherent feature limit (A is wrong), and more features don't always reduce accuracy (C is an overgeneralization).

---

## Question 34 — Backpropagation BP4 — Weight Gradient

The backpropagation equation BP4 states that the gradient of the cost C with respect to the weight matrix at layer l is:

∂C/∂wˡ = δˡ · (aˡ⁻¹)ᵀ

where δˡ is the error signal at layer l and aˡ⁻¹ is the activation (output) of the previous layer.

A student asks: "Why does the weight gradient depend on the previous layer's activation aˡ⁻¹?"

Which of the following is the correct explanation?

* A) The activation aˡ⁻¹ appears because the cost function is computed using the activations of all layers.
* B) Because the linear combination at layer l is zˡ = wˡ · aˡ⁻¹ + bˡ, taking ∂zˡ/∂wˡ yields aˡ⁻¹. By the chain rule, ∂C/∂wˡ = (∂C/∂zˡ) · (∂zˡ/∂wˡ) = δˡ · (aˡ⁻¹)ᵀ. The gradient depends on the input to the layer.
* C) The activation aˡ⁻¹ is needed to regularize the gradient and prevent it from exploding.
* D) The previous layer's activation is included as a scaling factor to ensure all gradients have the same magnitude.

**Answer:** B
**Justification:** The chain rule for ∂C/∂wˡ decomposes as (∂C/∂zˡ) · (∂zˡ/∂wˡ). The first factor, ∂C/∂zˡ, is the error signal δˡ (how much the cost changes per unit change in the pre-activation). The second factor, ∂zˡ/∂wˡ, is aˡ⁻¹ because zˡ = wˡ · aˡ⁻¹ + bˡ — the derivative of a matrix-vector product with respect to the matrix is the vector itself (transposed). This is a direct consequence of how z is computed: the weight gradient must "know" what input the weight was multiplied by.

---

## Question 35 — Backpropagation BP2 — Error Propagation

The BP2 equation propagates the error signal backward through the network:

δˡ = ((wˡ⁺¹)ᵀ · δˡ⁺¹) ⊙ σ'(zˡ)

where ⊙ denotes element-wise multiplication and σ'(zˡ) is the derivative of the activation function at layer l.

In a network using sigmoid activations (σ'(z) ≤ 0.25) with 10 hidden layers, the error signal must pass through BP2 ten times to reach the first layer.

Which of the following is a consequence of this repeated multiplication?

* A) The error signal grows exponentially, causing the exploding gradient problem.
* B) The error signal is multiplied by σ'(zˡ) at each layer. Since σ' ≤ 0.25 for sigmoid, the signal shrinks by at least a factor of 4 at each layer: after 10 layers, it could be as small as 0.25¹⁰ ≈ 10⁻⁶. Early layers receive negligible gradients and barely learn.
* C) The error signal remains constant because the weight matrices (wˡ⁺¹)ᵀ compensate for the shrinking σ' factors.
* D) The error signal alternates in sign at each layer, causing oscillating weight updates.

**Answer:** B
**Justification:** Each application of BP2 multiplies the error by σ'(zˡ), which for sigmoid is at most 0.25. Over 10 layers, the maximum possible gradient transmission factor is 0.25¹⁰ ≈ 10⁻⁶. In practice, gradients are often even smaller because σ' < 0.25 when z ≠ 0. This is the vanishing gradient problem — the defining challenge of training deep networks with sigmoid activations. The weight matrices can partially compensate or exacerbate, but the σ' factor consistently shrinks the signal. ReLU (with σ' = 1 in the active region) avoids this because 1¹⁰ = 1.

---

## Question 36 — Connection: Loss Function Choice Affects Backpropagation

A student trains the same neural network architecture twice on the same binary classification task. Both versions use a sigmoid output neuron. Version 1 uses MSE loss C = ½(a − y)², and Version 2 uses binary cross-entropy loss C = −[y log a + (1−y) log(1−a)].

After examining the backpropagation equations, the student notices that the output error δ is different:

- Version 1 (MSE): δ = (a − y) · σ'(z), where σ'(z) = a(1−a)
- Version 2 (BCE): δ = a − y (the σ' cancels)

At a training example where y = 0 and the model confidently predicts a = 0.98 (very wrong), σ'(z) = 0.98 · 0.02 = 0.0196.

What is the ratio of the gradient magnitudes: |δ_BCE| / |δ_MSE|?

* A) Approximately 1 — both produce similar gradients.
* B) Approximately 50 — BCE produces a gradient about 50 times larger than MSE for this example.
* C) Approximately 0.02 — MSE produces a much larger gradient.
* D) The ratio depends on the learning rate, not the loss function.

**Answer:** B
**Justification:** For BCE: δ = a − y = 0.98 − 0 = 0.98. For MSE: δ = (a − y) · σ'(z) = (0.98)(0.0196) = 0.0192. The ratio is 0.98 / 0.0192 ≈ 51. BCE produces a gradient about 50× larger when the model is confidently wrong. This is because MSE's gradient is suppressed by σ'(z), which is near zero when the sigmoid output is close to 0 or 1. BCE avoids this because σ' cancels. The model using MSE learns extremely slowly precisely when it is most wrong — a pathological behavior that makes BCE the preferred loss for binary classification.

---

## Question 37 — Gaussian vs Laplace Prior Shapes

In MAP estimation, the choice of prior distribution on the weights determines the type of regularization. A Gaussian prior (bell-shaped, centered at zero) produces L2 regularization. A Laplace prior (sharp peak at zero with heavier tails) produces L1 regularization.

Which of the following correctly describes how the shape of the prior affects the resulting weight distribution?

* A) The Gaussian prior allows some weights to be large while others are near zero, producing a sparse solution.
* B) The Laplace prior assigns the highest probability to weights near zero and has heavier tails than the Gaussian, meaning it strongly prefers zero but tolerates a few large weights. This produces sparse solutions where most weights are exactly zero but a few remain large.
* C) Both priors produce identical weight distributions because the likelihood term dominates the prior.
* D) The Gaussian prior forces all weights to exactly zero, while the Laplace prior keeps them all nonzero.

**Answer:** B
**Justification:** The Laplace distribution has a sharp peak at zero (assigning the highest probability to very small weights) and heavier tails than the Gaussian (tolerating a few large outlier weights). This shape translates into L1 regularization's behavior: most weights are driven to exactly zero (sparsity), but the few weights that correspond to truly important features are allowed to remain large. The Gaussian prior is rounder — it penalizes all deviations from zero proportionally, producing uniformly small but rarely exactly zero weights (L2 behavior). The likelihood does not always dominate the prior, especially with limited data (C is incorrect).

---

## Question 38 — Computation Graph and Backward Pass

In PyTorch, during the forward pass, every operation (addition, multiplication, activation function, etc.) is recorded in a **computation graph**. When `.backward()` is called, this graph is traversed in reverse topological order to compute gradients.

A student asks: "Why can't we just recompute the activations during the backward pass instead of storing them during the forward pass?"

Which of the following is the best answer?

* A) We could, and this would produce the same gradients — but recomputing activations would require running the forward pass again for each layer during backpropagation, roughly doubling the computation time. Storing activations trades memory for speed.
* B) The activations change between the forward and backward passes, so they must be stored at the exact moment they were computed.
* C) PyTorch does not support recomputation — it is an architectural limitation of the framework.
* D) Recomputing activations would produce different numerical results due to floating-point randomness.

**Answer:** A
**Justification:** Gradient checkpointing (a technique that does exactly this — recomputes activations during the backward pass instead of storing them) is a real and widely used technique. It trades additional computation for reduced memory usage. The reason the default behavior stores activations is efficiency: caching forward-pass activations avoids redundant computation during backpropagation. Both BP2 (δˡ = ((wˡ⁺¹)ᵀδˡ⁺¹) ⊙ σ'(zˡ)) and BP4 (∂C/∂wˡ = δˡ(aˡ⁻¹)ᵀ) require activations. The activations are deterministic given the same inputs and weights (D is wrong), and PyTorch does support recomputation via `torch.utils.checkpoint` (C is wrong).

---

## Question 39 — K-Means Distortion Function

A K-Means clustering with K = 2 produces the following assignment on a 1-dimensional dataset:

- Cluster 1: points at {1, 3, 5} with centroid μ₁ = 3
- Cluster 2: points at {10, 12} with centroid μ₂ = 11

The distortion function is D = Σₙ (xₙ − μ_{c(n)})², where each term is the squared distance from a point to its assigned centroid.

What is the total distortion?

* A) D = 0, because the centroids are correctly placed at the means.
* B) D = (1−3)² + (3−3)² + (5−3)² + (10−11)² + (12−11)² = 4 + 0 + 4 + 1 + 1 = 10
* C) D = |1−3| + |3−3| + |5−3| + |10−11| + |12−11| = 2 + 0 + 2 + 1 + 1 = 6
* D) D = (3−11)² = 64, because distortion measures the distance between centroids.

**Answer:** B
**Justification:** The distortion function sums the squared distance from each point to its assigned centroid. For cluster 1: (1−3)² + (3−3)² + (5−3)² = 4 + 0 + 4 = 8. For cluster 2: (10−11)² + (12−11)² = 1 + 1 = 2. Total D = 8 + 2 = 10. Placing centroids at the cluster means does not make distortion zero (A is wrong) — it minimizes distortion for the given assignment, but points still have nonzero distances to the centroid. Distortion uses squared distances, not absolute distances (C uses L1 norm). Distortion measures within-cluster spread, not between-cluster distance (D is wrong).

---

## Question 40 — Connection: PCA and Neural Autoencoders

PCA compresses data using a linear encoder z = Wᵀ(x − μ) and a linear decoder x̂ = Wz + μ. A neural autoencoder performs a similar task but uses nonlinear functions (with activation functions like ReLU) in both the encoder and decoder.

The course describes PCA as the "globally optimal linear autoencoder."

Which of the following correctly describes the relationship between PCA and neural autoencoders?

* A) Neural autoencoders always produce better reconstructions than PCA because they have more parameters.
* B) PCA is the best possible linear compression — no other linear encoder-decoder pair can achieve lower reconstruction error. Neural autoencoders extend this to nonlinear compression, allowing them to capture curved structures in the data that PCA misses, but they are harder to train and not guaranteed to find the global optimum.
* C) PCA and neural autoencoders solve fundamentally different problems and cannot be compared.
* D) Neural autoencoders are equivalent to running PCA multiple times on the same data.

**Answer:** B
**Justification:** PCA minimizes reconstruction error ‖x − x̂‖² subject to the constraint that the encoder and decoder are linear. This is a convex problem with a closed-form solution (the top-k eigenvectors of the covariance matrix). Neural autoencoders use nonlinear encode/decode functions, allowing them to represent curved manifolds — but their training is non-convex (gradient descent may find local minima, not the global optimum). A neural autoencoder with linear activations and one hidden layer reduces exactly to PCA, showing the direct relationship. More parameters don't guarantee better results (A ignores overfitting and optimization difficulty).

---

## Question 41 — Multivariate Gaussian and Covariance

A dataset of 2D points follows a multivariate Gaussian distribution with mean μ = [0, 0] and covariance matrix Σ = [[4, 0], [0, 1]]. The diagonal entries represent variance of each feature; the off-diagonal entries represent covariance between features.

What does the shape of this distribution look like?

* A) A circular cloud of points centered at the origin, equally spread in both directions.
* B) An elliptical cloud of points centered at the origin, stretched along the first feature's axis (wider spread with variance 4) and narrower along the second feature's axis (variance 1). The zero off-diagonal means the features are uncorrelated.
* C) Two separate clusters of points, one along each axis.
* D) A uniform square distribution centered at the origin.

**Answer:** B
**Justification:** A multivariate Gaussian with diagonal covariance has independent features. The variance along each axis determines the spread: feature 1 has variance 4 (standard deviation 2), so points spread ±2 standard deviations ≈ ±4 units along that axis. Feature 2 has variance 1 (standard deviation 1), so points spread about ±2 units. The result is an axis-aligned ellipse, wider along feature 1. Zero off-diagonal entries mean the two features are uncorrelated (the axes of the ellipse are aligned with the coordinate axes). A circular cloud would require equal variances; a Gaussian does not produce separate clusters or uniform distributions.

---

## Question 42 — Gradient Checking

To verify that a backpropagation implementation is correct, one can compare the analytical gradient ∂C/∂θ (computed by backprop) to a numerical approximation:

numerical gradient ≈ [C(θ + ε) − C(θ − ε)] / (2ε)

where ε is a very small number (e.g., 10⁻⁷).

A student computes both values for a particular weight and finds: analytical gradient = 2.34, numerical gradient = 2.35. The relative error is |2.34 − 2.35| / max(|2.34|, |2.35|) ≈ 0.004.

What can the student conclude?

* A) The backpropagation implementation is incorrect because the two values are not exactly equal.
* B) The relative error of ~0.004 (= 4 × 10⁻³) is within an acceptable range (typically < 10⁻⁵ is ideal, but < 10⁻² is often acceptable for complex networks). The small discrepancy is likely due to numerical precision. The implementation is probably correct.
* C) The numerical gradient is always more accurate than the analytical gradient, so the student should use the numerical gradient for training.
* D) Gradient checking should only be performed on the output layer, not on individual weights.

**Answer:** B
**Justification:** Gradient checking works by comparing two independent computations of the same quantity. A relative error of ~10⁻³ is slightly above the ideal threshold of 10⁻⁵ but still within a practically acceptable range, especially for networks with many layers where floating-point accumulation can cause small discrepancies. The numerical gradient is NOT used for training (C is wrong) — it's far too slow (requires 2 forward passes per parameter). It is only used as a debugging tool to verify that the efficient backprop implementation is correct. The check should be performed on all parameters, not just the output layer (D is wrong). The two values need not be exactly equal due to floating-point arithmetic.

---

## Question 43 — Connection: MLE → MAP → Regularization Strength

As a dataset grows from 100 to 100,000 examples, a student observes that the MAP estimate with a Gaussian prior (equivalent to L2 regularization) produces results increasingly similar to the plain MLE estimate (no regularization).

Which of the following best explains this convergence?

* A) The prior distribution changes as data grows, eventually becoming a uniform distribution.
* B) The log-likelihood term log P(D|θ) grows proportionally with the number of data points N, while the log-prior term log P(θ) remains constant. As N increases, the likelihood dominates the prior in the MAP objective, and the regularization effect diminishes — the data "overwhelms" the prior belief.
* C) MLE becomes regularized automatically with large data, so the two methods become identical.
* D) The Gaussian prior's variance increases with N, weakening its effect.

**Answer:** B
**Justification:** The MAP objective is log P(D|θ) + log P(θ). The log-likelihood is a sum over all N data points, so it scales as O(N). The log-prior does not depend on N — it is a fixed penalty based on the parameter values. As N grows, the data-fit term dominates, and the prior's contribution becomes negligible. This is intuitive: with 100,000 data points, you don't need to rely on prior beliefs about what good parameters look like — the data speaks for itself. The prior distribution itself does not change (A and D are wrong). MLE does not gain regularization from large data (C is wrong) — it simply becomes less prone to overfitting because more data constrains the parameters.

---

## Question 44 — Naive Bayes Assumption

Naive Bayes classifies examples by computing P(y|x) ∝ P(y) · ∏ᵢ P(xᵢ|y), where the product assumes that all features xᵢ are conditionally independent given the class y.

In a spam classification task, features include the presence of the words "free" and "prize." In reality, the word "prize" appears much more often in emails that also contain "free" — the two words are correlated.

How does this violation of the independence assumption affect Naive Bayes?

* A) Naive Bayes will crash because it cannot handle correlated features.
* B) Naive Bayes will overestimate the combined evidence of correlated features (double-counting their effect), potentially making its probability estimates poorly calibrated — but it often still makes correct classification decisions because the ranking of classes is preserved.
* C) Naive Bayes automatically detects and corrects for correlated features.
* D) The independence assumption only matters for continuous features, not binary word-presence features.

**Answer:** B
**Justification:** When features are correlated, Naive Bayes treats them as providing independent evidence. Seeing "free" AND "prize" together causes the model to multiply their individual spam-indicating probabilities, even though much of the information is redundant. This "double-counting" makes the model overconfident — the predicted probabilities are poorly calibrated (too extreme). However, the relative ranking of classes is often preserved: if P(spam|x) was higher than P(not-spam|x) before double-counting, it usually remains higher after. This is why Naive Bayes often achieves good classification accuracy despite the violated assumption, even though its probability estimates are unreliable. The independence assumption matters for all feature types (D is wrong).

---

## Question 45 — Training Pipeline Ordering

A student proposes the following training loop for a neural network:

1. Compute loss on the current batch
2. Update the weights using the optimizer
3. Compute gradients via backpropagation
4. Zero out old gradients

What is wrong with this ordering?

* A) Steps 2 and 3 are swapped — gradients must be computed before weights are updated. Also, step 4 (zeroing gradients) should happen before step 3 (computing new gradients), not after. The correct order is: compute loss → zero gradients → backpropagate → update weights.
* B) Nothing is wrong — the optimizer will internally reorder the operations.
* C) Step 4 should be removed entirely — gradients should never be zeroed.
* D) Step 1 should come last because the loss should be evaluated after the weights are updated.

**Answer:** A
**Justification:** The correct PyTorch training loop order is: (1) forward pass / compute loss, (2) zero old gradients, (3) backpropagate to compute new gradients, (4) update weights using the gradients. The student's ordering updates weights (step 2) before computing gradients (step 3) — this means the weight update uses stale gradients from a previous iteration, not the current batch's gradients. Also, zeroing gradients (step 4) after backpropagation destroys the freshly computed gradients. The correct order ensures fresh gradients are computed for the current batch and used immediately to update weights.

---

## Question 46 — Softmax Properties

The softmax function converts a vector of raw scores (logits) z = [z₁, z₂, ..., zₖ] into probabilities: aₖ = e^{zₖ} / Σⱼ e^{zⱼ}. Each output aₖ is between 0 and 1, and all outputs sum to 1.

A 3-class model produces logits z = [2, 2, 2] (identical scores for all classes). What are the softmax probabilities?

* A) [1/3, 1/3, 1/3] — equal logits produce equal probabilities.
* B) [1, 1, 1] — each class gets probability 1.
* C) [0, 0, 0] — equal logits cancel out.
* D) [2/6, 2/6, 2/6] = [1/3, 1/3, 1/3] but arrived at by dividing logits by their sum.

**Answer:** A
**Justification:** When all logits are equal (z₁ = z₂ = z₃ = 2), each numerator e^2 is the same, and the denominator is 3·e^2. So each probability is e^2 / (3·e^2) = 1/3. This is a fundamental property: softmax maps equal inputs to equal probabilities. Choice D arrives at the correct numerical answer (1/3) but via incorrect reasoning — softmax uses exponentiation, not simple division of the logits by their sum. If the logits were [2, 2, 4], dividing by sum would give [2/8, 2/8, 4/8], but softmax gives [e²/(e²+e²+e⁴), e²/(e²+e²+e⁴), e⁴/(e²+e²+e⁴)], which is quite different. The correct answer happens to coincide in this special case of equal logits.

---

## Question 47 — Regularization Strength Tuning

A team trains a logistic regression model with L2 regularization (cost = original loss + λ‖w‖², where λ controls regularization strength). They sweep λ across values [0, 0.001, 0.01, 0.1, 1, 10, 100] and evaluate on a validation set.

At λ = 0, validation accuracy is 71%. At λ = 0.1, it peaks at 85%. At λ = 100, it drops to 62%.

Which of the following best explains this pattern?

* A) λ = 0 underfits because no regularization means the model is too simple.
* B) At λ = 0, the model overfits (high variance, no regularization constrains the weights). At λ = 100, the model underfits (the penalty is so strong that all weights are pushed near zero, making the model too simple). λ = 0.1 balances data fit and regularization — the bias-variance sweet spot.
* C) The pattern is random and would change with a different random seed.
* D) λ = 100 produces the best model because stronger regularization always improves generalization.

**Answer:** B
**Justification:** The classic U-shaped validation error curve: too little regularization (λ = 0) allows the model to overfit the training data (high variance), while too much regularization (λ = 100) forces weights to near-zero, effectively removing the model's ability to capture patterns (high bias, underfitting). The optimal λ = 0.1 balances fitting the training data and keeping the model simple enough to generalize. This is exactly the bias-variance tradeoff: λ controls model complexity, and the validation set is used to find the sweet spot. λ = 0 does not mean the model is "simple" — it means the model is unconstrained, which with enough features leads to overfitting, not underfitting.

---

## Question 48 — Transfer Learning Memory Savings

A speech processing model has two parts: a frozen encoder with 100 million parameters (set with `requires_grad=False`) and a trainable classification head with 1 million parameters. During training, only the head's parameters receive gradient updates.

Compared to training the entire 101 million parameter model (encoder + head) end-to-end, approximately how does the memory requirement for gradient storage change?

* A) Memory for gradient storage is cut to approximately 1/101 — only the 1 million trainable parameters need gradient tensors and cached activations.
* B) Memory is unchanged — PyTorch stores gradients for all parameters regardless of `requires_grad`.
* C) Memory doubles because the frozen encoder still processes data during the forward pass.
* D) Memory is reduced by exactly 50% because one of two components is frozen.

**Answer:** A
**Justification:** When `requires_grad=False` is set on the encoder, PyTorch does not compute or store gradients for those 100M parameters. Crucially, it also does not need to cache the intermediate activations of the frozen encoder (which are normally stored during the forward pass for use in BP2 and BP4). Only the 1M parameters in the classification head require gradient computation and activation caching. This reduces gradient-related memory from proportional-to-101M to proportional-to-1M — a ~100× reduction. The frozen encoder still runs during the forward pass (it processes data), but its intermediate states don't need to persist after producing the encoder output, so the memory savings for gradient storage are dramatic.

---

## Question 49 — Connection: Probability Distribution Choice Determines Loss Function

The course establishes a chain: modeling binary labels as Bernoulli random variables → MLE derivation → binary cross-entropy loss. Modeling multi-class labels as Categorical random variables → MLE → cross-entropy loss with softmax. Modeling continuous targets as Gaussian random variables → MLE → mean squared error loss.

A student asks: "If I have a regression problem (predicting continuous house prices), but I use binary cross-entropy as my loss function, what would go wrong?"

* A) Nothing — the loss function doesn't depend on the data type.
* B) BCE expects predictions in (0, 1) interpreted as probabilities. House prices are arbitrary positive numbers, so the sigmoid would saturate, gradients would vanish, and the loss would be mathematically undefined for values outside [0, 1]. The loss function must match the assumed distribution of the target variable.
* C) BCE would work but converge more slowly than MSE.
* D) BCE would automatically convert the problem from regression to classification.

**Answer:** B
**Justification:** BCE = −[y log ŷ + (1−y) log(1−ŷ)] is derived from the Bernoulli likelihood, which assumes y ∈ {0, 1} and ŷ ∈ (0, 1). If y = 350,000 (a house price), the term (1 − y) log(1 − ŷ) involves log of a negative number, which is undefined. Even if the inputs were rescaled, BCE treats predictions as probabilities, not magnitudes. The fundamental issue is that the loss function encodes an assumption about the data distribution: BCE assumes Bernoulli (binary), cross-entropy+softmax assumes Categorical (multi-class), and MSE assumes Gaussian (continuous). Using the wrong loss violates the distributional assumption that makes MLE principled.

---

## Question 50 — Model Diagnostics and Next Steps

A team trains a deep neural network on a medical image classification task. The model achieves:
- Training accuracy: 65%
- Validation accuracy: 63%

The gap between training and validation accuracy is small (2 percentage points), and both are well below the desired performance of 90%.

Which of the following is the most appropriate next step?

* A) Add L2 regularization to prevent overfitting.
* B) Collect more training data to reduce variance.
* C) The small train-validation gap with low accuracy on both sets indicates underfitting (high bias), not overfitting. The model needs more capacity: try a deeper/wider network, train longer, add more features, or use a more expressive architecture.
* D) Reduce the learning rate to achieve more precise convergence.

**Answer:** C
**Justification:** The diagnostic signature here is: training accuracy is low, AND the gap between training and validation is small. This is the hallmark of underfitting (high bias) — the model cannot capture the underlying pattern even on the data it trains on. Regularization (A) and more data (B) are remedies for overfitting (high variance), which would show as high training accuracy but low validation accuracy. Adding regularization to an already underfitting model would make things worse by further constraining its capacity. The correct approach is to increase model capacity: more layers, more neurons, longer training, or better features. Reducing the learning rate (D) might help convergence but would not address the fundamental lack of model expressiveness.

---

*End of Exam — 50 Questions*

*Good luck! Remember: the justification is what is being tested.*
