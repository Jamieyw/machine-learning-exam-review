# Machine Learning Cheatsheets — Explained for Beginners

*A plain-English walkthrough of Stanford CS 229's three cheatsheets by Afshine & Shervine Amidi.*

>https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-supervised-learning/
---

# TABLE OF CONTENTS

- [PART 1: SUPERVISED LEARNING](#part-1-supervised-learning)
- [PART 2: UNSUPERVISED LEARNING](#part-2-unsupervised-learning)
- [PART 3: DEEP LEARNING & REINFORCEMENT LEARNING](#part-3-deep-learning--reinforcement-learning)
- [PART 4: MACHINE LEARNING TIPS AND TRICKS](#part-4-machine-learning-tips-and-tricks)

---

# PART 1: SUPERVISED LEARNING

> **The big idea:** You have a bunch of examples where you already know the right answer. You teach a computer to predict the right answer for *new* examples it hasn't seen before — like studying with a textbook that has an answer key.

---

## 1.1 Types of Prediction

There are two flavors of supervised learning:

**Regression** — You're predicting a *number*. "How much will this house sell for?" The answer is a continuous value like $350,000.

**Classification** — You're predicting a *category*. "Is this email spam or not?" The answer is a label like "spam" or "not spam."

---

## 1.2 Types of Models

**Discriminative models** learn the boundary *between* categories directly. Think of drawing a line on a map that says "everything on this side is Category A, everything on that side is Category B." Examples: linear regression, logistic regression, SVMs.

**Generative models** learn what each category *looks like* individually, then use that knowledge to decide which category a new example belongs to. Think of learning what dogs look like and what cats look like separately, then deciding which one a new photo matches better. Examples: Gaussian Discriminant Analysis, Naive Bayes.

---

## 1.3 Core Concepts & Notation

### Hypothesis (h)

This is just the name for your model's prediction function. You feed it some input data **x**, and it spits out a prediction. Think of it as a formula: you plug in information about a house (size, location, bedrooms), and the formula gives you a predicted price.

### Loss Function — "How wrong was I?"

A loss function measures **how far off a single prediction is from the real answer**. If you predicted a house costs $300k but it actually costs $350k, the loss tells you that you were off by some amount.

Common loss functions:

- **Least squared error** = ½ × (actual − predicted)². Take the difference, square it, halve it. Used in linear regression. Squaring makes big errors hurt *much* more than small ones.

- **Logistic loss** = log(1 + e^(−actual × predicted)). Used in logistic regression. It gently penalizes wrong answers and gets increasingly harsh the more confident-and-wrong you are.

- **Hinge loss** = max(0, 1 − actual × predicted). Used in SVMs. If you get the answer right and you're confident, the loss is 0. Otherwise you pay a penalty proportional to how wrong you are.

- **Cross-entropy loss** = −[y × log(z) + (1−y) × log(1−z)]. Used in neural networks. It measures how surprised you should be by the prediction, given the true answer. A confident wrong answer gets punished severely.

### Cost Function — "How wrong was I *overall*?"

The cost function is just the **total loss across all your training examples added up**. If you have 1,000 training examples, you compute the loss for each one and sum them. This single number tells you how good (or bad) your model is doing overall.

### Gradient Descent — "Walk downhill to find the best answer"

Imagine you're blindfolded on a hilly landscape, and you want to find the lowest valley. Your strategy: feel which direction slopes downward, and take a step that way. Repeat.

That's gradient descent. The "landscape" is your cost function, the "position" is your model's parameters, and "downhill" means the direction that reduces your error.

- **Learning rate (α):** How big each step is. Too big = you overshoot the valley. Too small = it takes forever to get there.
- **Update rule:** new parameter = old parameter − α × slope. You subtract because you want to go *downhill* (reduce cost).

**Stochastic Gradient Descent (SGD):** Instead of computing the slope using ALL training examples (slow), you update after looking at just one example at a time (fast, but noisier).

**Batch Gradient Descent:** You look at a batch of examples before each update — a middle ground.

### Likelihood — "How probable is my data given this model?"

Likelihood asks: "If my model were correct, how likely would it be to see exactly the data I observed?" You pick the model parameters that make your observed data *most likely* — this is called **maximum likelihood estimation**.

In practice, we use the **log-likelihood** (just the logarithm of the likelihood) because multiplying many tiny probabilities together causes numerical problems, and taking the log turns multiplications into additions.

### Newton's Algorithm

An alternative to gradient descent for finding the best parameters. Instead of just looking at the slope (first derivative), it also looks at the *curvature* (second derivative) to make smarter, bigger jumps. It converges faster but is more expensive per step.

---

## 1.4 Linear Regression

> **The idea:** Fit a straight line (or flat plane in higher dimensions) through your data points to predict a continuous number.

Think of plotting house sizes on the x-axis and prices on the y-axis, then drawing the "best fit" line through the dots.

### Normal Equations — "The direct answer"

There's a formula that gives you the perfect line in one shot, no iteration needed:

θ = (XᵀX)⁻¹Xᵀy

In plain English: you take your data, do some matrix math, and out pops the optimal line. This works great for small datasets but becomes slow when you have millions of data points.

### LMS Algorithm (Least Mean Squares)

Instead of computing the answer directly, you start with a random line and keep nudging it to fit the data better, one step at a time. For each parameter, you adjust it based on how wrong your predictions are. This is just gradient descent applied to linear regression.

### Locally Weighted Regression (LWR)

Normal linear regression fits one line to ALL your data. But what if the data curves? LWR says: "When predicting for a specific point, give more weight to nearby training examples and less weight to faraway ones." It's like asking your neighbors for advice instead of asking the whole city.

The parameter **τ** (tau) controls the "neighborhood size" — how quickly the weights drop off with distance.

---

## 1.5 Classification & Logistic Regression

> **The idea:** Instead of predicting a number, predict a probability that something belongs to a certain class (like "spam" vs "not spam").

### Sigmoid Function

This is an S-shaped curve that takes *any* number and squashes it into a value between 0 and 1. Feed it a very negative number → close to 0. Feed it a very positive number → close to 1. Feed it 0 → exactly 0.5.

This is perfect for turning raw model output into a probability.

### Logistic Regression

Despite having "regression" in the name, this is a **classification** method. It works by:
1. Computing a weighted sum of your input features (just like linear regression).
2. Passing that sum through the sigmoid function to get a probability between 0 and 1.
3. If the probability is > 0.5, predict class 1; otherwise predict class 0.

### Softmax Regression

Logistic regression handles two classes. What about three or more? Softmax regression generalizes it. It computes a score for each class, then converts all scores into probabilities that add up to 1.

Think of it like a poll: each class gets some votes (scores), and softmax turns those vote counts into percentages.

---

## 1.6 Generalized Linear Models (GLMs)

> **The idea:** Linear regression and logistic regression are actually special cases of a bigger family called GLMs.

### Exponential Family

Many common probability distributions (Gaussian/normal, Bernoulli, Poisson, etc.) can be written in a single unified format called the "exponential family." This is mostly a mathematical convenience — it means we can derive learning algorithms that work for many different types of problems using the same framework.

The key distributions:
- **Bernoulli:** Models yes/no outcomes (coin flips, spam/not-spam).
- **Gaussian (Normal):** Models continuous values that cluster around a mean (heights, test scores).
- **Poisson:** Models counts of events (number of emails per hour, number of accidents per day).
- **Geometric:** Models "how many tries until the first success."

### Three Assumptions of GLMs

1. The outcome follows some exponential family distribution.
2. The model's prediction equals the expected (average) value of the outcome.
3. The "natural parameter" of the distribution is a linear combination of the input features.

These assumptions let you build a model for virtually any type of prediction (continuous, binary, count, etc.) using the same general recipe.

---

## 1.7 Support Vector Machines (SVMs)

> **The idea:** Find the line (or plane) that separates two classes with the **widest possible margin** — the biggest gap between the closest points of each class and the dividing line.

Imagine two groups of dots on paper. You want to draw a line between them. There are many possible lines, but SVM picks the one that stays as far away from both groups as possible. The closest points to the line are called **support vectors**.

### Optimal Margin Classifier

The math finds the line that maximizes the minimum distance to any data point. The prediction is simply: which side of the line does a new point fall on?

### Hinge Loss

SVM's loss function. If a point is on the correct side of the line AND far enough away, the loss is 0 (you're fine). If it's on the wrong side or too close, you pay a penalty. It's like a "safe zone" — no penalty if you're in it, increasing penalty as you stray.

### Kernels — "The Magic Trick"

What if your data isn't separable by a straight line? Kernels let SVMs work in these cases by *implicitly* mapping your data into a higher-dimensional space where a straight line CAN separate them.

Analogy: imagine red and blue marbles mixed on a table — no straight line can separate them. But if you lift the table and let the marbles fly up at different speeds, maybe now a flat sheet CAN separate them in 3D. The kernel does this "lifting" mathematically without actually computing the new coordinates.

The **Gaussian kernel** (a.k.a. RBF kernel) is the most popular. It measures how "similar" two points are — close points get a high score, far points get a low score.

### Lagrangian

This is a mathematical technique for solving optimization problems with constraints. For SVMs, the constraint is "all points must be on the correct side of the margin." Lagrange multipliers are extra variables introduced to enforce these constraints.

---

## 1.8 Generative Learning

> **The idea:** Instead of learning the boundary between classes, learn what each class *looks like*, then use Bayes' rule to classify new examples.

### Gaussian Discriminant Analysis (GDA)

Assumes that data from each class follows a bell curve (Gaussian distribution). For example, if classifying emails: spam emails have certain word-frequency patterns (one bell curve), and non-spam emails have different patterns (another bell curve).

GDA estimates:
- **φ (phi):** The probability any random example is class 1 (what fraction of your data is class 1).
- **μ₀, μ₁:** The "center" (mean) of each class's bell curve.
- **Σ (Sigma):** The "shape" (spread) of the bell curves (shared between both classes).

### Naive Bayes

The "naive" assumption: all features are **independent** given the class. For spam detection, this means "the presence of the word 'free' doesn't affect the probability of the word 'money' appearing, once we know it's spam."

This assumption is almost never true in reality, but Naive Bayes works surprisingly well anyway! It's especially popular for text classification because it's fast and simple.

To classify a new example, you compute: "What's the probability of seeing these features if it's class 0?" and "What's the probability if it's class 1?" Then pick the class with the higher probability.

---

## 1.9 Tree-Based & Ensemble Methods

### Decision Trees (CART)

A decision tree is like a flowchart of yes/no questions. "Is the house bigger than 2000 sq ft? → Yes → Does it have more than 3 bedrooms? → Yes → Predict: $500k."

Pros: Very easy to understand and explain. Cons: Often not very accurate on their own.

### Random Forest

Build hundreds of decision trees, each trained on a slightly different random subset of the data and features. To make a prediction, let all trees vote and go with the majority.

Think of it as "wisdom of the crowd" — each individual tree might be mediocre, but together they're powerful.

### Boosting (AdaBoost & Gradient Boosting)

Build trees *sequentially*, where each new tree focuses on the mistakes the previous trees made.

- **AdaBoost:** After each tree, increase the importance of misclassified examples so the next tree pays more attention to them.
- **Gradient Boosting:** Each new tree is trained to predict the *errors* (residuals) of the combined model so far. XGBoost is a popular, optimized version.

---

## 1.10 K-Nearest Neighbors (k-NN)

> **The idea:** To classify a new point, look at the k closest training examples and let them vote.

If k=5, you find the 5 nearest neighbors. If 3 of them are "cat" and 2 are "dog," you predict "cat."

- **Low k (e.g., k=1):** Very sensitive to noise (high variance). A single outlier neighbor can throw off your prediction.
- **High k (e.g., k=100):** Very smooth predictions but might miss local patterns (high bias).

---

## 1.11 Learning Theory

This section answers: "How much data do I need?" and "How confident can I be in my model?"

### Union Bound

A basic probability rule: the chance that *at least one* of several events happens is at most the sum of their individual probabilities. It's used as a building block for more advanced bounds.

### Hoeffding Inequality

If you flip a coin many times, your observed average (say, 53% heads) will be close to the true probability (50%). This inequality tells you *how close* — and the more flips (more data), the closer you'll be. Specifically, the probability of being off by more than some amount shrinks *exponentially* as you get more data.

### Training Error

Simply the fraction of training examples your model gets wrong. If your model misclassifies 5 out of 100 training examples, the training error is 5%.

### PAC (Probably Approximately Correct)

A theoretical framework that says: "With enough data, our model will *probably* be *approximately* correct." The two key assumptions are:
1. Training and test data come from the same distribution (no tricks).
2. Training examples are drawn independently (no dependencies between them).

### Shattering

A set of classifiers "shatters" a set of points if it can perfectly classify them no matter how you label them. For example, a set of straight lines can shatter 3 non-collinear points (for any combination of labels, there's a line that separates them correctly), but cannot shatter 4 points.

### VC Dimension

The VC dimension of a model class is the **largest number of points it can shatter**. It measures how "flexible" or "expressive" a model family is.

For example, the VC dimension of linear classifiers in 2D is 3 — they can perfectly handle any labeling of 3 points, but there exist 4 points they can't.

### Upper Bound Theorem & Vapnik's Theorem

These theorems say: "The error of your learned model on new data is at most the error of the best possible model in your class PLUS a penalty term." The penalty term depends on:
- How complex your model class is (VC dimension).
- How much training data you have (more data → smaller penalty).
- How confident you want to be (higher confidence → slightly larger penalty).

**Takeaway:** More data and simpler models give tighter (better) guarantees.

---
---

# PART 2: UNSUPERVISED LEARNING

> **The big idea:** You have data, but NO answers/labels. Your goal is to discover hidden structure, patterns, or groupings in the data on your own.

---

## 2.1 Introduction

### Motivation

Unlike supervised learning (where you have labels), unsupervised learning works with *unlabeled* data. You're looking for hidden patterns — like sorting a pile of mixed buttons by color and size without anyone telling you the categories.

### Jensen's Inequality

A mathematical tool used in proofs throughout unsupervised learning. In simple terms: if you have a "bowl-shaped" (convex) function, the function of the average is always less than or equal to the average of the function.

Think of it this way: the average temperature over a week, run through a convex formula, gives a smaller result than averaging the formula applied to each day's temperature separately. This is used to create useful lower bounds in optimization.

---

## 2.2 Clustering

### Expectation-Maximization (EM)

> **The idea:** When you suspect your data is a mixture of several groups but don't know which group each point belongs to, EM helps you figure out both the groups AND the assignments simultaneously.

**Latent variables** are hidden — you can't observe them directly. In clustering, the latent variable is "which cluster does this point belong to?"

EM alternates between two steps:

- **E-step (Expectation):** Using your current guess of what the clusters look like, estimate the probability that each data point belongs to each cluster. "Given my current model, point X is 80% likely to be in cluster A and 20% likely to be in cluster B."

- **M-step (Maximization):** Using those probability assignments, re-estimate the cluster parameters (centers, shapes, sizes) to best fit the data. "Given these assignments, update each cluster's center and shape."

Repeat until the assignments and cluster parameters stop changing. It's guaranteed to improve (or stay the same) with each iteration.

**Common application — Mixture of Gaussians:** Assume your data is generated by k different bell curves (Gaussians) mixed together. EM figures out where each bell curve is centered, how spread out it is, and how much of the data it accounts for.

### K-Means Clustering

> **The idea:** Partition your data into k groups by finding k "centers" and assigning each point to the nearest center.

The algorithm:
1. **Initialize:** Randomly place k center points.
2. **Assign:** Each data point joins the cluster of its nearest center.
3. **Update:** Move each center to the average position of all points assigned to it.
4. Repeat steps 2–3 until nothing changes.

**Distortion function:** The total squared distance from every point to its assigned center. K-means tries to minimize this. If the distortion stops decreasing, you've converged.

K-means is actually a special (simplified) case of EM where you make "hard" assignments (each point belongs to exactly one cluster) instead of "soft" probabilistic ones.

### Hierarchical Clustering

Instead of specifying the number of clusters upfront (like k-means), hierarchical clustering builds a tree of clusters:
1. Start with each point as its own cluster.
2. Merge the two "closest" clusters.
3. Repeat until everything is in one big cluster.

You can then "cut" the tree at any level to get the desired number of clusters.

**How do you define "closest"?** Different methods:
- **Ward linkage:** Merge the pair that increases overall within-cluster variance the least. Tends to produce compact, evenly-sized clusters.
- **Average linkage:** Merge the pair with the smallest average distance between all pairs of points across the two clusters.
- **Complete linkage:** Merge the pair where the maximum distance between any two points (one from each cluster) is smallest.

### Clustering Assessment Metrics

Since there are no "right answers" in unsupervised learning, how do you know if your clustering is good?

**Silhouette Coefficient:** For each point, compare how close it is to its own cluster (a) versus how close it is to the nearest *other* cluster (b). The score s = (b − a) / max(a, b) ranges from −1 to +1. A score near +1 means the point is well-matched to its cluster and poorly matched to the nearest other cluster. Near 0 means it's on the border. Near −1 means it's probably in the wrong cluster.

**Calinski-Harabasz Index:** Measures the ratio of between-cluster spread to within-cluster spread, adjusted for the number of clusters. Higher is better — it means clusters are dense internally and far apart from each other.

---

## 2.3 Dimension Reduction

### Principal Component Analysis (PCA)

> **The idea:** Your data might have 100 features, but most of the *interesting variation* happens along just a few directions. PCA finds those directions and lets you project your data down to fewer dimensions while losing as little information as possible.

**Analogy:** Imagine photographing a 3D object. Some camera angles capture the most interesting view (showing the most variation in shape), while others give a boring flat silhouette. PCA finds the best "camera angles" for your data.

**Key concepts:**

**Eigenvalue & Eigenvector:** For a matrix A, an eigenvector is a special direction that, when A is applied to it, only gets scaled (stretched or shrunk), not rotated. The eigenvalue is the scaling factor. In PCA, the eigenvector with the largest eigenvalue points in the direction of maximum variance — the most "interesting" direction.

**The PCA Algorithm:**
1. **Normalize** your data so each feature has mean 0 and standard deviation 1. (Otherwise a feature measured in millions would dominate one measured in percentages.)
2. **Compute the covariance matrix** — this captures how features vary together.
3. **Find the eigenvectors** of the covariance matrix. These are your "principal components" — the directions of maximum variance.
4. **Project** your data onto the top k eigenvectors (the ones with the largest eigenvalues). You now have k-dimensional data instead of your original high-dimensional data.

**When to use it:** When you have many features and suspect they're correlated. PCA can compress your data (speed up algorithms), remove noise, and help with visualization (projecting to 2D or 3D for plotting).

### Independent Component Analysis (ICA)

> **The idea:** Your observed data is a *mixture* of independent source signals. ICA tries to "unmix" them.

**Classic example — The Cocktail Party Problem:** You're at a party with multiple people talking. Two microphones pick up a mix of all the voices. ICA can separate the individual voices from the mixtures.

Mathematically, if the original independent sources are **s** and they were mixed by a matrix **A** to produce your observed data **x = As**, then ICA finds the "unmixing" matrix **W = A⁻¹** so that **s = Wx**.

**The Bell & Sejnowski algorithm** finds W using gradient ascent on the log-likelihood, with the sigmoid function playing a key role in estimating the source distributions.

**PCA vs ICA:** PCA finds uncorrelated directions that maximize variance. ICA finds independent sources (a stronger condition than uncorrelation). PCA is great for dimensionality reduction; ICA is great for source separation.

---
---

# PART 3: DEEP LEARNING & REINFORCEMENT LEARNING

> **The big idea:** Neural networks are flexible models built from layers of simple computing units. Reinforcement learning teaches an agent to make decisions by interacting with an environment and receiving rewards.

---

## 3.1 Neural Networks

### Architecture

A neural network is made of **layers** of **neurons** (also called units or nodes):

- **Input layer:** Your raw data goes in here. One neuron per feature.
- **Hidden layers:** Intermediate layers that transform the data. The "deep" in deep learning means having many hidden layers.
- **Output layer:** Produces the final prediction.

Each neuron computes: **z = wᵀx + b** — a weighted sum of its inputs plus a bias term. Think of each neuron as asking a weighted question about the data, where the weights determine what the neuron cares about.

### Activation Functions — "Adding Curves to Straight Lines"

Without activation functions, a neural network is just a fancy linear regression — it can only learn straight-line relationships. Activation functions add non-linearity, allowing the network to learn curves, bends, and complex patterns.

**Sigmoid:** Squashes output to (0, 1). Good for probabilities. Problem: gradients become very small for extreme inputs ("vanishing gradient"), making learning slow.

**Tanh:** Squashes output to (−1, 1). Similar to sigmoid but centered at zero, which often helps learning. Still has vanishing gradient issues.

**ReLU (Rectified Linear Unit):** If the input is positive, pass it through unchanged. If negative, output 0. Very simple, very fast, and works well in practice. This is the most widely used activation function today.

**Leaky ReLU:** Like ReLU, but instead of outputting 0 for negative inputs, it outputs a very small value (ε × input). This prevents "dead neurons" that stop learning because they always output 0.

### Cross-Entropy Loss

The go-to loss function for classification in neural networks. It measures the "surprise" between your predicted probabilities and the actual labels. A confident correct prediction → very low loss. A confident wrong prediction → very high loss. It punishes overconfident mistakes harshly, which forces the network to be well-calibrated.

### Learning Rate

Controls how big each step is during training. Think of it as the "aggressiveness" of learning.

- Too high: The network overshoots good solutions and bounces around chaotically.
- Too low: Training is painfully slow and might get stuck.

**Adam** is the most popular optimizer — it automatically adjusts the learning rate for each parameter during training, making it more forgiving of your initial choice.

### Backpropagation — "The Chain of Blame"

The key algorithm for training neural networks. After making a prediction and computing the loss, backpropagation figures out how much each weight in the network contributed to the error, so we know how to adjust them.

It works using the **chain rule** from calculus. Imagine a chain of gears: turning the first gear (changing a weight) affects the second gear (changes the neuron output), which affects the third (changes the next layer), and so on until it affects the final loss. Backpropagation traces this chain backwards to compute exactly how much each weight matters.

**The training loop:**
1. Feed a batch of data through the network (forward pass).
2. Compute the loss (how wrong were we).
3. Backpropagate to compute gradients (who's to blame).
4. Update weights using the gradients (fix the blame).
5. Repeat.

### Dropout — "Training with Random Amnesia"

A technique to prevent **overfitting** (memorizing the training data instead of learning general patterns). During training, randomly "turn off" some neurons (set their output to 0) with probability p.

This forces the network to not rely too heavily on any single neuron — like a team where random members call in sick each day, so everyone has to be capable of contributing. At test time, all neurons are active.

---

## 3.2 Convolutional Neural Networks (CNNs)

> **The idea:** Specially designed for data with spatial structure, like images. Instead of connecting every neuron to every input, CNNs use small sliding filters that detect local patterns (edges, textures, shapes).

### Convolutional Layer

A filter (small grid, e.g., 3×3) slides across the input image. At each position, it computes a dot product — essentially checking "does this local patch match my pattern?" The result is a new, smaller image called a **feature map**.

**The output size formula:** N = (W − F + 2P) / S + 1

Where:
- **W** = input size (e.g., 28 pixels wide)
- **F** = filter size (e.g., 3 pixels wide)
- **P** = padding (extra zeros added around the border to control output size)
- **S** = stride (how many pixels the filter moves each step)

**Example:** A 28×28 image with a 3×3 filter, no padding, stride 1: N = (28 − 3 + 0) / 1 + 1 = 26. The output is 26×26.

### Batch Normalization

A technique that normalizes the data flowing between layers — it adjusts and scales the values so they have a stable mean and variance. Think of it as re-centering and re-scaling the data at each layer.

**Why it helps:**
- Allows using higher learning rates (faster training).
- Makes the network less sensitive to how you initialize the weights.
- Acts as a mild regularizer (helps prevent overfitting).

It has two learnable parameters (γ and β) that let the network adjust the normalization if needed.

---

## 3.3 Recurrent Neural Networks (RNNs)

> **The idea:** Standard neural networks process each input independently. RNNs have *memory* — they process sequences (text, time series, speech) one element at a time, passing information forward from one step to the next.

### The Problem: Vanishing Gradients

In theory, RNNs can remember information from arbitrarily far back in a sequence. In practice, during backpropagation through time, gradients get multiplied over and over and shrink to near-zero. The network "forgets" early inputs. This is the **vanishing gradient problem**.

### Gates — "Selective Memory Controls"

LSTMs (and GRUs) solve the vanishing gradient problem using gates — mechanisms that control the flow of information:

- **Input gate:** "Should I write new information into memory?" Controls what gets stored.
- **Forget gate:** "Should I erase what's currently in memory?" Controls what gets discarded.
- **Gate (cell gate):** "How much new information should I write?" Controls the magnitude.
- **Output gate:** "How much of my memory should I reveal to the next step?" Controls what gets output.

### LSTM (Long Short-Term Memory)

An LSTM cell maintains a **cell state** — think of it as a conveyor belt running through the entire sequence. Information can flow along it unchanged, or gates can add/remove information. This allows LSTMs to "remember" important information over very long sequences (hundreds or thousands of steps).

This is what made many modern sequence tasks possible before the transformer era: machine translation, speech recognition, text generation, etc.

---

## 3.4 Reinforcement Learning (RL)

> **The big idea:** An agent learns by trial and error. It takes actions in an environment, receives rewards (or penalties), and learns a strategy to maximize its total reward over time.

Think of training a dog: the dog tries things, gets treats for good behavior, and learns what to do. No one shows the dog a "correct answer" — it discovers the best behavior through experience.

### Markov Decision Processes (MDPs)

The mathematical framework for RL problems. An MDP has five components:

- **States (S):** All possible situations the agent can be in. For a chess game, each board position is a state.
- **Actions (A):** All possible moves the agent can make. In chess, the legal moves from a given position.
- **Transition probabilities (Psa):** The probability of landing in each next state after taking action a in state s. Some environments are deterministic (you always end up where expected), others are stochastic (there's randomness).
- **Discount factor (γ):** A number between 0 and 1 that says how much the agent cares about future rewards vs. immediate rewards. γ = 0 means "only care about right now." γ close to 1 means "care almost equally about future rewards."
- **Reward function (R):** How much reward the agent gets. Could depend on state and action, or just the state.

### Policy — "The Strategy"

A policy π is a rule that tells the agent what to do in every state. "If you're in state A, take action X. If in state B, take action Y." The goal of RL is to find the **optimal policy** — the one that maximizes total expected reward.

### Value Function — "How Good Is This State?"

V^π(s) = the total expected future reward starting from state s and following policy π. It's the answer to "how much reward can I expect to collect from here if I follow my current strategy?"

The formula includes the discount factor: immediate rewards count fully, rewards one step away are multiplied by γ, two steps away by γ², etc. This means distant rewards are "discounted" — a reward now is worth more than the same reward later.

### Bellman Equation — "The Recursive Recipe"

A beautiful insight: the value of the *best* policy at a state equals the immediate reward plus the discounted value of the best next state. In other words:

"The value of being in the best position = reward for being here + γ × (the value of the best place I can go next)"

This breaks a big problem (finding the best strategy over an infinite horizon) into small, recursive pieces.

### Value Iteration — "Building Up the Answer"

An algorithm that uses the Bellman equation to compute optimal values:
1. Start by assuming every state has value 0.
2. Update each state's value using the Bellman equation.
3. Repeat until values stop changing.

Once you have the optimal values, the optimal policy is simple: in each state, pick the action that leads to the highest-valued next state.

### Maximum Likelihood Estimate for Transitions

If you don't know the transition probabilities in advance, you can estimate them from experience: the probability of going from state s to state s' after action a is simply (number of times this happened) / (number of times you took action a in state s).

### Q-Learning — "Learning Without a Map"

Q-learning is **model-free** — the agent doesn't need to know the transition probabilities or reward function in advance. It learns from experience.

Q(s, a) represents the expected reward for taking action a in state s, then following the best policy afterwards.

The update rule adjusts Q values based on actual experience:

"New Q = Old Q + α × (reward received + γ × best Q at next state − Old Q)"

Where α is the learning rate. Over time, the Q values converge to the true values, and the agent can pick optimal actions by simply choosing the action with the highest Q value in each state.

**Why Q-learning is powerful:** The agent doesn't need a model of the environment. It just needs to try things, observe what happens, and update its Q-table. This makes it applicable to environments where you can't easily compute the transition probabilities.

---
---

# PART 4: MACHINE LEARNING TIPS AND TRICKS

> **The big idea:** Knowing the algorithms isn't enough — you also need to know how to *evaluate* your model, *select* the right one, and *diagnose* what's going wrong. This cheatsheet covers the practical toolkit every ML practitioner needs.

---

## 4.1 Classification Metrics

### The Confusion Matrix — Your Diagnostic Dashboard

Before diving into individual metrics, you need the **confusion matrix**. It's a 2×2 table that breaks down every prediction your model makes into one of four categories:

|  | Predicted Positive (+) | Predicted Negative (−) |
|---|---|---|
| **Actually Positive (+)** | **TP** (True Positive) — Correct! You said "yes" and it was "yes." | **FN** (False Negative / Type II error) — Missed it. You said "no" but it was "yes." |
| **Actually Negative (−)** | **FP** (False Positive / Type I error) — False alarm. You said "yes" but it was "no." | **TN** (True Negative) — Correct! You said "no" and it was "no." |

Think of it like a fire alarm system: TP = alarm goes off during a real fire, TN = alarm stays silent when there's no fire, FP = alarm goes off but there's no fire (annoying false alarm), FN = alarm stays silent during a real fire (dangerous miss).

### Accuracy — The Simple But Deceptive Metric

```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

Accuracy is the fraction of all predictions that were correct. It's intuitive but **dangerously misleading on imbalanced datasets.** If 99% of emails are legitimate and only 1% are spam, a model that always predicts "not spam" has 99% accuracy — but it catches zero spam. Always look beyond accuracy.

### Precision — "When I Say Positive, Am I Right?"

```
Precision = TP / (TP + FP)
```

Of all the examples the model labeled as positive, how many actually *were* positive? High precision means few false alarms. This matters when false positives are costly — for example, a fraud detection system that freezes customer accounts. You don't want to freeze innocent people's accounts.

### Recall (Sensitivity) — "Of All Real Positives, How Many Did I Catch?"

```
Recall = TP / (TP + FN)
```

Of all the examples that were actually positive, how many did the model find? High recall means few missed positives. This matters when false negatives are costly — for example, cancer screening. You don't want to miss a real cancer diagnosis.

### Specificity — "Of All Real Negatives, How Many Did I Correctly Identify?"

```
Specificity = TN / (TN + FP)
```

This is the "recall for the negative class." Of all the examples that were actually negative, how many did the model correctly identify as negative? High specificity means few false alarms. Note that Specificity = 1 − FPR (false positive rate).

### F1 Score — The Balanced Compromise

```
F1 = 2TP / (2TP + FP + FN)
```

This is equivalent to the **harmonic mean** of precision and recall: F1 = 2 × Precision × Recall / (Precision + Recall). The harmonic mean has a special property: it's only high when *both* precision and recall are high. If either one is low, F1 drops significantly. This makes it especially useful for **imbalanced classes** where accuracy is misleading.

> **Example walkthrough — Email spam detector tested on 200 emails:**
> 20 are actually spam, 180 are not spam.
> Model predicts 25 emails as spam. Of those 25: 18 are truly spam, 7 are legitimate (false alarms).
> Of the 175 predicted as not-spam: 173 are truly not-spam, 2 are spam that were missed.
>
> TP = 18, FP = 7, FN = 2, TN = 173
> Accuracy = (18 + 173) / 200 = 95.5%
> Precision = 18 / 25 = 0.72 → "When I say spam, I'm right 72% of the time"
> Recall = 18 / 20 = 0.90 → "I caught 90% of the spam"
> Specificity = 173 / 180 = 0.961 → "I correctly left 96.1% of good emails alone"
> F1 = 2(18) / (2(18) + 7 + 2) = 36 / 45 = 0.80

### ROC Curve and AUC — The Threshold-Free Evaluation

Most classifiers output a **probability** (like 0.73), and you choose a **threshold** (like 0.5) to convert it to a yes/no decision. But different thresholds give different precision/recall tradeoffs. The **ROC curve** shows you ALL possible tradeoffs at once.

**How it works:** You sweep the threshold from 0 to 1. At each threshold, you compute:
- **TPR (True Positive Rate)** = TP / (TP + FN) = Recall
- **FPR (False Positive Rate)** = FP / (FP + TN) = 1 − Specificity

Plot TPR on the y-axis and FPR on the x-axis. You get a curve.

**Interpreting the curve:**
- A perfect model hugs the top-left corner (TPR = 1, FPR = 0) — it catches everything and never raises a false alarm.
- A random model follows the diagonal line from (0,0) to (1,1) — it's no better than flipping a coin.
- The closer your curve is to the top-left corner, the better your model.

**AUC (Area Under the ROC Curve):** A single number summarizing the entire curve. It represents the probability that the model ranks a randomly chosen positive example higher than a randomly chosen negative example.
- AUC = 1.0 → perfect ranking
- AUC = 0.5 → random guessing
- AUC < 0.5 → worse than random (your model's predictions are inverted)

---

## 4.2 Regression Metrics

When predicting continuous numbers (house prices, stock returns, temperatures), you need different metrics than classification.

### The Three Sums of Squares

Think of these as three ways to slice the "variability" in your target variable:

**Total Sum of Squares (SS_tot):** The total variability in the data. How spread out are the actual y values from their mean?

```
SS_tot = Σᵢ (yᵢ − ȳ)²
```

This is your baseline — the amount of variability that exists before any model tries to explain it.

**Explained Sum of Squares (SS_reg):** How much variability does the model capture? How spread out are the model's predictions from the mean?

```
SS_reg = Σᵢ (f(xᵢ) − ȳ)²
```

**Residual Sum of Squares (SS_res):** How much variability is left unexplained? How far off are the predictions from the actual values?

```
SS_res = Σᵢ (yᵢ − f(xᵢ))²
```

The relationship: SS_tot = SS_reg + SS_res (total variance = explained + unexplained).

### R² (Coefficient of Determination) — "How Much Variance Did I Explain?"

```
R² = 1 − (SS_res / SS_tot)
```

This tells you the fraction of the total variability in y that your model explains.

- **R² = 1:** Perfect model — it explains all the variability (SS_res = 0).
- **R² = 0:** The model is no better than just predicting the mean every time.
- **R² < 0:** The model is *worse* than predicting the mean. (Yes, this can happen with a bad model.)

> **Example:** If SS_tot = 1000 and SS_res = 200, then R² = 1 − 200/1000 = 0.80. The model explains 80% of the variance — generally considered quite good.

### Advanced Regression Metrics

These metrics all try to answer the same question: "Is adding more variables actually improving the model, or just making it more complex for no good reason?" They penalize complexity in different ways.

**Mallow's Cp:**
```
Cp = (SS_res + 2(n+1)σ̂²) / m
```
Where n is the number of features, m is the number of data points, and σ̂² is the estimated noise variance. It adds a penalty proportional to the number of features. Lower Cp is better. A good model has Cp close to the number of features + 1.

**AIC (Akaike Information Criterion):**
```
AIC = 2[(n+2) − log(L)]
```
Where L is the likelihood of the model. AIC balances goodness-of-fit (the likelihood) against complexity (the number of parameters). Lower AIC is better. AIC tends to prefer slightly more complex models.

**BIC (Bayesian Information Criterion):**
```
BIC = log(m)(n+2) − 2·log(L)
```
Similar to AIC but with a stronger penalty for complexity (the log(m) factor instead of 2). BIC is more conservative than AIC — it tends to prefer simpler models, especially with large datasets.

**Adjusted R²:**
```
Adjusted R² = 1 − [(1 − R²)(m − 1)] / (m − n − 1)
```
Regular R² always increases when you add more features, even useless ones. Adjusted R² corrects for this by penalizing the number of features n. It only increases if a new feature genuinely improves the model more than expected by chance.

**When to use which:** Adjusted R² is quickest to interpret. AIC is good for prediction-focused model selection. BIC is good when you want the simplest true model. Mallow's Cp is best when comparing subsets of a full model.

---

## 4.3 Model Selection

### Train / Validation / Test Split — The Three Sacred Sets

Your data should be split into three parts, each with a clear purpose:

**Training set (~80% of labeled data):** The data your model actually learns from. It sees these examples and adjusts its parameters to fit them.

**Validation set (part of the remaining ~20%):** Used to tune hyperparameters (learning rate, regularization strength, number of layers, etc.) and to decide when to stop training. The model never trains on this data directly, but your *decisions* about the model are influenced by it.

**Test set (truly unseen data):** Touched only once, at the very end, to get an honest estimate of how the model performs on new data. If you use the test set to make decisions and then go back and tweak the model, the test set estimate is no longer honest.

Think of it like studying for an exam: the training set is your textbook, the validation set is practice exams (you use them to adjust your study strategy), and the test set is the real exam (you only take it once).

### Cross-Validation — When You Need a Reliable Estimate

Sometimes you don't have enough data to set aside a large validation set. Cross-validation helps.

**k-Fold Cross-Validation (the standard method):**
1. Split the training data into k equal parts (folds). Typically k = 5 or k = 10.
2. For each fold: train the model on the other k−1 folds, and evaluate on the held-out fold.
3. Average the k evaluation scores.

Every data point gets to be in the validation set exactly once. This gives you a more reliable performance estimate than a single train/validation split.

> **Example with k=5:**
> Split data into folds: [A] [B] [C] [D] [E]
> Round 1: Train on B,C,D,E → Test on A → Score₁
> Round 2: Train on A,C,D,E → Test on B → Score₂
> Round 3: Train on A,B,D,E → Test on C → Score₃
> Round 4: Train on A,B,C,E → Test on D → Score₄
> Round 5: Train on A,B,C,D → Test on E → Score₅
> Final score = average(Score₁, Score₂, Score₃, Score₄, Score₅)

**Leave-p-out Cross-Validation:** Train on n−p examples, validate on the remaining p. When p=1, this is called **leave-one-out** cross-validation — you train n separate models, each leaving out exactly one example. This is the most thorough but also the most computationally expensive option.

### Regularization — Keeping the Model in Check

Regularization adds a penalty for model complexity to prevent overfitting. The three main techniques:

**LASSO (L1 regularization):** Adds λ‖θ‖₁ to the cost. Shrinks some coefficients all the way to exactly zero, effectively performing **feature selection**. Use when you suspect many features are irrelevant and want the model to automatically ignore them.

**Ridge (L2 regularization):** Adds λ‖θ‖₂² to the cost. Shrinks all coefficients toward zero but never makes them exactly zero. Makes the model smoother and less sensitive to individual features. Use when all features might be somewhat relevant.

**Elastic Net (L1 + L2 combined):** Adds λ[(1−α)‖θ‖₁ + α‖θ‖₂²] to the cost. The parameter α controls the balance between L1 and L2. Use when you want some feature selection (L1) but also want stability when features are correlated (L2). Elastic Net is the "best of both worlds" option.

| Method | Penalty Term | Key Behavior |
|---|---|---|
| LASSO | λ‖θ‖₁ | Drives weights to zero → feature selection |
| Ridge | λ‖θ‖₂² | Shrinks weights uniformly → smoother model |
| Elastic Net | λ[(1−α)‖θ‖₁ + α‖θ‖₂²] | Tunable mix of both behaviors |

---

## 4.4 Diagnostics — What's Wrong with My Model?

### Bias vs. Variance

**Bias** is the error from overly simplistic assumptions. A high-bias model doesn't have enough capacity to capture the true pattern. Think of fitting a straight line to data that's clearly curved. The model is "biased" toward simplicity.

**Variance** is the error from being too sensitive to the specific training data. A high-variance model memorizes noise — it performs great on training data but terribly on new data. Think of fitting a crazy wiggly curve that passes through every training point exactly, including the noisy outliers.

**The tradeoff:** You can't minimize both simultaneously. Simpler models have high bias but low variance. Complex models have low bias but high variance. The goal is to find the sweet spot where total error (bias² + variance) is minimized.

### Diagnosing Your Model

| Symptom | Diagnosis | What's happening | Remedies |
|---|---|---|---|
| High training error, training error ≈ test error | **Underfitting** (high bias) | Model is too simple to capture the pattern | Make the model more complex, add more features, train longer |
| Low training error, much higher test error | **Overfitting** (high variance) | Model memorized the training data including noise | Add regularization, get more training data, simplify the model, use dropout |
| Low training error, slightly higher test error | **Good fit** | The sweet spot | Keep it! |

### Error Analysis — "Why Is My Model Making Mistakes?"

Error analysis means looking at the specific examples your model gets wrong and categorizing them to find systematic patterns. Instead of just looking at aggregate numbers, you dig into the failures.

For example, if your image classifier misclassifies 50 images, you might find: 30 are mislabeled in the training data, 10 are blurry images, 7 are unusual angles, and 3 are genuine hard cases. Fixing the 30 mislabeled examples would give you the biggest improvement — and no amount of algorithm tuning would have found this.

Steps:
1. Look at misclassified examples on the validation set
2. Group them by common characteristics (type of error, source of difficulty)
3. Prioritize the largest groups — fixing these gives the biggest gains
4. Decide whether the fix is better data, better preprocessing, or a better model

### Ablative Analysis — "Which Parts of My Model Actually Help?"

Ablative analysis is the opposite of error analysis. Instead of asking "what went wrong," it asks "which components of my system are actually contributing?"

You start with your full system (which has many components: data cleaning, feature engineering, specific model architecture, regularization, etc.) and **remove components one at a time** to see how much performance drops. A large drop means that component is essential. A small drop means it's not contributing much.

> **Example:** Your spam classifier pipeline has: email parsing → feature extraction → TF-IDF weighting → PCA → L2-regularized logistic regression.
> - Remove PCA → accuracy drops from 96% to 95.8% → PCA isn't helping much
> - Remove TF-IDF → accuracy drops from 96% to 89% → TF-IDF is critical
> - Remove L2 regularization → accuracy drops from 96% to 93% → regularization matters

This tells you where to invest your effort: improving TF-IDF weighting would have the biggest impact.

---
---

# SUMMARY TABLE: WHEN TO USE WHAT

| Method | Best For | Simplicity | Key Strength |
|---|---|---|---|
| Linear Regression | Predicting numbers from data | Very simple | Interpretable, fast |
| Logistic Regression | Binary classification (yes/no) | Simple | Gives probabilities |
| SVM | Classification with clear margins | Moderate | Works well in high dimensions |
| Naive Bayes | Text classification, spam filtering | Very simple | Fast, works with little data |
| Decision Trees | Any prediction, needs interpretability | Simple | Easy to explain to anyone |
| Random Forest | Any prediction, needs accuracy | Moderate | Robust, hard to mess up |
| Gradient Boosting | Competitions, maximum accuracy | Moderate | Often the best performer on tabular data |
| k-NN | Quick prototyping, small datasets | Very simple | No training needed |
| K-Means | Grouping data into clusters | Simple | Fast, scalable |
| PCA | Reducing number of features | Simple | Speeds up other algorithms |
| Neural Networks | Complex patterns (images, text, speech) | Complex | Can learn almost anything given enough data |
| Reinforcement Learning | Sequential decision-making | Complex | Learns from trial and error |

---

*Source: Stanford CS 229 Machine Learning Cheatsheets by Afshine Amidi and Shervine Amidi.*
*Simplified explanations by Claude.*
