<p><img src="./assets/portfolio-banner.svg" width="100%" alt="Naive Bayes, from scratch" /></p>

# Naive Bayes, from scratch

**Machine learning foundations · Data Mining coursework, JBNU**

A categorical Naive Bayes classifier implemented with Python's standard library. The code exposes the probability calculations directly: class priors, conditional counts, Laplace smoothing, and maximum-a-posteriori prediction.

## Method

For a feature vector $x$, the predicted class is:

$$
\hat{c} = \arg\max_c P(c)\prod_j P(x_j\mid c)
$$

Conditional probabilities use add-one smoothing. The script normalises the class scores before printing the predicted label and its score.

## Run the included example

```bash
git clone https://github.com/andimsewon/NaiveBayes-Classifier.git
cd NaiveBayes-Classifier
python 202219364_ML_hw2.py --train playtennis.csv --test playtennis.csv
```

This command is a **smoke check on the training data**, not a held-out accuracy estimate. No third-party packages are required.

For evaluation, supply a separate test CSV with columns in the same order:

```bash
python 202219364_ML_hw2.py --train train.csv --test test.csv
```

The first row contains headers. The label is `LifestylePrediction` when present; otherwise the last column is used. Each test row must preserve the training schema, including the label-column position.

## Code walkthrough

| Function | Responsibility |
| :--- | :--- |
| `readCsv` | Read CSV headers and rows |
| `calculLabelCount` | Count class occurrences |
| `trainNaiveBayes` | Build priors and feature-value counts |
| `testNaiveBayes` | Apply smoothing, combine probabilities, and choose a label |

## Scope & limitations

- Features are categorical; continuous values require a separate discretisation step.
- The implementation multiplies probabilities directly, so many features can cause numerical underflow. Log-space scoring is a useful next step.
- The included dataset is small and intended for explaining the algorithm.
- No held-out benchmark or generalisation result is claimed.

[Source code](./202219364_ML_hw2.py) · [Example dataset](./playtennis.csv) · [Portfolio](https://andimsewon.github.io)
