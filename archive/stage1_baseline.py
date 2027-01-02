"""Fit a unigram count model and evaluate it on the validation split."""

import json
from math import inf, nextafter
from pathlib import Path
import pandas as pd

from matplotlib import pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

SPLIT_DIR = Path(__file__).resolve().parent / "data" / "splits"


def load_split(name):
    """Return the headlines and labels from one prepared split."""
    headlines = []
    labels = []
    with (SPLIT_DIR / f"{name}.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            headlines.append(row["headline"])
            labels.append(row["is_sarcastic"])
    return headlines, labels


def print_word_rankings(vectorizer, model, train_counts):
    """Rank words found in at least 20 training headlines."""
    # MultinomialNB orders the rows by class label: 0, then 1.
    non_sarcastic_log_prob, sarcastic_log_prob = model.feature_log_prob_
    table = pd.DataFrame({
        "Word": vectorizer.get_feature_names_out(),
        "Log ratio": sarcastic_log_prob - non_sarcastic_log_prob,
        # The count matrix stores one nonzero entry per word present in a headline.
        "Headlines": train_counts.getnnz(axis=0),
    })
    table = table[table["Headlines"] >= 20].sort_values("Log ratio", kind="stable")

    non_sarcastic = table.head(15).reset_index(drop=True)
    sarcastic = table.sort_values("Log ratio", ascending=False, kind="stable").head(15)
    sarcastic = sarcastic.reset_index(drop=True)
    ranking = pd.concat([sarcastic, non_sarcastic], axis=1, keys=["Sarcastic", "Non-sarcastic"])
    print("\nMost distinctive words")
    print(ranking.round(2).to_string(index=False))

def predict_with_threshold(probabilities, threshold):
    """
    Return predicted labels (0 or 1).

    Predict 1 when the sarcasm probability is
    greater than the threshold.
    Otherwise predict 0.
    """
    predictions = []
    for prob in probabilities:
        if prob > threshold:
            predictions.append(1)
        else:
            predictions.append(0)
    return predictions

def calculate_total_cost(y_true, y_pred):
    """
    Calculate the total misclassification cost.

    False positive: cost 3
    False negative: cost 1
    Correct prediction: cost 0
    """
    tot_cost = 0
    for true, pred in zip(y_true, y_pred):
        # False Negative 
        if true and not pred:
            tot_cost += 1
        # False Positive
        elif not true and pred:
            tot_cost += 3
        # Correct prediction
        else:
            continue
    return tot_cost

def evaluate_threshold(y_true, probabilities, threshold):
    """Print one row of the threshold comparison."""
    predictions = predict_with_threshold(probabilities, threshold)
    accuracy = accuracy_score(y_true, predictions)
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    cm = confusion_matrix(y_true, predictions, labels=[0, 1])
    tot_cost = calculate_total_cost(y_true, predictions)

    matrix = str(cm.tolist())
    print(
        f"{threshold:<24.17g} {accuracy:>9.2%} {precision:>9.2%} "
        f"{recall:>9.2%} {matrix:>26} {tot_cost:>10}"
    )
    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "confusion_matrix": cm.tolist(),
        "total_cost": tot_cost
    }

def find_best_threshold(y_true, probabilities):
    """Find the highest decision boundary with the lowest validation cost."""
    candidates = sorted(set(probabilities), reverse=True)
    # With a strict > rule, a cutoff just below the minimum predicts all positive.
    candidates.append(nextafter(candidates[-1], -inf))

    return min(
        candidates,
        key=lambda threshold: calculate_total_cost(
            y_true, predict_with_threshold(probabilities, threshold)
        ),
    )

def plot_misclassification_costs(results, C_fp=3, C_fn=1):
    """Plot the total cost of each threshold, split into FP and FN costs."""
    costs = pd.DataFrame({
        f"{rule}\n({row['threshold']:.4g})": {
            "False positive cost": C_fp * row["confusion_matrix"][0][1],
            "False negative cost": C_fn * row["confusion_matrix"][1][0],
        }
        for rule, row in results.items()
    }).T

    ax = costs.plot.bar(stacked=True, rot=0, figsize=(7, 5), color=["#8FB3D9", "#D9A05B"])
    for bars in ax.containers:
        ax.bar_label(bars, label_type="center")
    ax.bar_label(bars, labels=costs.sum(axis=1), padding=3, fontweight="bold")

    ax.set_title("Misclassification cost by decision threshold")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Total cost")
    ax.margins(y=0.2)

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    ax.figure.tight_layout()
    ax.figure.savefig(results_dir / "stage1_threshold_cost_comparison.png", dpi=150)
    plt.show()

def create_training_subsets(train_headlines, train_labels, training_sizes):
    """Create smaller training subsets for learning curve analysis."""
    subsets = [(train_headlines, train_labels)]
    headlines, labels = subsets[0]
    # Draw each smaller subset from the previous one, preserving class proportions.
    for size in reversed(training_sizes[:-1]):
        headlines, _, labels, _ = train_test_split(
            headlines, labels, train_size=size, stratify=labels, random_state=42)
        subsets.append((headlines, labels))
    return list(reversed(subsets))

def compute_learning_curve(subsets, validation_headlines, validation_labels):
    """Calculate validation accuracy for each training subset."""
    accuracies = []
    for headlines, labels in subsets:
        vectorizer = CountVectorizer()
        train_counts = vectorizer.fit_transform(headlines)
        validation_counts = vectorizer.transform(validation_headlines)
        model = MultinomialNB(alpha=1.0, fit_prior=False)
        model.fit(train_counts, labels)
        predictions = model.predict(validation_counts)
        accuracy = accuracy_score(validation_labels, predictions)
        accuracies.append(accuracy)

    return accuracies 

def print_learning_curve(training_sizes, accuracies):
    """Print validation accuracy for each training size."""
    print("\nLearning curve")
    print(f"{'Training size':>14} {'Validation accuracy':>20}")

    for size, accuracy in zip(training_sizes, accuracies):
        print(f"{size:>14,} {accuracy:>20.2%}")

def plot_learning_curve(training_sizes, accuracies):
    """Plot validation accuracy for each training size."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(training_sizes, [accuracy * 100 for accuracy in accuracies], marker="o")
    ax.margins(y=0.15)
    ax.set_title("Stage 1 Learning Curve")
    ax.set_xlabel("Number of training headlines")
    ax.set_ylabel("Validation accuracy (%)")

    # Display every training size on the x-axis.
    ax.set_xticks(training_sizes)
    ax.set_xticklabels([f"{size:,}" for size in training_sizes],rotation=45, ha="right")

    ax.grid(alpha=0.3)
    fig.tight_layout()

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    fig.savefig(results_dir / "stage1_learning_curve.png", dpi=150)
    plt.show()



def main():
    train_headlines, train_labels = load_split("train")
    validation_headlines, validation_labels = load_split("validation")

    vectorizer = CountVectorizer()
    train_counts = vectorizer.fit_transform(train_headlines)
    validation_counts = vectorizer.transform(validation_headlines)

    model = MultinomialNB(alpha=1.0, fit_prior=False)
    model.fit(train_counts, train_labels)
    predictions = model.predict(validation_counts)


    print(f"Training vocabulary: {len(vectorizer.vocabulary_):,} words")
    print(f"Validation accuracy: {accuracy_score(validation_labels, predictions):.2%}")
    print_word_rankings(vectorizer, model, train_counts)

    # Probabilities= P(sarcastic | headline) for each validation headline
    probabilities = model.predict_proba(validation_counts)[:, 1]
    best_threshold = find_best_threshold(validation_labels, probabilities)

    print("\nValidation threshold comparison (false positive = 3, false negative = 1)")
    print("Confusion matrix format: [[TN, FP], [FN, TP]]")
    print(
        f"{'Rule':<14} {'Threshold':<24} {'Accuracy':>9} {'Precision':>9} "
        f"{'Recall':>9} {'Confusion matrix':>26} {'Total cost':>10}")
    results = {}
    for name, threshold in (
        ("Default", 0.50),
        ("Theoretical", 0.75), # Theoretical=C_fp\(C_fp+C_fn)=0.75
        ("Empirical", best_threshold),
    ):
        print(f"{name:<14} ", end="")
        result = evaluate_threshold(validation_labels, probabilities, threshold)
        results[name] = result

    plot_misclassification_costs(results,C_fp=3,C_fn=1)

    ###########################
    # Learning curve analysis
    ###########################
    training_sizes = [500, 1_000, 2_000, 5_000, len(train_headlines)]
    subsets = create_training_subsets(train_headlines,train_labels,training_sizes)
    accuracies = compute_learning_curve(subsets,validation_headlines,validation_labels)

    print_learning_curve(training_sizes, accuracies)
    plot_learning_curve(training_sizes, accuracies)


if __name__ == "__main__":
    main()