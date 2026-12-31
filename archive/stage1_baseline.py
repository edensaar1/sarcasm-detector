"""Fit a unigram count model and evaluate it on the validation split."""

import json
from math import inf, nextafter
from pathlib import Path
import numpy as np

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
    words = vectorizer.get_feature_names_out()
    # The count matrix stores one nonzero entry per word present in a headline.
    document_frequencies = train_counts.getnnz(axis=0)
    # MultinomialNB orders the rows by class label: 0, then 1.
    non_sarcastic_log_prob, sarcastic_log_prob = model.feature_log_prob_
    scores = sarcastic_log_prob - non_sarcastic_log_prob

    eligible = document_frequencies >= 20
    words = words[eligible]
    scores = scores[eligible]
    document_frequencies = document_frequencies[eligible]

    ranked_words = []
    ranked_scores = []
    

    for title, order in (
        ("Most associated with sarcasm", (-scores).argsort(kind="stable")),
        ("Most associated with non-sarcasm", scores.argsort(kind="stable")),
    ):
        print(f"\n{title}")
        print(f"{'Word':<20} {'Log ratio':>10} {'Training headlines':>18}")
        for index in order[:15]:
            print(
                f"{words[index]:<20} {scores[index]:>+10.4f} "
                f"{document_frequencies[index]:>18,}"
            )
            ranked_words.append(words[index])
            ranked_scores.append(scores[index])
    return ranked_words, ranked_scores
                
def plot_word_rankings(words, scores):
    """Plot the most distinctive words for each class."""

    ranked = sorted(
        zip(words, scores),
        key=lambda item: item[1],
        reverse=True
    )

    words, scores = zip(*ranked)

    colors = [
        "#2D8068" if score > 0 else "#4C78A8"
        for score in scores
    ]

    fig, ax = plt.subplots(figsize=(10, 12))

    positions = range(len(words))

    bars = ax.barh(
        positions, scores, color=colors, height=0.75
    )

    ax.invert_yaxis()

    # Remove the original Y-axis labels
    ax.set_yticks([])

    # Zero reference line
    ax.axvline(0, color="gray", linewidth=1)

    # Symmetric x-axis
    limit = max(abs(score) for score in scores) or 1
    ax.set_xlim(-limit * 1.2, limit * 1.2)

    # Place words next to the zero line
    offset = limit * 0.025

    for i, (word, score) in enumerate(zip(words, scores)):
        ax.text(
            -offset if score > 0 else offset,
            i,
            word,
            ha="right" if score > 0 else "left",
            va="center",
            fontsize=10
        )

    # Display scores at the ends of the bars
    ax.bar_label(
        bars,
        labels=[f"{score:+.2f}" for score in scores],
        padding=4,
        fontsize=9
    )

    ax.set_title("Most Distinctive Words by Class")
    ax.set_xlabel("Log-Likelihood Ratio", labelpad=25)

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    # Separate the two groups
    positive_count = sum(score > 0 for score in scores)

    if 0 < positive_count < len(scores):
        ax.axhline(
            positive_count - 0.5,
            color="gray",
            linestyle="--",
            linewidth=0.8,
            alpha=0.5
        )

    # Class labels
    ax.text(
        0.25, -0.04, "Non-Sarcastic",
        transform=ax.transAxes,
        ha="center",
        color="#4C78A8"
    )

    ax.text(
        0.75, -0.04, "Sarcastic",
        transform=ax.transAxes,
        ha="center",
        color="#2D8068"
    )

    # Remove unnecessary borders
    ax.spines[["top", "right", "left"]].set_visible(False)

    fig.tight_layout()

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)

    fig.savefig(
        results_dir / "stage1_word_rankings.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()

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
    rules = list(results.keys())

    thresholds = [
        results[rule]["threshold"]
        for rule in rules
    ]

    # Extract the number of false positives and false negatives
    fp_counts = np.array([
        results[rule]["confusion_matrix"][0][1]
        for rule in rules
    ])

    fn_counts = np.array([
        results[rule]["confusion_matrix"][1][0]
        for rule in rules
    ])

    # Calculate misclassification costs
    fp_costs = C_fp * fp_counts
    fn_costs = C_fn * fn_counts
    total_costs = fp_costs + fn_costs

    x = np.arange(len(rules))

    fig, ax = plt.subplots(figsize=(7, 5))

    # False positive costs
    fp_bars = ax.bar(
        x,
        fp_costs,
        width=0.55,
        color="#426B9A",
        label="False Positive Cost"
    )

    # False negative costs
    fn_bars = ax.bar(
        x,
        fn_costs,
        bottom=fp_costs,
        width=0.55,
        color="#D9A05B",
        label="False Negative Cost"
    )

    # Display FP count, cost per error, and resulting cost
    ax.bar_label(
        fp_bars,
        labels=[
            f"{fp} FP × {C_fp}\n= {cost}"
            for fp, cost in zip(fp_counts, fp_costs)
        ],
        label_type="center",
        color="white",
        fontsize=10
    )

    # Display FN count, cost per error, and resulting cost
    ax.bar_label(
        fn_bars,
        labels=[
            f"{fn} FN × {C_fn}\n= {cost}"
            for fn, cost in zip(fn_counts, fn_costs)
        ],
        label_type="center",
        color="#222222",
        fontsize=10
    )

    # Display total cost above each bar
    ax.bar_label(
        fn_bars,
        labels=[str(cost) for cost in total_costs],
        label_type="edge",
        padding=5,
        fontsize=11,
        fontweight="bold"
    )

    # Configure x-axis labels
    ax.set_xticks(x)
    ax.set_xticklabels([
    f"{rule}\n({str(f'{threshold:.5f}').rstrip('0').rstrip('.')})"
    for rule, threshold in zip(rules, thresholds)
    ])

    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Total Misclassification Cost")
    ax.set_title("Misclassification Cost by Decision Threshold")

    ax.set_ylim(0, max(total_costs) * 1.2)

    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="upper right")

    fig.tight_layout()

    # Save the plot
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)

    fig.savefig(
        results_dir / "stage1_threshold_cost_comparison.png",
        dpi=150,
        bbox_inches="tight"
    )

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
    ranked_words,ranked_scores=print_word_rankings(vectorizer, model, train_counts)
    plot_word_rankings(ranked_words, ranked_scores)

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
    training_sizes = [500,1_000,2_000,5_000,10_000,15_000,20_000,len(train_headlines)]
    subsets = create_training_subsets(train_headlines,train_labels,training_sizes)
    accuracies = compute_learning_curve(subsets,validation_headlines,validation_labels)

    print_learning_curve(training_sizes, accuracies)
    plot_learning_curve(training_sizes, accuracies)


if __name__ == "__main__":
    main()