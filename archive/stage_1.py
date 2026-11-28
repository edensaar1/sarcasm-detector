"""Fit a unigram count model and evaluate it on the validation split."""

import json
from math import inf, nextafter
from pathlib import Path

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
# from archive.prepare_data import DATA_DIR
from data_preparation import *

DATA_DIR = Path(__file__).resolve().parent / "data"
SOURCE = DATA_DIR.parent / "Sarcasm_Headlines_Dataset_v2.json"
SPLIT_DIR = DATA_DIR / "splits"


def prepare_data() -> tuple[pd.DataFrame, dict, dict]:
    df=load_data(SOURCE, columns_to_drop=["article_link"])

    # Show initial data statistics
    raw_stats = get_data_statistics(df, "is_sarcastic")
    print_statistics(raw_stats, "Initial data statistics:")
   
    # Remove duplicates and missing values
    df,num_of_duplicates,missing_values,duplicates=clean_data(df, duplicate_subset=["headline"], missing_values_subset=["headline", "is_sarcastic"])
    
    # Show data statistics after cleaning
    cleaned_stats = get_data_statistics(df, "is_sarcastic")
    print_statistics(cleaned_stats, "After removing duplicates:")

    save_data(df, DATA_DIR / "cleaned_data.jsonl")
    return df,raw_stats,cleaned_stats

 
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
    print(f"\nEligible words (found in at least 20 training headlines): {len(words)}")

    ranked_words = []
    ranked_scores = []

    scores = scores[eligible]
    document_frequencies = document_frequencies[eligible]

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
        if true and not pred:
            tot_cost += 1
        elif not true and pred:
            tot_cost += 3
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


def plot_learning_curve(train_headlines, train_labels, validation_headlines, validation_labels):
    """Measure validation accuracy as the number of training headlines grows."""
    training_sizes = [500, 1_000, 2_000, 5_000, len(train_headlines)]
    subsets = [(train_headlines, train_labels)]
    headlines, labels = subsets[0]
    # Draw each smaller subset from the previous one, preserving class proportions.
    for size in reversed(training_sizes[:-1]):
        headlines, _, labels, _ = train_test_split(
            headlines, labels, train_size=size, stratify=labels, random_state=42)
        subsets.append((headlines, labels))

    print("\nLearning curve")
    print(f"{'Training size':>14} {'Validation accuracy':>20}")
    accuracies = []
    for size, (headlines, labels) in zip(training_sizes, reversed(subsets)):
        vectorizer = CountVectorizer()
        train_counts = vectorizer.fit_transform(headlines)
        validation_counts = vectorizer.transform(validation_headlines)
        model = MultinomialNB(alpha=1.0, fit_prior=False)
        model.fit(train_counts, labels)
        accuracy = accuracy_score(validation_labels, model.predict(validation_counts))
        accuracies.append(accuracy * 100)
        print(f"{size:>14,} {accuracy:>20.2%}")

    fig, ax = plt.subplots()
    ax.plot(training_sizes, accuracies, marker="o")
    ax.set_title("Stage 1 Learning Curve")
    ax.set_xlabel("Number of training headlines")
    ax.set_ylabel("Validation accuracy (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    fig.savefig(results_dir / "stage1_learning_curve.png", dpi=150)
    plt.show()


def main():

    df, _, _ = prepare_data()
    train_df, validation_df, test_df = split_data(df,"is_sarcastic",test_size=0.1,validation_size=0.1,random_state=42)

    split_stats = get_split_statistics(train_df, validation_df, test_df, "is_sarcastic")

    print_statistics(split_stats, "Split statistics:")
  
    save_data(train_df, DATA_DIR / "splits" / "train.jsonl")
    save_data(validation_df, DATA_DIR / "splits" / "validation.jsonl")
    save_data(test_df, DATA_DIR / "splits" / "test.jsonl")

    train_headlines, train_labels = train_df["headline"].tolist(), train_df["is_sarcastic"].tolist()
    validation_headlines, validation_labels = validation_df["headline"].tolist(), validation_df["is_sarcastic"].tolist()
    test_headlines, test_labels = test_df["headline"].tolist(), test_df["is_sarcastic"].tolist()   



# Initialize the vectorizer and transform the data
    vectorizer = CountVectorizer()
    train_counts = vectorizer.fit_transform(train_headlines)
    validation_counts = vectorizer.transform(validation_headlines)

# Train the Multinomial Naive Bayes model with uniform class priors
    model = MultinomialNB(alpha=1.0, fit_prior=False)
    model.fit(train_counts, train_labels)
    predictions = model.predict(validation_counts)

    print(f"Training vocabulary: {len(vectorizer.vocabulary_):,} words")
    print(f"Validation accuracy: {accuracy_score(validation_labels, predictions):.2%}")
    ranked_words, ranked_scores = print_word_rankings(vectorizer, model, train_counts)
    plot_word_rankings(ranked_words, ranked_scores)

    probabilities = model.predict_proba(validation_counts)[:, 1]
    best_threshold = find_best_threshold(validation_labels, probabilities)

    print("\nValidation threshold comparison (false positive = 3, false negative = 1)")
    print("Confusion matrix format: [[TN, FP], [FN, TP]]")
    print(
        f"{'Rule':<14} {'Threshold':<24} {'Accuracy':>9} {'Precision':>9} "
        f"{'Recall':>9} {'Confusion matrix':>26} {'Total cost':>10}")
    for name, threshold in (
        ("Default", 0.50),
        ("Theoretical", 0.75),
        ("Empirical", best_threshold),
    ):
        print(f"{name:<14} ", end="")
        evaluate_threshold(validation_labels, probabilities, threshold)

    plot_learning_curve(train_headlines, train_labels, validation_headlines, validation_labels)


if __name__ == "__main__":
    main()
