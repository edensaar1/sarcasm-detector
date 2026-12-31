"""Prepare the headline dataset for Stage 1."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random


DATA_DIR = Path(__file__).resolve().parent / "data"
SOURCE = DATA_DIR.parent / "Sarcasm_Headlines_Dataset_v2.json"
SPLIT_DIR = DATA_DIR / "splits"
SEED = 42
TRAIN_FRACTION = 0.80
VALIDATION_FRACTION = 0.10
CLASS_NAMES = {0: "non-sarcastic", 1: "sarcastic"}


def load_headlines(path):
    """Read one JSON record per line and keep the text and its label."""
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or not {
                "headline", "is_sarcastic", "article_link"
            }.issubset(record):
                raise ValueError(f"Missing expected fields on line {line_number}")
            headline = record["headline"]
            label = record["is_sarcastic"]
            if not isinstance(headline, str) or not headline.strip():
                raise ValueError(f"Invalid headline on line {line_number}")
            if type(label) is not int or label not in CLASS_NAMES:
                raise ValueError(f"Invalid sarcasm label on line {line_number}")
            rows.append({"headline": headline, "is_sarcastic": label})
    return rows


def deduplicate(rows):
    """Keep the first copy of each headline and drop conflicting label groups."""
    groups = defaultdict(list)
    for row in rows:
        key = " ".join(row["headline"].casefold().split())
        groups[key].append(row)

    unique = []
    conflicting_rows = 0
    for copies in groups.values():
        labels = {row["is_sarcastic"] for row in copies}
        if len(labels) == 1:
            unique.append(copies[0])
        else:
            conflicting_rows += len(copies)
    return unique, conflicting_rows


def get_num_of_duplicates(rows, feature):
    """Count duplicate values in a specified feature."""

    values = [
        " ".join(row[feature].casefold().split())
        if isinstance(row[feature], str)
        else row[feature]
        for row in rows
    ]

    return len(values) - len(set(values))


def stratified_split(rows):
    """Shuffle and split each class separately to preserve its proportion."""
    rng = Random(SEED)
    splits = {"train": [], "validation": [], "test": []}
    for label in CLASS_NAMES:
        class_rows = [row for row in rows if row["is_sarcastic"] == label]
        rng.shuffle(class_rows)
        train_end = round(len(class_rows) * TRAIN_FRACTION)
        validation_end = train_end + round(len(class_rows) * VALIDATION_FRACTION)
        splits["train"].extend(class_rows[:train_end])
        splits["validation"].extend(class_rows[train_end:validation_end])
        splits["test"].extend(class_rows[validation_end:])
    for split in splits.values():
        rng.shuffle(split)
    return splits


def print_counts(name, rows):
    counts = Counter(row["is_sarcastic"] for row in rows)
    print(f"{name}: {len(rows):,} total | "
          f"{counts[0]:,} non-sarcastic | {counts[1]:,} sarcastic")
    return counts


def print_examples(training_rows):
    rng = Random(SEED)
    for label, name in CLASS_NAMES.items():
        headlines = [row["headline"] for row in training_rows
                     if row["is_sarcastic"] == label]
        examples = rng.sample(headlines, min(20, len(headlines)))
        print(f"\n{name.capitalize()} training examples")
        for number, headline in enumerate(examples, start=1):
            print(f"{number:2}. {headline}")


def get_data_statistics(rows,feature="headline",label_column="is_sarcastic"):
    """Compute statistics for the dataset."""
    num_of_samples = len(rows)
    class_counts = Counter(row[label_column] for row in rows)
    class_balance = {
        label: class_counts[label] / num_of_samples * 100
        if num_of_samples > 0 else 0.0
        for label in CLASS_NAMES
    }
    num_of_duplicates = get_num_of_duplicates(rows, feature)
    return {
        "num_of_samples": num_of_samples,
        "class_counts": class_counts,
        "class_balance": class_balance,
        "num_of_duplicates": num_of_duplicates,
    }


def print_data_stats(stats, name="Dataset"):
    table = [
        ("Number of samples", f"{stats['num_of_samples']:,}")
    ]
    for label, class_name in CLASS_NAMES.items():
        table.append((
            f"{class_name.capitalize()} samples",
            f"{stats['class_counts'][label]:,}"
        ))
    for label, class_name in CLASS_NAMES.items():
        table.append((
            f"{class_name.capitalize()} balance",
            f"{stats['class_balance'][label]:.2f}%"
        ))
    table.append((
        "Number of duplicates",
        f"{stats['num_of_duplicates']:,}"
    ))
    print(f"\n{name} Statistics")
    print("-" * 52)
    print(f"{'Statistic':<35} {'Value':>16}")
    print("-" * 52)
    for statistic, value in table:
        print(f"{statistic:<35} {value:>16}")
    print("-" * 52)


def print_split_stats(splits):
    """Print statistics for the train, validation and test datasets."""
    print("\nDataset Split Statistics")
    print("-" * 83)
    print(f"{'Dataset':<15}"
          f"{'Total':>10}"
          f"{'Sarcastic':>12}"
          f"{'Non-sarcastic':>16}"
          f"{'Sarcastic %':>14}"
          f"{'Non-sarcastic %':>16}")
    print("-" * 83)
    for name, rows in splits.items():
        stats = get_data_statistics(rows)
        total = stats["num_of_samples"]
        samples = stats["class_counts"]
        balance = stats["class_balance"]
        print(f"{name.capitalize():<15}"
              f"{total:>10,}"
              f"{samples[1]:>12,}"
              f"{samples[0]:>16,}"
              f"{balance[1]:>13.2f}%"
              f"{balance[0]:>15.2f}%")
    print("-" * 83)


def main():
    rows = load_headlines(SOURCE)

    raw_stats = get_data_statistics(rows)
    print_data_stats(raw_stats, "Raw Dataset")
    unique_rows, conflicting_rows = deduplicate(rows)
    cleaned_stats = get_data_statistics(unique_rows)
    print_data_stats(cleaned_stats, "without duplicates")

    splits = stratified_split(unique_rows)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        path = SPLIT_DIR / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as output:
            for row in split:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        print_counts(name.capitalize(), split)
    print_split_stats(splits)
    print_examples(splits["train"])
    print(f"\nSaved splits to {SPLIT_DIR}")


if __name__ == "__main__":
    main()