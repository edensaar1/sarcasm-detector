from os import name

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent / "data"
SOURCE = DATA_DIR.parent / "Sarcasm_Headlines_Dataset_v2.json"
SPLIT_DIR = DATA_DIR / "splits"


def load_data(
    file_path: str | Path,
    columns_to_drop: list[str] | None = None
) -> pd.DataFrame:
    df = pd.read_json(file_path, lines=True)

    if columns_to_drop is not None:
        df = df.drop(columns=columns_to_drop)

    return df


def save_data(
    df: pd.DataFrame,
    file_path: str | Path
) -> None:
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_json(
        file_path,
        orient="records",
        lines=True,
        force_ascii=False
    )


def remove_duplicates(df: pd.DataFrame, subset: list[str] | None = None) :
    num_of_duplicates = df.duplicated(subset=subset).sum() if subset else df.duplicated().sum()
    duplicates = df[df.duplicated(subset=subset, keep=False)] if subset else df[df.duplicated(keep=False)]
    return df.drop_duplicates(subset=subset),num_of_duplicates,duplicates

def remove_missing_values(df: pd.DataFrame, subset: list[str] | None = None) -> pd.DataFrame:
    missing_values = df[subset].isnull().sum().sum() if subset else df.isnull().sum().sum()
    return df.dropna(subset=subset),missing_values

def clean_data(df: pd.DataFrame,duplicate_subset: list[str] | None = None,missing_values_subset: list[str] | None = None) -> pd.DataFrame:
    df,num_of_duplicates,duplicates=remove_duplicates(df, subset=duplicate_subset)
    df,missing_values=remove_missing_values(df, subset=missing_values_subset)
    return df,num_of_duplicates,duplicates,missing_values

def split_data(
    df: pd.DataFrame,
    label_column: str,
    test_size: float = 0.1,
    validation_size: float = 0.1,
    random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    train_df, temp_df = train_test_split(
        df,
        test_size=test_size + validation_size,
        random_state=random_state,
        stratify=df[label_column]
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_size / (test_size + validation_size),
        random_state=random_state,
        stratify=temp_df[label_column]
    )

    return train_df, val_df, test_df


def get_data_statistics(df: pd.DataFrame,label_column: str | None = None) -> dict:
    stats = {
        "num_of_samples": len(df),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }

    if label_column is not None:
        stats["class_counts"] = df[label_column].value_counts().to_dict()
        stats["class_balances"] = {k: f"{v:.2%}" for k, v in df[label_column].value_counts(normalize=True).to_dict().items()}
    return stats


def get_split_statistics(train_df: pd.DataFrame,validation_df: pd.DataFrame,test_df: pd.DataFrame,
    label_column: str | None = None) -> dict:
    splits = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df,
    }
    return {
        name: {
            "num_of_samples": len(df),
            "class_counts": (
                df[label_column].value_counts().to_dict()
                if label_column is not None else None
            ),
            "class_balances": (
                {k: f"{v:.2%}" for k, v in df[label_column].value_counts(normalize=True).to_dict().items()}
                if label_column is not None else None           
            )       
        }
        for name, df in splits.items()
    }


def print_statistics(stats: dict, title: str = None) -> None:
    if title:
        print(f"\n{title}")

    for key, value in stats.items():
        print(f"{key}: {value}")