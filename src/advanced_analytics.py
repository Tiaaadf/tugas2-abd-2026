
from pathlib import Path

import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "linkedin_job_postings.parquet"


def train_job_level_model(data_path=DATA_PATH, sample_size=200_000):
    # membaca kolom yang dibutuhkan
    data = pl.read_parquet(
        data_path,
        columns=["job_title", "job_level"],
    )

    # membersihkan data kosong
    data = data.drop_nulls(["job_title", "job_level"])
    data = data.filter(
        (pl.col("job_title").str.strip_chars() != "")
        & (pl.col("job_level").str.strip_chars() != "")
    )

    # mengambil sampel agar penggunaan memori lebih ringan
    if data.height > sample_size:
        data = data.sample(
            n=sample_size,
            seed=42,
            shuffle=True,
        )

    # mengubah data menjadi list
    x = data["job_title"].to_list()
    y = data["job_level"].to_list()

    # membagi data training dan testing
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # membuat pipeline TF-IDF dan Logistic Regression
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=30_000,
                ngram_range=(1, 2),
                stop_words="english",
                min_df=2,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    # melatih model
    model.fit(x_train, y_train)

    # melakukan prediksi pada data testing
    predictions = model.predict(x_test)

    # menghitung evaluasi
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
    )

    return {
        "model": model,
        "macro_f1": macro_f1,
        "classification_report": report,
        "train_size": len(x_train),
        "test_size": len(x_test),
        "sample_size": len(x),
    }
