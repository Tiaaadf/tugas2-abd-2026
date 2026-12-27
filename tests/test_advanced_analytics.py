
import polars as pl

from src.advanced_analytics import train_job_level_model


def test_train_job_level_model(tmp_path):
    # membuat data contoh untuk pengujian
    data = pl.DataFrame({
        "job_title": (
            ["junior assistant support"] * 20
            + ["senior manager director"] * 20
        ),
        "job_level": (
            ["Associate"] * 20
            + ["Mid senior"] * 20
        ),
    })

    # menyimpan data contoh ke parquet sementara
    data_path = tmp_path / "sample_jobs.parquet"
    data.write_parquet(data_path)

    # menjalankan fungsi training
    result = train_job_level_model(
        data_path=data_path,
        sample_size=100,
    )

    # memastikan hasil training tersedia
    assert result["model"] is not None
    assert result["sample_size"] == 40
    assert result["train_size"] == 32
    assert result["test_size"] == 8
    assert 0 <= result["macro_f1"] <= 1
    assert "precision" in result["classification_report"]
