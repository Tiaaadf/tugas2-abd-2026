import datetime as dt

import duckdb
import polars as pl
import pytest

from src import queries as q

D = dt.date


@pytest.fixture
def con(tmp_path, monkeypatch):
    postings = pl.DataFrame(
        {
            "job_link": ["l1", "l2", "l3", "l4", "l5", "l6"],
            "job_title": ["Python Dev", "Python Dev", "Nurse", "Data Analyst", "Nurse", "Data Analyst"],
            "company": ["A", "A", "B", "B", "Unknown", "C"],
            "job_location": ["X"] * 6,
            "search_country": ["India", "India", "United States", "United States", "Unknown", "India"],
            "search_city": ["Delhi", "Delhi", "NYC", "NYC", "NYC", "Delhi"],
            "first_seen": [D(2024, 1, 1), D(2024, 1, 2), D(2024, 1, 2), D(2024, 1, 3), D(2024, 1, 3), D(2024, 1, 3)],
            "job_level": ["Associate", "Associate", "Mid senior", "Mid senior", "Unknown", "Associate"],
            "job_type": ["Remote", "Onsite", "Onsite", "Hybrid", "Unknown", "Remote"],
        }
    )
    skills = pl.DataFrame(
        {
            "job_link": ["l1", "l2", "l3", "l4", "l5", "l6"],
            "job_skills": ["python, sql", "python, excel", "nursing, care", "sql, excel", "care", "sql"],
        }
    )
    p_path = tmp_path / "postings.parquet"
    s_path = tmp_path / "skills.parquet"
    postings.write_parquet(p_path)
    skills.write_parquet(s_path)

    monkeypatch.setattr(q, "POSTINGS_PATH", p_path)
    monkeypatch.setattr(q, "SKILLS_PATH", s_path)
    return duckdb.connect()


# ---------- Query DuckDB ----------
def test_ringkasan_mengabaikan_unknown(con):
    r = q.query_ringkasan_lowongan(con).row(0, named=True)
    assert r["total_lowongan"] == 6
    assert r["total_perusahaan"] == 3  # A, B, C (Unknown tidak dihitung)
    assert r["total_negara"] == 2  # India, United States


def test_distribusi_negara_persen_100_dan_terurut(con):
    hasil = q.query_distribusi_lokasi(con, n=10)
    assert hasil["negara"].to_list() == ["India", "United States"]
    assert hasil["total_lowongan"].to_list() == [3, 2]
    assert hasil["persentase"].sum() == pytest.approx(100.0, abs=0.1)


def test_tren_terurut_naik_per_tanggal(con):
    hasil = q.query_tren_lowongan(con)
    assert hasil["periode"].to_list() == [D(2024, 1, 1), D(2024, 1, 2), D(2024, 1, 3)]
    assert hasil["total_lowongan"].to_list() == [1, 2, 3]


def test_top_skills_memecah_daftar_skill(con):
    hasil = q.query_top_skills(con, n=1)
    assert hasil["skill"][0] == "sql"
    assert hasil["total_lowongan"][0] == 3


# ---------- Filter ----------
def test_filter_negara_mengubah_top_skills(con):
    hasil = q.query_top_skills(con, n=10, filters={"negara": ["India"]})
    assert dict(zip(hasil["skill"], hasil["total_lowongan"])) == {"python": 2, "sql": 2, "excel": 1}


def test_filter_job_type_dan_tanggal(con):
    r = q.query_ringkasan_lowongan(con, {"job_type": ["Remote"]})
    assert r["total_lowongan"][0] == 2
    r = q.query_ringkasan_lowongan(con, {"tanggal": (D(2024, 1, 2), D(2024, 1, 2))})
    assert r["total_lowongan"][0] == 2


def test_filter_keyword_cari_judul_dan_skill(con):
    assert q.query_ringkasan_lowongan(con, {"keyword": "nurse"})["total_lowongan"][0] == 2  # judul
    assert q.query_ringkasan_lowongan(con, {"keyword": "excel"})["total_lowongan"][0] == 2  # skill


def test_filter_aman_dari_sql_injection(con):
    r = q.query_ringkasan_lowongan(con, {"keyword": "'; DROP TABLE postings; --"})
    assert r["total_lowongan"][0] == 0
    # tabel tetap utuh
    assert q.query_ringkasan_lowongan(con)["total_lowongan"][0] == 6


def test_filter_tanpa_hasil_mengembalikan_kosong(con):
    hasil = q.query_top_skills(con, n=5, filters={"negara": ["Atlantis"]})
    assert hasil.height == 0


# ---------- Transformasi Polars ----------
def test_moving_average():
    df = pl.DataFrame({"total_lowongan": [1, 2, 3, 4]})
    hasil = q.hitung_moving_average_polars(df, window_size=2)
    assert hasil["ma_2"].to_list() == [None, 1.5, 2.5, 3.5]


def test_moving_average_window_tidak_valid():
    with pytest.raises(ValueError):
        q.hitung_moving_average_polars(pl.DataFrame({"total_lowongan": [1, 2]}), window_size=0)


def test_deteksi_anomali_iqr():
    df = pl.DataFrame({"total_lowongan": [1, 1, 1, 1, 100]})
    hasil = q.deteksi_anomali_iqr_polars(df)
    assert hasil["is_outlier"].to_list() == [False, False, False, False, True]