from pathlib import Path

import duckdb
import polars as pl



# lokasi parquet lokal
PROJECT_ROOT = Path(__file__).resolve().parent.parent
POSTINGS_PATH = PROJECT_ROOT / "data" / "processed" / "linkedin_job_postings.parquet"
SKILLS_PATH = PROJECT_ROOT / "data" / "processed" / "job_skills.parquet"

# lokasi dataset di hugging face
HF_POSTINGS_PATH = (
    "hf://datasets/pwrpff/linkedin-jobs-skills-2024/"
    "linkedin_job_postings.parquet"
)
HF_SKILLS_PATH = (
    "hf://datasets/pwrpff/linkedin-jobs-skills-2024/"
    "job_skills.parquet"
)



# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def _execute_to_polars(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    params: list | None = None,
) -> pl.DataFrame:
    """Menjalankan query DuckDB (dengan parameter binding) menjadi Polars DataFrame."""
    params = params or []
    try:
        res = con.sql(sql, params=params)  # relation: .pl() / .to_arrow_table()
    except TypeError:
        res = con.execute(sql, params)
    # nama method berbeda antar versi DuckDB
    for name in ("pl", "to_arrow_table", "fetch_arrow_table", "arrow"):
        fn = getattr(res, name, None)
        if fn is None:
            continue
        try:
            out = fn()
        except Exception:
            continue
        return out if isinstance(out, pl.DataFrame) else pl.from_arrow(out)
    raise RuntimeError("Tidak bisa mengubah hasil DuckDB ke Polars")


def _register_parquet(con: duckdb.DuckDBPyConnection) -> None:
    """Mendaftarkan Parquet lokal atau Hugging Face sebagai view DuckDB."""

    # gunakan lokal jika kedua file tersedia
    if POSTINGS_PATH.is_file() and SKILLS_PATH.is_file():
        postings_path = POSTINGS_PATH.as_posix().replace("'", "''")
        skills_path = SKILLS_PATH.as_posix().replace("'", "''")

    # jika tidak, gunakan dataset Hugging Face
    else:
        try:
            con.execute("LOAD httpfs")
        except duckdb.Error:
            con.execute("INSTALL httpfs")
            con.execute("LOAD httpfs")

        postings_path = HF_POSTINGS_PATH
        skills_path = HF_SKILLS_PATH

    con.execute(f"""
        CREATE OR REPLACE VIEW postings AS
        SELECT * FROM read_parquet('{postings_path}')
    """)

    con.execute(f"""
        CREATE OR REPLACE VIEW skills AS
        SELECT * FROM read_parquet('{skills_path}')
    """)



def _title_col(con: duckdb.DuckDBPyConnection) -> str:
    """Nama kolom judul pekerjaan (ada typo 'job_tittle' di dokumentasi)."""
    cols = {r[0] for r in con.execute("DESCRIBE postings").fetchall()}
    for name in ("job_title", "job_tittle"):
        if name in cols:
            return name
    raise ValueError("Kolom judul pekerjaan (job_title / job_tittle) tidak ditemukan")


def _build_where(
    con: duckdb.DuckDBPyConnection,
    filters: dict | None,
    base: list[str] | None = None,
) -> tuple[str, list]:
    """
    Membangun klausa WHERE (alias tabel: p) + daftar parameter.

    filters (semua opsional):
        negara   : list[str]  -> search_country
        job_type : list[str]
        job_level: list[str]
        tanggal  : (date_awal, date_akhir) -> first_seen
        keyword  : str        -> judul pekerjaan ATAU skill
    """
    filters = filters or {}
    conds = list(base or [])
    params: list = []

    for key, col in (
        ("negara", "p.search_country"),
        ("job_type", "p.job_type"),
        ("job_level", "p.job_level"),
    ):
        vals = filters.get(key)
        if vals:
            conds.append(f"{col} IN ({', '.join(['?'] * len(vals))})")
            params.extend(vals)

    tgl = filters.get("tanggal")
    if tgl and len(tgl) == 2:
        conds.append("p.first_seen BETWEEN ? AND ?")
        params.extend([tgl[0], tgl[1]])

    kw = (filters.get("keyword") or "").strip()
    if kw:
        title = _title_col(con)
        conds.append(
            f"(p.{title} ILIKE ? OR EXISTS ("
            "SELECT 1 FROM skills s WHERE s.job_link = p.job_link AND s.job_skills ILIKE ?))"
        )
        like = f"%{kw}%"
        params.extend([like, like])

    where = f"WHERE {' AND '.join(conds)}" if conds else ""
    return where, params


# ---------------------------------------------------------------------------
# Opsi filter
# ---------------------------------------------------------------------------
def query_opsi_filter(con: duckdb.DuckDBPyConnection) -> dict:
    """Mengambil nilai unik untuk widget filter di sidebar."""
    _register_parquet(con)

    def _distinct(col: str) -> list[str]:
        rows = con.execute(
            f"SELECT DISTINCT {col} FROM postings "
            f"WHERE {col} IS NOT NULL AND {col} != 'Unknown' ORDER BY 1"
        ).fetchall()
        return [r[0] for r in rows]

    tgl_min, tgl_max = con.execute(
        "SELECT MIN(first_seen), MAX(first_seen) FROM postings"
    ).fetchone()

    return {
        "negara": _distinct("search_country"),
        "job_type": _distinct("job_type"),
        "job_level": _distinct("job_level"),
        "tgl_min": tgl_min,
        "tgl_max": tgl_max,
    }


# ---------------------------------------------------------------------------
# Query analitik (semua menerima `filters`)
# ---------------------------------------------------------------------------
def query_ringkasan_lowongan(
    con: duckdb.DuckDBPyConnection,
    filters: dict | None = None,
) -> pl.DataFrame:
    """Menghitung ringkasan umum data lowongan pekerjaan."""

    _register_parquet(con)
    where, params = _build_where(con, filters)

    sql = f"""
        SELECT
            COUNT(*) AS total_lowongan,
            COUNT(DISTINCT p.company) FILTER (
                WHERE p.company != 'Unknown'
            ) AS total_perusahaan,
            COUNT(DISTINCT p.job_location) FILTER (
                WHERE p.job_location != 'Unknown'
            ) AS total_lokasi,
            COUNT(DISTINCT p.search_country) FILTER (
                WHERE p.search_country != 'Unknown'
            ) AS total_negara
        FROM postings p
        {where};
    """

    return _execute_to_polars(con, sql, params)


def query_distribusi_lokasi(
    con: duckdb.DuckDBPyConnection,
    n: int = 10,
    filters: dict | None = None,
) -> pl.DataFrame:
    """Menghitung jumlah lowongan berdasarkan negara."""

    _register_parquet(con)
    where, params = _build_where(con, filters, ["p.search_country != 'Unknown'"])

    sql = f"""
        SELECT
            p.search_country AS negara,
            COUNT(*) AS total_lowongan,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS persentase
        FROM postings p
        {where}
        GROUP BY p.search_country
        ORDER BY total_lowongan DESC
        LIMIT {int(n)};
    """

    return _execute_to_polars(con, sql, params)


def query_distribusi_kota(
    con: duckdb.DuckDBPyConnection,
    n: int = 10,
    filters: dict | None = None,
) -> pl.DataFrame:
    """Menghitung jumlah lowongan berdasarkan kota."""

    _register_parquet(con)
    where, params = _build_where(con, filters, ["p.search_city != 'Unknown'"])

    sql = f"""
        SELECT
            p.search_city AS kota,
            p.search_country AS negara,
            COUNT(*) AS total_lowongan
        FROM postings p
        {where}
        GROUP BY p.search_city, p.search_country
        ORDER BY total_lowongan DESC
        LIMIT {int(n)};
    """

    return _execute_to_polars(con, sql, params)


def query_tren_lowongan(
    con: duckdb.DuckDBPyConnection,
    filters: dict | None = None,
) -> pl.DataFrame:
    """Menghitung tren jumlah lowongan berdasarkan tanggal."""

    _register_parquet(con)
    where, params = _build_where(con, filters, ["p.first_seen IS NOT NULL"])

    sql = f"""
        SELECT
            p.first_seen AS periode,
            COUNT(*) AS total_lowongan
        FROM postings p
        {where}
        GROUP BY p.first_seen
        ORDER BY periode ASC;
    """

    return _execute_to_polars(con, sql, params)


def _distribusi_kolom(
    con: duckdb.DuckDBPyConnection,
    kolom: str,
    filters: dict | None,
) -> pl.DataFrame:
    _register_parquet(con)
    where, params = _build_where(con, filters, [f"p.{kolom} != 'Unknown'"])

    sql = f"""
        SELECT
            p.{kolom} AS {kolom},
            COUNT(*) AS total_lowongan,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS persentase
        FROM postings p
        {where}
        GROUP BY p.{kolom}
        ORDER BY total_lowongan DESC;
    """
    return _execute_to_polars(con, sql, params)


def query_distribusi_job_type(
    con: duckdb.DuckDBPyConnection,
    filters: dict | None = None,
) -> pl.DataFrame:
    """Menghitung distribusi jenis pekerjaan."""
    return _distribusi_kolom(con, "job_type", filters)


def query_distribusi_job_level(
    con: duckdb.DuckDBPyConnection,
    filters: dict | None = None,
) -> pl.DataFrame:
    """Menghitung distribusi level jabatan."""
    return _distribusi_kolom(con, "job_level", filters)


def query_top_perusahaan(
    con: duckdb.DuckDBPyConnection,
    n: int = 10,
    filters: dict | None = None,
) -> pl.DataFrame:
    """Mengambil perusahaan dengan jumlah lowongan terbanyak."""

    _register_parquet(con)
    where, params = _build_where(con, filters, ["p.company != 'Unknown'"])

    sql = f"""
        SELECT
            p.company AS company,
            COUNT(*) AS total_lowongan
        FROM postings p
        {where}
        GROUP BY p.company
        ORDER BY total_lowongan DESC
        LIMIT {int(n)};
    """

    return _execute_to_polars(con, sql, params)


def query_top_skills(
    con: duckdb.DuckDBPyConnection,
    n: int = 10,
    filters: dict | None = None,
) -> pl.DataFrame:
    """Mengambil keterampilan yang paling banyak dibutuhkan (mengikuti filter)."""

    _register_parquet(con)
    where, params = _build_where(con, filters)

    sql = f"""
        WITH base AS (
            SELECT p.job_link
            FROM postings p
            {where}
        ),
        skill_individual AS (
            SELECT DISTINCT
                s.job_link AS job_link,
                TRIM(UNNEST(STRING_SPLIT(s.job_skills, ','))) AS skill
            FROM skills s
            JOIN base b ON s.job_link = b.job_link
        )
        SELECT
            skill,
            COUNT(*) AS total_lowongan
        FROM skill_individual
        WHERE skill != ''
        GROUP BY skill
        ORDER BY total_lowongan DESC
        LIMIT {int(n)};
    """

    return _execute_to_polars(con, sql, params)


def query_detail_lowongan(
    con: duckdb.DuckDBPyConnection,
    limit: int = 1000,
    filters: dict | None = None,
) -> pl.DataFrame:
    """Cuplikan data lowongan terfilter untuk tabel detail."""

    _register_parquet(con)
    title = _title_col(con)
    where, params = _build_where(con, filters)

    sql = f"""
        SELECT
            p.{title} AS job_title,
            p.company,
            p.job_location,
            p.search_country,
            p.job_level,
            p.job_type,
            p.first_seen,
            p.job_link
        FROM postings p
        {where}
        ORDER BY p.first_seen DESC
        LIMIT {int(limit)};
    """

    return _execute_to_polars(con, sql, params)


# ---------------------------------------------------------------------------
# Transformasi Polars
# ---------------------------------------------------------------------------
def hitung_moving_average_polars(
    df: pl.DataFrame,
    col_name: str = "total_lowongan",
    window_size: int = 3
) -> pl.DataFrame:
    """Menghitung rata-rata bergerak menggunakan Polars."""

    if window_size <= 0:
        raise ValueError("window_size harus lebih besar dari 0")

    if col_name not in df.columns:
        raise ValueError(f"Kolom {col_name} tidak ditemukan")

    return df.with_columns(
        pl.col(col_name)
        .rolling_mean(window_size=window_size)
        .round(2)
        .alias(f"ma_{window_size}")
    )


def deteksi_anomali_iqr_polars(
    df: pl.DataFrame,
    col_name: str = "total_lowongan",
    multiplier: float = 1.5
) -> pl.DataFrame:
    """Mendeteksi pencilan menggunakan metode Interquartile Range."""

    if col_name not in df.columns:
        raise ValueError(f"Kolom {col_name} tidak ditemukan")

    if multiplier <= 0:
        raise ValueError("multiplier harus lebih besar dari 0")

    q1 = df[col_name].quantile(0.25)
    q3 = df[col_name].quantile(0.75)

    iqr = q3 - q1
    lower_bound = q1 - (multiplier * iqr)
    upper_bound = q3 + (multiplier * iqr)

    return df.with_columns(
        (
            (pl.col(col_name) < lower_bound)
            | (pl.col(col_name) > upper_bound)
        ).alias("is_outlier")
    )