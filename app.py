import datetime as dt
from pathlib import Path

import duckdb
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from src import queries

st.set_page_config(
    page_title="Pasar Kerja Global",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Data layer: koneksi dibuat per fungsi, hasil agregasi di-cache.
# `filters` berisi list/tuple/str biasa sehingga bisa di-hash oleh st.cache_data.
# ---------------------------------------------------------------------------
def _con() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()


@st.cache_data(show_spinner="Memuat opsi filter...")
def get_opsi() -> dict:
    return queries.query_opsi_filter(_con())


@st.cache_data(show_spinner="Menghitung ringkasan...")
def get_ringkasan(f: dict) -> pl.DataFrame:
    return queries.query_ringkasan_lowongan(_con(), f)


@st.cache_data(show_spinner=False)
def get_tren(f: dict) -> pl.DataFrame:
    return queries.query_tren_lowongan(_con(), f)


@st.cache_data(show_spinner=False)
def get_job_type(f: dict) -> pl.DataFrame:
    return queries.query_distribusi_job_type(_con(), f)


@st.cache_data(show_spinner=False)
def get_job_level(f: dict) -> pl.DataFrame:
    return queries.query_distribusi_job_level(_con(), f)


@st.cache_data(show_spinner=False)
def get_negara(n: int, f: dict) -> pl.DataFrame:
    return queries.query_distribusi_lokasi(_con(), n, f)


@st.cache_data(show_spinner=False)
def get_kota(n: int, f: dict) -> pl.DataFrame:
    return queries.query_distribusi_kota(_con(), n, f)


@st.cache_data(show_spinner=False)
def get_perusahaan(n: int, f: dict) -> pl.DataFrame:
    return queries.query_top_perusahaan(_con(), n, f)


@st.cache_data(show_spinner="Menghitung skill...")
def get_skills(n: int, f: dict) -> pl.DataFrame:
    return queries.query_top_skills(_con(), n, f)


@st.cache_data(show_spinner=False)
def get_detail(limit: int, f: dict) -> pl.DataFrame:
    return queries.query_detail_lowongan(_con(), limit, f)


# ---------------------------------------------------------------------------
# Hasil model (dilatih offline oleh scripts/train_model.py; dashboard hanya membaca)
# ---------------------------------------------------------------------------
HF_DATASET = "jelitaaufa/linkedin-jobs-skills"
_LOKAL = Path(__file__).resolve().parent / "data" / "processed"
_FILE_MODEL = {
    "ringkasan": "model_ringkasan.parquet",
    "per_kelas": "model_per_kelas.parquet",
    "confusion": "model_confusion.parquet",
    "fitur": "model_fitur.parquet",
}


def _sumber_hasil(nama: str) -> str:
    lokal = _LOKAL / nama
    return lokal.as_posix() if lokal.exists() else f"hf://datasets/{HF_DATASET}/{nama}"


@st.cache_data(show_spinner="Memuat hasil model...")
def get_hasil_model() -> dict:
    con = duckdb.connect()
    hasil = {}
    for kunci, nama in _FILE_MODEL.items():
        path = _sumber_hasil(nama).replace("'", "''")
        hasil[kunci] = con.sql(f"SELECT * FROM read_parquet('{path}')").pl()
    return hasil


def _angka(ring: pl.DataFrame, kunci: str, default: float = 0.0) -> float:
    r = ring.filter(pl.col("kunci") == kunci)
    return r["nilai_num"][0] if r.height and r["nilai_num"][0] is not None else default


def _teks(ring: pl.DataFrame, kunci: str, default: str = "-") -> str:
    r = ring.filter(pl.col("kunci") == kunci)
    return r["nilai_teks"][0] if r.height and r["nilai_teks"][0] is not None else default


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
try:
    opsi = get_opsi()
except (FileNotFoundError, duckdb.Error) as e:
    st.error(f"Data tidak bisa dibaca: {e}\n\nPastikan Parquet ada di data/processed/ (lokal) atau di HuggingFace Datasets.")
    st.stop()

st.sidebar.header("🔍 Filter Analisis")

negara_sel = st.sidebar.multiselect("Negara", opsi["negara"], placeholder="Semua negara")
type_sel = st.sidebar.multiselect("Tipe kerja", opsi["job_type"], placeholder="Semua tipe")
level_sel = st.sidebar.multiselect("Level jabatan", opsi["job_level"], placeholder="Semua level")

tgl_min, tgl_max = opsi["tgl_min"], opsi["tgl_max"]
rentang = st.sidebar.date_input(
    "Rentang tanggal (first_seen)",
    value=(tgl_min, tgl_max),
    min_value=tgl_min,
    max_value=tgl_max,
)
keyword = st.sidebar.text_input("Kata kunci posisi / skill", placeholder="mis. python, nurse")

st.sidebar.divider()
st.sidebar.subheader("Tampilan")
top_n = st.sidebar.slider("Jumlah item Top-N", 5, 30, 15)
ma_window = st.sidebar.slider("Window moving average (hari)", 2, 14, 7)

filters: dict = {
    "negara": negara_sel,
    "job_type": type_sel,
    "job_level": level_sel,
    "keyword": keyword.strip(),
}
if isinstance(rentang, (tuple, list)) and len(rentang) == 2:
    filters["tanggal"] = (rentang[0], rentang[1])

# ---------------------------------------------------------------------------
# Header + KPI
# ---------------------------------------------------------------------------
st.title("📊 Dashboard Analitik Pasar Kerja Global")
st.caption("Tim Powerpuff · 1,3 juta lowongan LinkedIn (Januari 2024) · DuckDB + Polars + Streamlit")

ringkasan = get_ringkasan(filters)
total = int(ringkasan["total_lowongan"][0])

if total == 0:
    st.warning("Tidak ada lowongan yang cocok dengan kombinasi filter ini. Longgarkan filter di sidebar.")
    st.stop()

job_type_df = get_job_type(filters)
remote_hybrid = job_type_df.filter(pl.col("job_type").is_in(["Remote", "Hybrid"]))["persentase"].sum()

skill_top1 = get_skills(1, filters)
top_skill = skill_top1["skill"][0] if skill_top1.height else "-"

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Lowongan Terfilter", f"{total:,}")
k2.metric("Perusahaan Unik", f"{int(ringkasan['total_perusahaan'][0]):,}")
k3.metric(
    "Remote + Hybrid",
    f"{remote_hybrid:.1f}%",
    help="Dihitung dari lowongan yang job_type-nya diketahui",
)
k4.metric("Skill Paling Dicari", top_skill)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📈 Tren Temporal", "🧠 Skill & Jabatan", "🌍 Wilayah & Perusahaan", "📋 Tabel Data", "🤖 Analitik & Model"]
)

# --- Tab 1: tren harian + moving average + anomali ---
with tab1:
    st.subheader("Tren Lowongan Harian")
    tren = get_tren(filters)

    if tren.height == 0:
        st.warning("Tidak ada data tren untuk filter ini.")
    elif tren.height < 2:
        st.info("Filter ini hanya mencakup 1 hari, jadi tren tidak bisa digambarkan. Perluas rentang tanggal.")
    else:
        # window disesuaikan kalau data hanya mencakup sedikit hari
        window = min(ma_window, tren.height)
        if window < ma_window:
            st.caption(f"Data hanya mencakup {tren.height} hari, jadi window moving average disesuaikan menjadi {window}.")
        t = queries.hitung_moving_average_polars(tren, "total_lowongan", window)
        t = queries.deteksi_anomali_iqr_polars(t, "total_lowongan")
        pdf = t.to_pandas()

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=pdf["periode"], y=pdf["total_lowongan"], mode="lines",
            name="Harian", line=dict(color="#93c5fd", width=1),
        ))
        fig.add_trace(go.Scatter(
            x=pdf["periode"], y=pdf[f"ma_{window}"], mode="lines",
            name=f"MA-{window}", line=dict(color="#1d4ed8", width=2.5),
        ))
        out = pdf[pdf["is_outlier"]]
        fig.add_trace(go.Scatter(
            x=out["periode"], y=out["total_lowongan"], mode="markers",
            name="Anomali (IQR)", marker=dict(color="red", size=10),
        ))
        fig.update_layout(
            template="plotly_white",
            hovermode="x unified",
            xaxis=dict(title="Tanggal", rangeslider=dict(visible=True)),
            yaxis_title="Jumlah lowongan",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(f"{int(t['is_outlier'].sum())} hari terdeteksi sebagai pencilan (metode IQR).")

        puncak = pdf.loc[pdf["total_lowongan"].idxmax()]
        st.markdown("#### 💡 Insight")
        st.markdown(
            f"- **Tren:** puncak lowongan terjadi pada {puncak['periode']:%d %b %Y} "
            f"({int(puncak['total_lowongan']):,} lowongan), dengan rata-rata harian "
            f"{pdf['total_lowongan'].mean():,.0f} lowongan."
        )
        n_anomali = int(t["is_outlier"].sum())
        if n_anomali:
            st.markdown(
                f"- **Anomali:** {n_anomali} dari {t.height} hari berada di luar rentang normal "
                "(metode IQR), menandakan lonjakan atau penurunan tidak biasa."
            )
        else:
            st.markdown(f"- **Anomali:** tidak ada dari {t.height} hari yang menyimpang dari pola normal (metode IQR).")

# --- Tab 2: skill, job_type, job_level ---
with tab2:
    c1, c2 = st.columns([3, 2])

    with c1:
        sk = get_skills(top_n, filters)
        if sk.height:
            st.plotly_chart(
                px.bar(
                    sk.sort("total_lowongan").to_pandas(),
                    x="total_lowongan", y="skill", orientation="h",
                    title=f"Top {top_n} Skill Paling Dibutuhkan",
                    template="plotly_white",
                ),
                width="stretch",
            )
        else:
            st.warning("Tidak ada data skill untuk filter ini.")

    with c2:
        if job_type_df.height:
            st.plotly_chart(
                px.pie(
                    job_type_df.to_pandas(), names="job_type", values="total_lowongan",
                    hole=0.45, title="Distribusi Tipe Kerja", template="plotly_white",
                ),
                width="stretch",
            )

    lvl = get_job_level(filters)
    if lvl.height:
        st.plotly_chart(
            px.bar(
                lvl.to_pandas(), x="job_level", y="total_lowongan",
                text="persentase", title="Distribusi Level Jabatan",
                template="plotly_white",
            ).update_traces(texttemplate="%{text}%"),
            width="stretch",
        )

    st.markdown("#### 💡 Insight")
    if sk.height:
        daftar = ", ".join(
            f"**{r['skill']}** ({r['total_lowongan'] / total:.1%})"
            for r in sk.head(3).iter_rows(named=True)
        )
        st.markdown(f"- **Skill:** tiga skill paling dibutuhkan adalah {daftar} dari lowongan terfilter.")
    if job_type_df.height:
        jt = job_type_df.row(0, named=True)
        st.markdown(
            f"- **Tipe kerja:** {jt['job_type']} paling dominan ({jt['persentase']:.1f}%), "
            f"sedangkan Remote + Hybrid mencapai {remote_hybrid:.1f}%."
        )
    if lvl.height:
        lv = lvl.row(0, named=True)
        st.markdown(f"- **Level jabatan:** {lv['job_level']} paling banyak dicari ({lv['persentase']:.1f}%).")

# --- Tab 3: negara, kota, perusahaan ---
with tab3:
    neg = get_negara(top_n, filters)
    c1, c2 = st.columns(2)

    with c1:
        if neg.height:
            st.plotly_chart(
                px.choropleth(
                    neg.to_pandas(), locations="negara", locationmode="country names",
                    color="total_lowongan", title=f"Top {top_n} Negara",
                    color_continuous_scale="Blues",
                ),
                width="stretch",
            )
        else:
            st.warning("Tidak ada data negara.")

    with c2:
        per = get_perusahaan(top_n, filters)
        if per.height:
            st.plotly_chart(
                px.bar(
                    per.sort("total_lowongan").to_pandas(),
                    x="total_lowongan", y="company", orientation="h",
                    title=f"Top {top_n} Perusahaan Perekrut", template="plotly_white",
                ),
                width="stretch",
            )

    kota = get_kota(top_n, filters)
    if kota.height:
        kota_pdf = kota.sort("total_lowongan").to_pandas()
        kota_pdf["label"] = kota_pdf["kota"] + ", " + kota_pdf["negara"]
        st.plotly_chart(
            px.bar(
                kota_pdf, x="total_lowongan", y="label", orientation="h",
                title=f"Top {top_n} Kota", template="plotly_white",
            ),
            width="stretch",
        )

    st.markdown("#### 💡 Insight")
    if neg.height:
        n1 = neg.row(0, named=True)
        st.markdown(
            f"- **Negara:** {n1['negara']} memimpin dengan {n1['total_lowongan']:,} lowongan "
            f"({n1['persentase']:.1f}%); tiga negara teratas menyumbang {neg.head(3)['persentase'].sum():.1f}%."
        )
    if per.height:
        p1 = per.sort("total_lowongan", descending=True).row(0, named=True)
        st.markdown(
            f"- **Perusahaan:** {p1['company']} paling banyak membuka lowongan "
            f"({p1['total_lowongan']:,} lowongan, {p1['total_lowongan'] / total:.1%} dari terfilter)."
        )
    if kota.height:
        k1 = kota.row(0, named=True)
        st.markdown(f"- **Kota:** {k1['kota']}, {k1['negara']} adalah kota dengan lowongan terbanyak ({k1['total_lowongan']:,}).")

# --- Tab 4: tabel detail + download ---
with tab4:
    st.subheader("Cuplikan Lowongan Terfilter")
    batas = st.select_slider("Jumlah baris ditampilkan", [100, 500, 1000, 5000], value=1000)
    detail = get_detail(batas, filters)
    st.caption(f"Menampilkan {detail.height:,} dari {total:,} lowongan terfilter (diurutkan dari terbaru).")
    st.dataframe(detail.to_pandas(), width="stretch")
    st.download_button(
        "⬇️ Unduh CSV (hasil filter)",
        detail.write_csv(),
        file_name=f"lowongan_terfilter_{dt.date.today():%Y%m%d}.csv",
        mime="text/csv",
    )

# --- Tab 5: analitik lanjutan & evaluasi model ---
with tab5:
    st.subheader("Analitik Lanjutan: Klasifikasi Level Jabatan")
    try:
        hasil = get_hasil_model()
    except (duckdb.Error, FileNotFoundError, OSError):
        hasil = None

    if hasil is None:
        st.info(
            "Hasil model belum tersedia. Jalankan `python scripts/train_model.py`, lalu unggah "
            "`model_*.parquet` ke dataset HuggingFace (atau biarkan di `data/processed/` untuk lokal)."
        )
    else:
        ring, per, cm, fit = hasil["ringkasan"], hasil["per_kelas"], hasil["confusion"], hasil["fitur"]
        acc, base = _angka(ring, "accuracy"), _angka(ring, "baseline_accuracy")
        f1m = _angka(ring, "f1_macro")
        # F1 macro baseline "selalu tebak kelas terbanyak": F1 kelas mayoritas = 2p/(1+p), kelas lain 0
        base_f1 = (2 * base / (1 + base)) / max(per.height, 1)

        st.caption(
            f"Model: {_teks(ring, 'model')} · Target: `{_teks(ring, 'target')}` · Fitur: {_teks(ring, 'fitur')} · "
            f"Data: {int(_angka(ring, 'n_train')):,} latih / {int(_angka(ring, 'n_test')):,} uji (sampel acak). "
            "Model dilatih offline, jadi filter di sidebar tidak memengaruhi tab ini."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Accuracy", f"{acc:.1%}", delta=f"{(acc - base) * 100:+.1f} poin vs baseline", delta_color="off",
            help=f"Baseline = selalu menebak kelas terbanyak ({base:.1%}). Pada data tidak seimbang, "
                 "accuracy bisa di bawah baseline walaupun model mengenali kelas minoritas dengan lebih baik.",
        )
        m2.metric(
            "F1 (macro)", f"{f1m:.3f}", delta=f"{f1m - base_f1:+.3f} vs baseline",
            help="Rata-rata F1 antar kelas, adil untuk kelas yang tidak seimbang. "
                 f"Baseline (selalu menebak kelas terbanyak) = {base_f1:.3f}.",
        )
        m3.metric("Precision (macro)", f"{_angka(ring, 'precision_macro'):.3f}")
        m4.metric("Recall (macro)", f"{_angka(ring, 'recall_macro'):.3f}")

        # ---- confusion matrix ----
        kelas = sorted(set(cm["aktual"].to_list()) | set(cm["prediksi"].to_list()))
        hitung = {(r["aktual"], r["prediksi"]): r["jumlah"] for r in cm.iter_rows(named=True)}
        z = [[hitung.get((a, p), 0) for p in kelas] for a in kelas]

        c1, c2 = st.columns(2)
        with c1:
            mode = st.radio("Tampilan confusion matrix", ["Jumlah", "Persen per kelas aktual"], horizontal=True)
            if mode.startswith("Persen"):
                z_plot = [[v / max(sum(baris), 1) * 100 for v in baris] for baris in z]
                fmt = ".1f"
            else:
                z_plot, fmt = z, True
            fig_cm = px.imshow(
                z_plot, x=kelas, y=kelas, text_auto=fmt, aspect="auto",
                color_continuous_scale="Blues", labels=dict(x="Prediksi", y="Aktual", color="Nilai"),
                title="Confusion Matrix (data uji)",
            )
            st.plotly_chart(fig_cm, width="stretch")

        with c2:
            st.markdown("&nbsp;", unsafe_allow_html=True)
            per_long = per.to_pandas().melt(
                id_vars="kelas", value_vars=["precision", "recall", "f1"], var_name="metrik", value_name="nilai"
            )
            fig_per = px.bar(
                per_long, x="kelas", y="nilai", color="metrik", barmode="group",
                title="Precision, Recall, dan F1 per Kelas", template="plotly_white",
            )
            fig_per.update_yaxes(range=[0, 1])
            st.plotly_chart(fig_per, width="stretch")

        # ---- feature importance ----
        kelas_pilih = st.selectbox("Lihat fitur paling berpengaruh untuk kelas", kelas, key="kelas_fitur")
        top = fit.filter(pl.col("kelas") == kelas_pilih).sort("bobot", descending=True).head(15)
        st.plotly_chart(
            px.bar(
                top.sort("bobot").to_pandas(), x="bobot", y="fitur", orientation="h", color="jenis",
                title=f"Fitur Paling Berpengaruh untuk Kelas '{kelas_pilih}' (bobot koefisien)",
                template="plotly_white",
            ),
            width="stretch",
        )

        # ---- narasi insight model ----
        st.markdown("#### 💡 Insight Model")
        selisih = (acc - base) * 100
        seimbang = "balanced" in _teks(ring, "model")
        if acc >= base:
            st.markdown(
                f"- **Accuracy:** {acc:.1%} ({selisih:+.1f} poin dari baseline {base:.1%}, "
                "yaitu selalu menebak kelas terbanyak)."
            )
        else:
            alasan = (
                " Model memakai class_weight=balanced agar kelas minoritas lebih terdeteksi, "
                "yang wajar menurunkan accuracy."
                if seimbang else ""
            )
            st.markdown(
                f"- **Accuracy:** {acc:.1%}, {abs(selisih):.1f} poin di bawah baseline {base:.1%} "
                f"(selalu menebak kelas terbanyak). Pada data yang tidak seimbang, accuracy kurang adil "
                f"sebagai ukuran.{alasan}"
            )
        gap = f1m - base_f1
        if gap >= 0.05:
            makna_f1 = "model benar-benar belajar membedakan kelas, bukan sekadar menebak kelas terbanyak"
        else:
            makna_f1 = "hampir tidak lebih baik dari menebak kelas terbanyak, jadi fitur yang dipakai belum banyak membantu"
        st.markdown(
            f"- **F1 macro:** {f1m:.3f} dibanding {base_f1:.3f} untuk baseline ({gap:+.3f}); {makna_f1}."
        )
        if per.height:
            terbaik = per.sort("f1", descending=True).row(0, named=True)
            terlemah = per.sort("f1").row(0, named=True)
            st.markdown(
                f"- **Per kelas:** kelas **{terbaik['kelas']}** paling mudah dikenali (F1 {terbaik['f1']:.3f}), "
                f"sedangkan **{terlemah['kelas']}** paling sulit (F1 {terlemah['f1']:.3f}, "
                f"{int(terlemah['support']):,} data uji)."
            )
        salah = [
            (a, p, hitung.get((a, p), 0)) for a in kelas for p in kelas if a != p and hitung.get((a, p), 0) > 0
        ]
        if salah:
            a, p, n = max(salah, key=lambda x: x[2])
            total_a = max(sum(hitung.get((a, q), 0) for q in kelas), 1)
            st.markdown(
                f"- **Kesalahan terbanyak:** lowongan level **{a}** diprediksi sebagai **{p}** "
                f"sebanyak {n:,} kali ({n / total_a:.1%} dari kelas {a})."
            )
        if top.height:
            tiga = ", ".join(f"`{f}`" for f in top.head(3)["fitur"].to_list())
            st.markdown(f"- **Faktor pembeda:** untuk kelas **{kelas_pilih}**, tiga fitur paling berpengaruh adalah {tiga}.")
        st.markdown(
            "- **Catatan:** hasil diukur pada data uji terpisah dan menunjukkan asosiasi antara kata, skill, "
            "dan level jabatan, bukan hubungan sebab-akibat."
        )