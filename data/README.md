# Panduan Dataset — Tugas 2 (Data Product)

Folder ini digunakan untuk menyimpan dataset yang dipakai dalam dashboard analitik.

> **PENTING:** Jangan pernah melakukan `git commit` atau `git push` file dataset berukuran besar (lebih dari 100 MB) langsung ke repository GitHub. File dataset berukuran besar harus diabaikan melalui `.gitignore`.

---

> **Data teks:** diperbolehkan jika setiap baris memiliki kolom waktu dan kategori/wilayah. Hasil NLP disimpan sebagai kolom baru dalam format Parquet (lihat README utama, bagian Jenis Data).

## Informasi Dataset Kelompok

- **Nama Dataset:** 1.3M LinkedIn Jobs & Skills (2024)
- **Sumber Data:** https://www.kaggle.com/datasets/asaniczka/1-3m-linkedin-jobs-and-skills-2024
- **Ukuran File Mentah:** Sekitar 1 GB
- **Jumlah Baris Data Lowongan:** 1.348.454 baris
- **Format File Mentah:** CSV
- **Format File Hasil Preprocessing:** Parquet
- **Dataset Hugging Face:** https://huggingface.co/datasets/pwrpff/linkedin-jobs-skills-2024

---

## Instruksi Pengunduhan & Penyiapan Data

Dataset dapat diunduh secara otomatis menggunakan Kaggle CLI (pastikan library `kaggle` sudah terpasang dan file kredensial `~/.kaggle/kaggle.json` tersedia):

```bash
pip install kaggle
kaggle datasets download -d asaniczka/1-3m-linkedin-jobs-and-skills-2024 -p data/ --unzip
```

Atau, unduh secara manual melalui halaman resmi Kaggle:

https://www.kaggle.com/datasets/asaniczka/1-3m-linkedin-jobs-and-skills-2024

Ekstrak file hasil unduhan ke folder `data/`. File utama yang digunakan adalah:

- `data/raw/linkedin_job_postings.csv`
- `data/raw/job_skills.csv`

---

## Struktur Folder Dataset

Dataset disimpan dengan struktur berikut:

```text
data/
├── raw/
│   ├── linkedin_job_postings.csv
│   └── job_skills.csv
│
└── processed/
    ├── linkedin_job_postings.parquet
    └── job_skills.parquet
```

Keterangan:

- `raw/` berisi dataset mentah hasil unduhan dari Kaggle.
- `processed/` berisi dataset yang telah dikonversi ke format Parquet.
- File dataset berukuran besar tidak dimasukkan ke repository GitHub.

## Skema Struktur Kolom Data

| Nama Kolom            | Tipe Data | Deskripsi Makna Bisnis                                      |
| --------------------- | :-------: | ----------------------------------------------------------- |
| `job_link`            |   Utf8    | URL unik lowongan sebagai kunci relasi antar tabel          |
| `job_title`           |   Utf8    | Judul posisi pekerjaan yang dibuka                          |
| `company`             |   Utf8    | Nama perusahaan yang membuka lowongan                       |
| `job_location`        |   Utf8    | Lokasi detail pekerjaan (kota/negara bagian)                |
| `search_country`      |   Utf8    | Negara lokasi pencarian lowongan                            |
| `search_city`         |   Utf8    | Kota lokasi pencarian lowongan                              |
| `first_seen`          |   Date    | Tanggal lowongan pertama kali terdeteksi                    |
| `last_processed_time` | Datetime  | Waktu terakhir data lowongan diproses                       |
| `job_level`           |   Utf8    | Tingkat senioritas jabatan (misalnya Associate, Mid senior) |
| `job_type`            |   Utf8    | Sistem kerja (Onsite, Remote, Hybrid)                       |
| `job_skills`          |   Utf8    | Daftar keterampilan yang diminta pada lowongan              |

---

## Akses Dataset melalui Hugging Face

Dataset hasil preprocessing telah dipublikasikan pada Hugging Face Datasets milik kelompok Powerpuff:

https://huggingface.co/datasets/pwrpff/linkedin-jobs-skills-2024

Dataset menyediakan dua file Parquet:

| Nama File                       | Keterangan                  |
| ------------------------------- | --------------------------- |
| `linkedin_job_postings.parquet` | Data lowongan pekerjaan     |
| `job_skills.parquet`            | Data keterampilan pekerjaan |

### Mekanisme Pembacaan Dataset

Aplikasi menggunakan DuckDB melalui `src/queries.py` dengan dua pilihan sumber data:

1. **Parquet lokal:** digunakan apabila kedua file tersedia di folder `data/processed/`.
2. **Hugging Face:** digunakan secara otomatis apabila file Parquet lokal tidak tersedia.

Pembacaan dataset dari Hugging Face menggunakan alamat `hf://` dan extension `httpfs` pada DuckDB.
