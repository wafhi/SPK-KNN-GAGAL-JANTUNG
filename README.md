
# Klasifikasi Risiko Keselamatan Pasien Gagal Jantung Menggunakan Algoritma K-Nearest Neighbor (KNN)

**Final Project Mata Kuliah Sistem Pendukung Keputusan (SPK) - UAS Praktikum**

## Identitas Pembuat

- **Nama:** Nikmatul Wafhiroh
- **Program Studi:** DIV Teknologi Rekayasa Perangkat Lunak
- **Kelas:** TRPL 3C
- **Institusi:** Politeknik Negeri Banyuwangi

## Deskripsi Proyek

Proyek ini menerapkan algoritma K-Nearest Neighbor (KNN) untuk melakukan klasifikasi risiko keselamatan pasien gagal jantung berdasarkan data klinis pasien. Sistem dikembangkan menggunakan bahasa pemrograman Python dengan proses normalisasi Min-Max, perhitungan jarak Euclidean, dan klasifikasi menggunakan nilai K = 5.

## Link Pendukung Proyek

- **Google Colab (Source Code dan Implementasi KNN):**  
  https://colab.research.google.com/drive/1st_pHdjJyemc_tUm1Dys8t1DbtZjT80A#scrollTo=40250f3f=

- **Google Spreadsheet (Dataset dan Perhitungan Praktikum):**  
  https://docs.google.com/spreadsheets/d/19HRlmhMrLdRZ15MxDwFiLLeqE6DEHXYiI-N3VTGD7_M/edit?hl=id&gid=1102583454#gid=1102583454

## Isi Repository

- `app.py` : source code aplikasi klasifikasi menggunakan Streamlit.
- `model_knn_gagal_jantung.pkl` : model KNN yang telah disimpan untuk digunakan pada aplikasi.
- `requirements.txt` : daftar library Python yang dibutuhkan untuk menjalankan aplikasi.
- `README_DEPLOYMENT.txt` : petunjuk deployment aplikasi.

## Dataset

Dataset yang digunakan merupakan data klinis pasien gagal jantung dengan atribut antara lain:

- `age`
- `anaemia`
- `creatinine_phosphokinase`
- `diabetes`
- `ejection_fraction`
- `high_blood_pressure`
- `platelets`
- `serum_creatinine`
- `serum_sodium`
- `sex`
- `smoking`

Target klasifikasi yang digunakan adalah `DEATH_EVENT`.

## Metode

Algoritma yang digunakan dalam proyek ini adalah K-Nearest Neighbor (KNN), dengan tahapan:

1. Persiapan dataset.
2. Pembagian data training dan testing.
3. Normalisasi menggunakan Min-Max.
4. Perhitungan jarak menggunakan Euclidean Distance.
5. Penentuan hasil klasifikasi berdasarkan K = 5.
6. Evaluasi menggunakan confusion matrix.

## Teknologi

- Python
- Pandas
- NumPy
- Streamlit
- Pickle

## Menjalankan Aplikasi

1. Clone repository:

   ```bash
   git clone https://github.com/wafhi/SPK-KNN-GAGAL-JANTUNG.git
   ```

2. Masuk ke folder proyek:

   ```bash
   cd SPK-KNN-GAGAL-JANTUNG
   ```

3. Install library:

   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan aplikasi:

   ```bash
   streamlit run app.py
   ```

## Catatan

Proyek ini dibuat untuk keperluan pembelajaran dan penerapan algoritma KNN pada mata kuliah Sistem Pendukung Keputusan.
