<div align="center">

# ☀️ Inspektur Panel Surya dengan Deep Learning

### 🧠 DECODING DEEP LEARNING: *From Neurons to Predictions*

**Workshop ASLABKOM 2026 · Aslabkom ITPLN**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/USERNAME/NAMA-REPO/blob/main/Praktek_peserta.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-ELPV-2ea44f)
![Task](https://img.shields.io/badge/Task-Klasifikasi%20Biner-blueviolet)
![Level](https://img.shields.io/badge/Level-Pemula-brightgreen)
![License](https://img.shields.io/badge/Data-CC%20BY--NC--SA%204.0-lightgrey)

*Membangun "inspektur" AI yang membedakan sel surya **Sehat** dan **Cacat** dari citra Electroluminescence (EL), lalu membedah kesalahannya.*

[🚀 Mulai Cepat](#-mulai-cepat) •
[🗺️ Alur Praktikum](#️-alur-praktikum) •
[🏗️ Arsitektur](#️-arsitektur-model) •
[🧪 Eksperimen](#-kartu-eksperimen) •
[📝 Hasil Saya](#-hasil-saya) •
[⚠️ Batasan](#️-batasan-penting)

</div>

---

## 🎯 Tentang Proyek

Repositori ini berisi notebook praktikum yang saya kerjakan pada **Workshop ASLABKOM 2026** bertema **"Decoding Deep Learning: From Neurons to Predictions"** (sesi teori + praktik, 29 November 2026), dengan pemateri **Ir. Pristian Dwi Putra, ST., MT.**

**Misi:** membangun model *neural network* (CNN) yang mengelompokkan **citra EL satu sel surya** menjadi **Sehat** atau **Cacat**, kemudian menjelaskan **di mana model salah** (cacat yang lolos vs. alarm palsu), bukan hanya melihat angka akurasi.

> 💡 **Pesan utama praktikum:** akurasi tinggi belum tentu berarti model bagus. Model "malas" yang selalu menjawab *Sehat* pun bisa terlihat akurat bila datanya timpang.

### ✨ Yang dipelajari

| 🧩 Konsep | 📖 Isi singkat |
|---|---|
| **Neuron & layer** | Dense, ReLU, softmax, dan asal angka *weight + bias* |
| **CNN** | Conv2D + MaxPooling sebagai "kaca pembesar" pencari pola |
| **Training** | Loss, Adam, epoch, batch size, membaca kurva belajar |
| **Evaluasi** | Akurasi vs. model malas, confusion matrix, recall, alarm palsu |
| **Ambang keputusan** | Skor model yang sama → keputusan berbeda (0,3 / 0,5 / 0,7) |
| **Eksperimen terkontrol** | Mengubah satu konfigurasi, membandingkan dengan hipotesis |
| **Kejujuran ilmiah** | Validasi vs. test, keterbatasan, dan batas klaim model |

---

## 🚀 Mulai Cepat

### Opsi 1 · Google Colab (disarankan, tanpa instalasi) ☁️

1. Klik badge **Open In Colab** di atas.
2. Pilih runtime **CPU** (GPU tidak wajib).
3. Jalankan sel **berurutan** dengan `Shift + Enter`.
4. Ganti setiap `ISI_DI_SINI` dengan jawabanmu.

### Opsi 2 · Jalankan lokal 💻

```bash
# 1. Clone repositori
git clone https://github.com/USERNAME/NAMA-REPO.git
cd NAMA-REPO

# 2. (Opsional) buat virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Pasang dependensi
pip install tensorflow numpy matplotlib pillow scikit-learn jupyter
pip install elpv-dataset==1.0.0.post1

# 4. Buka notebook
jupyter notebook Praktek_peserta.ipynb
```

> 📌 Notebook ini dibagikan **tanpa output lama**, jadi semua angka yang muncul adalah hasil eksekusimu sendiri.

---

## 🗺️ Alur Praktikum

```mermaid
flowchart LR
    A["⚙️ 0. SETUP<br/>Peralatan & data"] --> B["🧱 1. BUILD<br/>Data + model"]
    B --> C["🏋️ 2. TRAIN<br/>Loss & akurasi"]
    C --> D["🔍 3. PREDICT<br/>Lolos vs alarm palsu"]
    D --> E["🧪 4. EKSPERIMEN<br/>Kartu 0–9"]
    E --> F["🪞 5. REFLEKSI<br/>Kesimpulan + batasan"]
    F --> G["💾 6. SIMPAN<br/>.keras + .json"]
    G --> H["💬 7. DISKUSI"]
```

| Tahap | Waktu (WIB) | Hasil yang harus terlihat | Checkpoint |
|:--|:-:|---|:-:|
| **0. SETUP** | 10.31 – 10.41 | Versi TensorFlow tercetak, peralatan siap | `C0 OK` |
| **1. BUILD** | 10.41 – 11.08 | Data siap, model tersusun, `model.summary()` muncul | `C1 OK` |
| **2. TRAIN** | 11.08 – 11.30 | Riwayat loss & akurasi tersedia | `C2 OK` |
| **3. PREDICT** | 11.30 – 12.03 | Dapat membedakan cacat lolos & alarm palsu | `C3 OK` |
| **4. EKSPERIMEN** | 12.03 – 12.28 | Hipotesis dibandingkan dengan hasil | — |
| **5. REFLEKSI** | 12.28 – 12.36 | Satu kesimpulan + satu keterbatasan | — |
| **6. SIMPAN** | 12.36 – 12.46 | Model dan notebook diunduh | — |
| **7. DISKUSI** | 12.46 – 13.01 | Bandingkan tebakan A–F dengan model | — |

<details>
<summary><b>🔎 Klik untuk melihat isi tiap tahap</b></summary>

<br/>

**0 · SETUP** — Instal `elpv-dataset`, impor pustaka, definisikan fungsi bantu (`tampilkan`, `cek_isian`, `evaluasi_skor`, dst.).

**1 · BUILD**
- Memuat **2.624 citra** EL (300 × 300 px, grayscale).
- Membuat label biner: anotasi ≥ 0,5 → **Cacat**, selain itu → **Sehat**.
- Resize ke **64 × 64**, normalisasi `/255`, split **80 / 20** (stratified, `random_state=42`) → **2.099 latih / 525 evaluasi**.
- Kuis *"Tebak dulu"* untuk enam gambar (A–F).
- Menyusun CNN dan mengisi `JUMLAH_NEURON`, `FUNGSI_AKTIVASI`, `JUMLAH_KELAS`.

**2 · TRAIN** — `compile` (Adam + sparse categorical crossentropy), `fit` dengan `EPOCH`, batch size 32, lalu plot kurva loss & akurasi.

**3 · PREDICT**
- Akurasi model vs. **model malas** (selalu menjawab *Sehat*).
- Menentukan `AMBANG` keputusan, menghitung recall, cacat lolos, dan alarm palsu.
- Confusion matrix, galeri cacat yang lolos, perbandingan gambar asli vs. 64 × 64.
- Perbandingan ambang **0,3 / 0,5 / 0,7** tanpa training ulang.

**4 · EKSPERIMEN** — Pilih kartu 0–9 sesuai digit terakhir NIM, tulis hipotesis, jalankan, bandingkan.

**5 · REFLEKSI** — Empat pertanyaan reflektif + demo overfitting opsional.

**6 · SIMPAN** — Ekspor `model_panel_surya.keras` dan `konfigurasi_panel_surya.json`.

</details>

---

## 🏗️ Arsitektur Model

```text
Citra 64×64×1
   │
   ├─ Conv2D(16, 3×3, ReLU) → MaxPooling2D
   ├─ Conv2D(32, 3×3, ReLU) → MaxPooling2D      ← "kaca pembesar" pencari pola
   ├─ Conv2D(64, 3×3, ReLU) → MaxPooling2D
   │
   ├─ Flatten                                    → 2.304 fitur
   ├─ Dense(64, ReLU)                            ← penggabung pola
   └─ Dense(2, Softmax)                          → skor [Sehat, Cacat]
```

| Layer | Output | Parameter |
|---|:-:|--:|
| Conv2D(16) | 62 × 62 × 16 | 160 |
| MaxPooling2D | 31 × 31 × 16 | 0 |
| Conv2D(32) | 29 × 29 × 32 | 4.640 |
| MaxPooling2D | 14 × 14 × 32 | 0 |
| Conv2D(64) | 12 × 12 × 64 | 18.496 |
| MaxPooling2D | 6 × 6 × 64 | 0 |
| Flatten | 2.304 | 0 |
| Dense(64) | 64 | **147.520** |
| Dense(2) | 2 | 130 |
| **Total** | | **170.946** |

> 🧮 **Dari mana 147.520?** `2.304 input × 64 neuron` (weight) `+ 64` (bias) `= 147.520` angka yang **dipelajari sendiri** oleh model.

> 🧠 Seluruh rangkaian di atas adalah **satu neural network**. CNN bukan komponen terpisah; Conv mencari representasi pola, Dense menggabungkannya untuk klasifikasi.

---

## 🧪 Kartu Eksperimen

Setiap peserta mengambil kartu sesuai **digit terakhir NIM** (peserta lain bebas memilih 0–9).

| Kartu | Ukuran | Epoch | Data latih | Ambang | Yang diuji |
|:-:|:-:|:-:|:-:|:-:|---|
| **0** | 64 | 10 | 100% | 0,5 | Pembanding |
| **1** | 32 | 10 | 100% | 0,5 | Gambar lebih buram |
| **2** | 96 | 10 | 100% | 0,5 | Gambar lebih tajam |
| **3** | 64 | 3 | 100% | 0,5 | Belajar lebih singkat |
| **4** | 64 | 20 | 100% | 0,5 | Belajar lebih lama |
| **5** | 64 | 10 | 25% | 0,5 | Data jauh lebih sedikit |
| **6** | 64 | 10 | 50% | 0,5 | Data separuh |
| **7** | 64 | 10 | 100% | 0,3 | AI lebih curiga |
| **8** | 64 | 10 | 100% | 0,7 | AI lebih santai |
| **9** | 64 | 25 | 25% | 0,5 | Data sedikit, belajar lama |

<details>
<summary><b>⚠️ Catatan protokol eksperimen</b></summary>

<br/>

- Kartu **0, 7, 8** memakai **model utama dan skor yang sama**, tanpa training ulang. Hanya ambang yang berbeda.
- Kartu lain dilatih dari awal dengan **seed 42**; subset kecil dipilih secara *stratified*.
- Kartu **1 dan 2** juga mengubah jumlah parameter Dense (karena `Flatten`), jadi efeknya bukan murni "ketajaman" gambar.
- Kartu **9** mengubah dua hal sekaligus, sehingga tidak mengisolasi satu penyebab.
- Satu hasil **belum membuktikan** suatu konfigurasi selalu lebih baik.

</details>

---

## 🔬 Konsep Kunci

<details>
<summary><b>🎚️ Ambang keputusan: skor yang sama, keputusan berbeda</b></summary>

<br/>

Prediksi menjadi **Cacat** bila `skor_cacat >= ambang`.

| Ambang | Perilaku AI | Konsekuensi umum |
|:-:|---|---|
| **0,3** | Lebih curiga | Cacat lolos cenderung ↓, alarm palsu cenderung ↑ |
| **0,5** | Seimbang (default) | Titik acuan |
| **0,7** | Lebih santai | Alarm palsu cenderung ↓, cacat lolos cenderung ↑ |

Arah perubahan di atas adalah kecenderungan umum. Angka pastinya bergantung pada hasil runtime masing-masing.

</details>

<details>
<summary><b>📊 Cara membaca confusion matrix</b></summary>

<br/>

|  | Tebakan: Sehat | Tebakan: Cacat |
|---|:-:|:-:|
| **Acuan: Sehat** | ✅ Benar | 🚨 Alarm palsu |
| **Acuan: Cacat** | ⚠️ **Lolos** | ✅ Tertangkap |

- **Recall** = cacat tertangkap ÷ seluruh cacat
- **Alarm rate** = sel sehat yang dicurigai ÷ seluruh sel sehat
- **Akurasi** = seluruh tebakan benar ÷ seluruh data

</details>

<details>
<summary><b>😴 Mengapa akurasi saja tidak cukup?</b></summary>

<br/>

Notebook membandingkan model dengan **"model malas"** yang selalu menjawab *Sehat*. Bila kelas Sehat dominan, model malas pun tampak akurat padahal tidak menemukan satu pun sel cacat. Karena itu, akurasi harus dibaca bersama **recall** dan **jumlah cacat yang lolos**.

</details>

<details>
<summary><b>🏷️ Label bukan persentase kerusakan</b></summary>

<br/>

Anotasi dataset memiliki empat tingkat: **0, 1/3, 2/3, 1**. Nilai 33% **bukan** luas kerusakan dan **bukan** klaim kehilangan daya 33%. Ambang pembentukan label (0,5) juga berbeda fungsi dari ambang keputusan pada skor model.

</details>

---

## 📝 Hasil Saya

> ✏️ *Bagian ini diisi setelah menjalankan notebook. Angka berbeda antar peserta, dan itu wajar.*

**Kartu eksperimen saya:** `...`

| Metrik | Nilai |
|---|:-:|
| Akurasi model (ambang 0,5) | `...` |
| Akurasi model malas | `...` |
| Cacat tertangkap (recall) | `... / ...` |
| Cacat lolos | `...` |
| Alarm palsu | `... / ...` |

**Hipotesis awal:** *"Pada kartu saya, saya memperkirakan … karena …"*

**Hasil aktual:** `...`

**Satu kesimpulan:** `...`

**Satu keterbatasan:** `...`

**Kalimat penutup:** *"Akurasi model saya …, tetapi … sel cacat masih lolos. Saya memilih ambang … untuk demonstrasi karena …, dengan konsekuensi …"*

---

## 📁 Struktur Repositori

```text
.
├── Praktek_peserta.ipynb          # Notebook praktikum utama
├── model_panel_surya.keras        # (dihasilkan Sel 6.1) model utama
├── konfigurasi_panel_surya.json   # (dihasilkan Sel 6.1) konfigurasi inferensi
└── README.md
```

> 💾 `model_panel_surya.keras` dan `konfigurasi_panel_surya.json` muncul setelah kamu menjalankan **Sel 6.1**. Tambahkan ke repositori bila ingin dibagikan.

---

## ✅ Checklist Praktikum

- [ ] **0.** Setup selesai, `CHECKPOINT 0: siap` muncul
- [ ] **1.** Model tersusun, mengerti asal `147.520` parameter
- [ ] **2.** Training selesai, kurva loss & akurasi terbaca
- [ ] **3.** Tabel evaluasi dan contoh cacat lolos muncul
- [ ] **4.** Kartu eksperimen dijalankan, hipotesis dicatat
- [ ] **5.** Empat pertanyaan refleksi dijawab
- [ ] **6.** `.keras`, `.json`, dan `.ipynb` tersimpan
- [ ] **7.** Hasil dibandingkan di sesi diskusi

---

## ⚠️ Batasan Penting

- 🏭 **Cirata** hanyalah konteks cerita dan foto lapangan dari pemateri. Data latih berasal dari **ELPV**, **bukan** data Cirata.
- 🔬 Citra **EL** bukan foto ponsel dan bukan citra termal drone. Satu citra = **satu sel**, bukan satu modul atau satu pembangkit.
- 🧪 Data 20% (525 citra) adalah **data evaluasi/validasi workshop**. Karena hasilnya dipantau berulang kali, ini **bukan test set akhir yang independen**.
- 📉 Model ini **prototipe edukasi**, **bukan alat inspeksi operasional**.
- 🌍 Untuk dipakai di lokasi lain dibutuhkan bukti tambahan: data lokasi baru, test set independen, dan analisis kesalahan.

---

## 📚 Sumber Data & Lisensi

Dataset **ELPV** (Electroluminescence PhotoVoltaic):

- Buerhop-Lutz, C. dkk. (2018). *A Benchmark for Visual Identification of Defective Solar Cells in Electroluminescence Imagery.* EU PVSEC.
- Deitsch, S. dkk. (2019). *Automatic classification of defective photovoltaic module cells in electroluminescence images.* Solar Energy, 185.

Citra dataset berlisensi **CC BY-NC-SA 4.0** dan digunakan untuk keperluan **edukasi non-komersial**. Materi dan kerangka praktikum berasal dari **Workshop ASLABKOM 2026**; isian dan catatan hasil pada repositori ini adalah pekerjaan pribadi peserta.

---

## 🙌 Kredit

| Peran | Nama |
|---|---|
| 🎤 Pemateri | Ir. Pristian Dwi Putra, ST., MT. |
| 🏫 Penyelenggara | Aslabkom ITPLN |
| 👤 Peserta | **NAMA KAMU** · [@USERNAME](https://github.com/USERNAME) |

<div align="center">

<br/>

**⭐ Jika repositori ini bermanfaat, beri bintang ya! ⭐**

*Dari neuron, menuju prediksi, lalu menuju pertanyaan yang lebih baik.* ☀️

</div>
