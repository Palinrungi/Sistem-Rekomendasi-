# Sistem-Rekomendasi-

## Project Overview

Industri pariwisata merupakan salah satu sektor penting yang mendorong pertumbuhan ekonomi di Indonesia. Banyaknya pilihan destinasi wisata di berbagai kota besar seperti Jakarta, Yogyakarta, Bandung, Semarang, dan Surabaya sering kali menimbulkan fenomena *information overload*, yaitu kondisi ketika wisatawan kesulitan menemukan destinasi yang paling sesuai dengan preferensi, minat, maupun anggaran mereka. Tanpa bantuan sistem yang tepat, wisatawan biasanya hanya mengandalkan ulasan umum atau destinasi yang populer secara luas sehingga pengalaman perjalanan menjadi kurang optimal.

Untuk menyelesaikan permasalahan tersebut, dibutuhkan sebuah **sistem rekomendasi destinasi wisata** yang mampu menyaring dan menyajikan pilihan tempat wisata secara relevan dan personal. Pendekatan *machine learning* dalam sistem rekomendasi telah terbukti efektif dalam berbagai studi, terutama melalui kombinasi atau perbandingan dua pendekatan utama, yaitu *Content-Based Filtering* (berbasis kemiripan atribut destinasi) dan *Collaborative Filtering* (berbasis pola interaksi atau rating pengguna) [1], [2]. Dengan menerapkan kedua pendekatan ini, sistem tidak hanya mampu memberikan rekomendasi berdasarkan karakteristik tempat wisata yang dipilih, tetapi juga mempelajari preferensi tersembunyi dari riwayat rating pengguna lain.

**Referensi:**
1. F. Ricci, L. Rokach, and B. Shapira, "Introduction to Recommender Systems Handbook," in *Recommender Systems Handbook*, Boston, MA: Springer US, 2011, pp. 1–35.
2. V. Thannimalai and L. Zhang, "A content based and collaborative filtering recommender system," in *2021 International Conference on Machine Learning and Cybernetics (ICMLC)*, 2021, pp. 1–6, doi: 10.1109/ICMLC54886.2021.9737238.

---

## Business Understanding

Dalam membangun sistem rekomendasi destinasi wisata Indonesia, proses klarifikasi masalah diperlukan agar solusi yang dikembangkan benar-benar menjawab kebutuhan pengguna dan dapat diukur keberhasilannya.

### Problem Statements

- Berdasarkan informasi fitur destinasi wisata (seperti kategori, kota, dan deskripsi), bagaimana cara membangun sistem yang dapat merekomendasikan destinasi wisata lain yang memiliki karakteristik serupa?
- Berdasarkan riwayat rating yang telah diberikan oleh pengguna, bagaimana cara membangun sistem rekomendasi yang mampu memberikan saran destinasi wisata secara personal untuk pengguna tertentu (termasuk destinasi yang belum pernah dikunjungi)?
- Bagaimana cara mengukur kinerja dan membandingkan kualitas rekomendasi dari kedua pendekatan yang dibangun?

### Goals

- Membangun sistem rekomendasi destinasi wisata berbasis kemiripan konten (*Content-Based Filtering*) yang menghasilkan daftar *Top-N* destinasi wisata serupa berdasarkan kategori, kota, dan deskripsi.
- Membangun sistem rekomendasi yang dipersonalisasi (*Collaborative Filtering*) menggunakan riwayat rating pengguna untuk memprediksi preferensi dan menyajikan *Top-N* destinasi wisata yang belum pernah dikunjungi.
- Mengevaluasi performa kedua pendekatan menggunakan metrik evaluasi yang sesuai (*Precision@K* untuk *Content-Based Filtering* dan *Root Mean Squared Error* / RMSE untuk *Collaborative Filtering*).

### Solution statements

Untuk mencapai tujuan di atas, diajukan dua pendekatan (*solution approach*) dengan algoritma yang berbeda:

1. **Content-Based Filtering (TF-IDF Vectorizer + Cosine Similarity)**  
   Pendekatan ini merekomendasikan destinasi wisata berdasarkan kemiripan fitur deskriptif (`Category`, `City`, dan `Description`). Teks gabungan fitur diekstraksi menjadi representasi numerik menggunakan *TF-IDF Vectorizer* (*unigram* dan *bigram*), kemudian tingkat kemiripan antar destinasi dihitung menggunakan *Cosine Similarity*.
2. **Collaborative Filtering (RecommenderNet - TensorFlow/Keras)**  
   Pendekatan ini memanfaatkan pola interaksi rating antara pengguna (`User_Id`) dan destinasi (`Place_Id`). Model *neural network* **RecommenderNet** menggunakan *Embedding Layer* untuk memetakan pengguna dan destinasi ke vektor laten berdimensi tetap, menghitung *dot product* per pasangan pengguna dan destinasi (`tf.reduce_sum(user_vector * place_vector, axis=1, keepdims=True)`) yang ditambah bias, lalu mengaplikasikan fungsi aktivasi *sigmoid* untuk memprediksi skor rating dalam rentang `[0, 1]`.

---

## Data Understanding

Dataset yang digunakan pada proyek ini adalah **Indonesia Tourism Destination** yang dapat diunduh melalui tautan Kaggle berikut: [Indonesia Tourism Destination - Kaggle](https://www.kaggle.com/datasets/aprabowo/indonesia-tourism-destination). Dataset ini mencakup informasi destinasi wisata di 5 kota besar di Indonesia (Jakarta, Yogyakarta, Bandung, Semarang, dan Surabaya), profil pengguna, serta data rating.

Dataset terdiri dari 4 berkas CSV dengan rincian jumlah dan kondisi data sebagai berikut:

| Nama Berkas | Jumlah Baris | Jumlah Kolom | Kondisi Data |
|---|---:|---:|---|
| `tourism_with_id.csv` | 437 | 13 | Terdapat *missing values* pada `Time_Minutes` (**232** nilai kosong) dan `Unnamed: 11` (**437** nilai kosong / seluruhnya kosong). Kolom `Unnamed: 12` terisi penuh (**437** *non-null*) berisi nomor urut ID yang redundan dengan `Place_Id`. Tidak ada duplikat baris (**0**). |
| `tourism_rating.csv` | 10.000 | 3 | Tidak ada *missing values* (**0**), namun terdapat **79 baris duplikat penuh** dan **403 pasangan duplikat** `(User_Id, Place_Id)`. |
| `user.csv` | 300 | 3 | Bersih, tidak ada *missing values* (**0**) maupun duplikat baris (**0**). |
| `package_tourism.csv` | 100 | 7 | Terdapat *missing values* pada `Place_Tourism4` (**34** nilai kosong) dan `Place_Tourism5` (**61** nilai kosong). Tidak ada duplikat baris (**0**). Digunakan sebagai informasi tambahan, tidak masuk pemodelan utama. |

### Uraian Variabel/Fitur pada Dataset

**1. `tourism_with_id.csv`**
- `Place_Id`: kode unik untuk setiap destinasi wisata (437 destinasi unik).
- `Place_Name`: nama destinasi wisata (437 nama unik).
- `Description`: deskripsi atau penjelasan singkat mengenai destinasi wisata.
- `Category`: kategori wisata, terdiri dari 6 kategori (`Taman Hiburan`, `Budaya`, `Cagar Alam`, `Bahari`, `Tempat Ibadah`, `Pusat Perbelanjaan`).
- `City`: kota lokasi destinasi wisata (`Jakarta`, `Yogyakarta`, `Bandung`, `Semarang`, `Surabaya`).
- `Price`: harga tiket masuk destinasi wisata dalam rupiah (rentang `0` hingga `900.000`).
- `Rating`: rata-rata rating tempat wisata (rentang `3.4` hingga `5.0`).
- `Time_Minutes`: perkiraan durasi kunjungan dalam menit.
- `Coordinate`: koordinat geografis destinasi dalam format JSON/dictionary.
- `Lat`: garis lintang (*latitude*) lokasi destinasi.
- `Long`: garis bujur (*longitude*) lokasi destinasi.
- `Unnamed: 11`: kolom tambahan tanpa nama bawaan berkas CSV mentah yang seluruhnya kosong (**437** *missing values*).
- `Unnamed: 12`: kolom tambahan tanpa nama bawaan berkas CSV mentah yang terisi penuh (**437** *non-null*) berisi indeks/nomor urut `1`–`437` yang redundan dengan `Place_Id`.

**2. `tourism_rating.csv`**
- `User_Id`: kode unik pengguna pemberi rating (300 pengguna unik).
- `Place_Id`: kode unik destinasi wisata yang diberi rating (437 destinasi unik).
- `Place_Ratings`: nilai rating yang diberikan pengguna (bilangan bulat skala `1` sampai `5`).

**3. `user.csv`**
- `User_Id`: kode unik pengguna (300 pengguna).
- `Location`: kota dan provinsi asal pengguna.
- `Age`: usia pengguna (rentang `18` hingga `40` tahun).

**4. `package_tourism.csv`**
- `Package`: kode unik paket wisata.
- `City`: kota lokasi paket wisata.
- `Place_Tourism1` – `Place_Tourism5`: daftar hingga 5 nama destinasi wisata yang tergabung dalam satu paket perjalanan.

### Exploratory Data Analysis (EDA) & Insight

Beberapa temuan utama dari analisis eksplorasi dan visualisasi data pada notebook [sistem_rekomendasi_wisata.ipynb](file:///d:/Project%20Bintang/Project%20Dicoding/ML%20Terapan/submissin%202%20project/sistem_rekomendasi_wisata.ipynb):

- **Distribusi Kategori Wisata**: Tiga kategori terbanyak adalah *Taman Hiburan* (135 destinasi), *Budaya* (117 destinasi), dan *Cagar Alam* (106 destinasi), diikuti *Bahari* (47), *Tempat Ibadah* (17), dan *Pusat Perbelanjaan* (15).
- **Distribusi Kota**: Yogyakarta memiliki jumlah destinasi terbanyak (126), disusul Bandung (124), Jakarta (84), Semarang (57), dan Surabaya (46).
- **Distribusi Rating Pengguna**: Nilai rating dari pengguna pada `tourism_rating.csv` tersebar cukup merata pada skala 1 hingga 5:
  - Rating `1`: 1.706 data
  - Rating `2`: 2.071 data
  - Rating `3`: 2.096 data
  - Rating `4`: 2.106 data
  - Rating `5`: 2.021 data
- **Profil Pengguna**: Usia pengguna berada pada rentang 18–40 tahun. Kota asal terbanyak antara lain Bekasi (39), Semarang (22), Lampung (20), Yogyakarta (20), dan Bogor (17).


---

## Data Preparation

Tahapan *data preparation* dilakukan secara berurutan sesuai dengan alur kode pada notebook [sistem_rekomendasi_wisata.ipynb](file:///d:/Project%20Bintang/Project%20Dicoding/ML%20Terapan/submissin%202%20project/sistem_rekomendasi_wisata.ipynb):

1. **Menghapus Kolom Tidak Relevan dan Membersihkan Nilai Teks (`tourism_with_id.csv`)**  
   - **Proses**: Menghapus kolom `Unnamed: 11`, `Unnamed: 12`, `Time_Minutes`, dan `Coordinate`, lalu memastikan kolom teks (`Place_Name`, `Category`, `City`, `Description`) bebas dari nilai *null* serta spasi berlebih (`strip`).
   - **Alasan**: Kolom `Unnamed: 11` seluruhnya kosong (**437** *missing values*), `Time_Minutes` memiliki **232** *missing values*, `Unnamed: 12` hanya berisi nomor urut redundan terhadap `Place_Id`, sedangkan `Coordinate` bersifat redundan terhadap `Lat` dan `Long`. Pembersihan kolom teks diperlukan agar proses ekstraksi fitur TF-IDF tidak mengalami galat.

2. **Mengatasi Duplikat Baris dan Pasangan `(User_Id, Place_Id)` (`tourism_rating.csv`)**  
   - **Proses**: Melakukan agregasi menggunakan rata-rata (`groupby(['User_Id', 'Place_Id'], as_index=False)['Place_Ratings'].mean()`) sehingga 10.000 baris rating menjadi **9.597** interaksi unik.
   - **Alasan**: Ditemukan **79 baris duplikat penuh** dan total **403 pasangan duplikat** `(User_Id, Place_Id)` yang tercatat lebih dari satu kali. Dalam *Collaborative Filtering*, setiap pengguna seharusnya hanya memiliki satu nilai rating unik per destinasi agar tidak terjadi *data leakage* antara data latih dan validasi maupun bias pada bobot embedding.

3. **Penggabungan Fitur Konten dan Ekstraksi TF-IDF (untuk Content-Based Filtering)**  
   - **Proses**: Menggabungkan `Category` (ditulis dua kali untuk memberi bobot lebih), `City`, dan `Description` ke dalam kolom `combined_features`, kemudian mengubahnya menjadi matriks fitur numerik menggunakan `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))` yang menghasilkan matriks berukuran `(437, 5000)`.
   - **Alasan**: Algoritma *Cosine Similarity* hanya dapat memproses representasi numerik. TF-IDF dipilih karena mampu memberi bobot lebih tinggi pada kata kunci yang spesifik dan membedakan karakteristik tiap destinasi wisata.

4. **Encoding ID Pengguna dan Destinasi (untuk Collaborative Filtering)**  
   - **Proses**: Mengubah `User_Id` dan `Place_Id` menjadi indeks integer berurutan (`0` hingga `num_users - 1` dan `0` hingga `num_places - 1`) menggunakan *dictionary mapping* (`user_to_encoded`, `place_to_encoded`).
   - **Alasan**: *Embedding Layer* pada TensorFlow/Keras memerlukan input berupa indeks integer berurutan mulai dari `0` agar dapat memetakan setiap pengguna dan destinasi ke vektor latennya secara tepat.

5. **Pengacakan Data, Normalisasi Rating, dan Pembagian Data Latih/Validasi**  
   - **Proses**: Mengacak urutan baris (`sample(frac=1, random_state=42)`), melakukan normalisasi *min-max* pada target rating ke rentang `[0, 1]` dengan rumus `(r - min_rating) / (max_rating - min_rating)`, lalu membagi data dengan rasio **80% data latih** (`7.677` sampel) dan **20% data validasi** (`1.920` sampel).
   - **Alasan**: Pengacakan mencegah urutan data tertentu memengaruhi proses pembelajaran model. Normalisasi ke `[0, 1]` disesuaikan dengan fungsi aktivasi `sigmoid` pada lapisan keluaran `RecommenderNet`, dan pemisahan 80:20 memungkinkan evaluasi kemampuan generalisasi model pada data yang belum pernah dilihat.

---

## Modeling and Result

Pada tahap ini dikembangkan dua pendekatan sistem rekomendasi dengan algoritma yang berbeda untuk dibandingkan cara kerja, parameter, hasil *Top-N recommendation*, serta kelebihan dan kekurangannya.

### Solusi 1: Content-Based Filtering (TF-IDF + Cosine Similarity)

**Cara Kerja:**
1. Fitur teks setiap destinasi (`Category`, `City`, dan `Description`) digabungkan ke dalam kolom `combined_features`, dengan `Category` dicantumkan dua kali agar bobot kesesuaian kategori wisata lebih dominan.
2. Setiap dokumen teks destinasi dikonversi menjadi vektor bobot kata/frasa numerik menggunakan **TF-IDF (*Term Frequency–Inverse Document Frequency*)**, sehingga kata atau istilah khas (misalnya *monumen*, *candi*, atau nama kategori/kota) memiliki bobot lebih tinggi dibandingkan kata umum.
3. Kemiripan antar seluruh pasangan destinasi dihitung menggunakan **Cosine Similarity**, yaitu mengukur nilai kosinus sudut antara dua vektor TF-IDF (bernilai `0` hingga `1`).
4. Saat pengguna memilih satu destinasi acuan (`place_name`), fungsi `tourism_recommendations_cbf` **mengeluarkan destinasi acuan itu sendiri** dari kandidat, mengurutkan destinasi tersisa berdasarkan `Similarity_Score` dari tertinggi ke terendah, lalu mengembalikan *Top-N* destinasi teratas beserta detailnya.

**Parameter yang Digunakan:**
- `TfidfVectorizer`: `max_features=5000`, `ngram_range=(1, 2)` (*unigram* dan *bigram*); parameter lainnya mengikuti nilai default bawaan *library* `scikit-learn` (seperti `lowercase=True`, `norm='l2'`, `use_idf=True`, `smooth_idf=True`).
- `cosine_similarity`: menggunakan parameter default bawaan `scikit-learn` (`dense_output=True`).
- `tourism_recommendations_cbf`: jumlah rekomendasi `k=5` pada pengujian (dan diuji juga pada `k=10` saat evaluasi).

**Top-5 Recommendation (Referensi: `Monumen Nasional` — Kategori: `Budaya`, Kota: `Jakarta`, Harga: `20.000`, Rating: `4.6`):**

| Place_Id | Place_Name | Category | City | Price | Rating | Similarity_Score |
|---:|---|---|---|---:|---:|---:|
| 259 | Monumen Perjuangan Rakyat Jawa Barat | Budaya | Bandung | 0 | 4.5 | 0.274101 |
| 44 | Monumen Selamat Datang | Budaya | Jakarta | 0 | 4.7 | 0.265036 |
| 257 | Monumen Bandung Lautan Api | Budaya | Bandung | 0 | 4.3 | 0.200250 |
| 428 | Monumen Bambu Runcing Surabaya | Budaya | Surabaya | 0 | 4.6 | 0.187136 |
| 381 | Tugu Muda Semarang | Budaya | Semarang | 0 | 4.7 | 0.178381 |

Seluruh 5 destinasi rekomendasi memiliki kategori `Budaya` yang sama dengan `Monumen Nasional` serta tema monumen/tugu bersejarah yang relevan.

**Top-5 Recommendation Tambahan (Referensi: `Candi Borobudur` — Kategori: `Budaya`, Kota: `Yogyakarta`, Harga: `50.000`, Rating: `4.7`):**

| Place_Id | Place_Name | Category | City | Price | Rating | Similarity_Score |
|---:|---|---|---|---:|---:|---:|
| 193 | Candi Sewu | Budaya | Yogyakarta | 50.000 | 4.6 | 0.308475 |
| 121 | Candi Prambanan | Budaya | Yogyakarta | 50.000 | 4.7 | 0.252870 |
| 427 | Patung Buddha Empat Rupa | Budaya | Surabaya | 0 | 4.3 | 0.207362 |
| 335 | Candi Gedong Songo | Budaya | Semarang | 10.000 | 4.5 | 0.204590 |
| 171 | Candi Ijo | Budaya | Yogyakarta | 5.000 | 4.6 | 0.174033 |

**Kelebihan dan Kekurangan Content-Based Filtering:**
- **Kelebihan:** Tidak mengalami masalah *item cold-start* (destinasi baru tetap bisa direkomendasikan selama memiliki kategori/deskripsi), tidak membutuhkan data rating pengguna lain, dan hasil rekomendasinya mudah dijelaskan berdasarkan kemiripan konten.
- **Kekurangan:** Rekomendasi cenderung kurang beragam (*overspecialization*) karena terpaku pada kata kunci dan kategori yang mirip dengan destinasi acuan, serta tidak dapat menangkap selera tersembunyi pengguna di luar informasi teks.

---

### Solusi 2: Collaborative Filtering (`RecommenderNet`)

**Cara Kerja:**
1. Setiap `User_Id` (300 pengguna) dan `Place_Id` (437 destinasi) yang telah di-encode menjadi indeks integer dipetakan ke vektor laten berdimensi tetap (`embedding_size=50`) melalui lapisan `Embedding` masing-masing (`user_embedding` dan `place_embedding` berdimensi `(batch_size, 50)`), disertai vektor bias skalar (`user_bias` dan `place_bias` berdimensi `(batch_size, 1)`).
2. Untuk memprediksi ketertarikan pengguna terhadap suatu destinasi secara independen pada setiap sampel di dalam batch, model menghitung **dot product** per pasangan interaksi pada sumbu fitur (`axis=1`) menggunakan `tf.reduce_sum(user_vector * place_vector, axis=1, keepdims=True)` yang menghasilkan tensor berdimensi `(batch_size, 1)`, lalu menjumlahkannya dengan `user_bias` dan `place_bias`.
3. Nilai hasil penjumlahan tersebut dilewatkan ke fungsi aktivasi **sigmoid** (`tf.nn.sigmoid`) sehingga menghasilkan skor prediksi individual berdimensi `(batch_size, 1)` dalam rentang `[0, 1]` sesuai target rating yang telah dinormalisasi.
4. Pada tahap inferensi (`tourism_recommendations_cf`), fungsi **mengeluarkan seluruh destinasi yang sudah pernah diberi rating oleh pengguna**, memprediksi skor pada destinasi yang belum pernah dikunjungi, mengembalikan skor ke skala rating asli (`1.0`–`5.0`), lalu menyajikan *Top-N* destinasi dengan `Predicted_Rating` tertinggi.

**Parameter yang Digunakan:**
- **Arsitektur `RecommenderNet`**: `embedding_size=50`, `embeddings_initializer='he_normal'`, `embeddings_regularizer=keras.regularizers.l2(1e-6)` pada *user* dan *place embedding*; *bias embedding* berdimensi `1` dengan parameter lain mengikuti bawaan *library* TensorFlow/Keras.
- **Kompilasi & Pelatihan**: `loss=BinaryCrossentropy()`, `optimizer=Adam(learning_rate=0.001)`, `metrics=[RootMeanSquaredError()]`, `batch_size=32`, maksimal `epochs=40`, serta *callback* `EarlyStopping(monitor='val_root_mean_squared_error', patience=5, restore_best_weights=True)` (parameter lain mengikuti nilai default bawaan TensorFlow/Keras).
- **Inferensi**: `n=10` (*Top-10* rekomendasi destinasi yang belum pernah dikunjungi pengguna).

**Top-10 Recommendation untuk `User_Id: 43` (`Cirebon, Jawa Barat`, usia `33` tahun):**

Top 5 destinasi dengan rating tertinggi yang pernah diberikan oleh `User_Id: 43`:

| Place_Id | Place_Name | Category | City | Place_Ratings |
|---:|---|---|---|---:|
| 86 | Keraton Yogyakarta | Budaya | Yogyakarta | 5.0 |
| 375 | Kota Lama Semarang | Budaya | Semarang | 5.0 |
| 52 | Kampung Cina | Budaya | Jakarta | 5.0 |
| 53 | Rumah Sipitung | Budaya | Jakarta | 5.0 |
| 58 | Taman Ayodya | Taman Hiburan | Jakarta | 5.0 |

Top 10 rekomendasi destinasi baru yang belum pernah dikunjungi/dirating oleh `User_Id: 43`:

| Place_Id | Place_Name | Category | City | Price | Rating | Predicted_Rating |
|---:|---|---|---|---:|---:|---:|
| 422 | Monumen Jalesveva Jayamahe | Budaya | Surabaya | 0 | 4.6 | 3.38 |
| 117 | The World Landmarks - Merapi Park Yogyakarta | Taman Hiburan | Yogyakarta | 22.000 | 4.2 | 3.28 |
| 97 | Monumen Yogya Kembali | Budaya | Yogyakarta | 15.000 | 4.5 | 3.25 |
| 342 | Taman Kasmaran | Taman Hiburan | Semarang | 3.000 | 4.5 | 3.24 |
| 35 | Grand Indonesia Mall | Pusat Perbelanjaan | Jakarta | 0 | 4.7 | 3.24 |
| 240 | Taman Lalu Lintas Ade Irma Suryani Nasution | Taman Hiburan | Bandung | 7.000 | 4.4 | 3.23 |
| 381 | Tugu Muda Semarang | Budaya | Semarang | 0 | 4.7 | 3.22 |
| 166 | Kebun Teh Nglinggo | Cagar Alam | Yogyakarta | 6.000 | 4.5 | 3.22 |
| 28 | Wisata Agro Edukatif Istana Susu Cibugary | Taman Hiburan | Jakarta | 35.000 | 4.5 | 3.21 |
| 230 | Stone Garden Citatah | Taman Hiburan | Bandung | 30.000 | 4.4 | 3.21 |

Terlihat bahwa rekomendasi dari **RecommenderNet** sangat selaras dengan preferensi historis pengguna (`User_Id: 43` memberi rating `5.0` pada 4 destinasi `Budaya` dan 1 `Taman Hiburan`), di mana **8 dari 10** rekomendasi teratas berasal dari kategori `Budaya` (*Monumen Jalesveva Jayamahe*, *Monumen Yogya Kembali*, *Tugu Muda Semarang*) dan `Taman Hiburan` (*The World Landmarks - Merapi Park Yogyakarta*, *Taman Kasmaran*, *Taman Lalu Lintas Ade Irma Suryani Nasution*, *Wisata Agro Edukatif Istana Susu Cibugary*, *Stone Garden Citatah*), sekaligus tetap memberikan variasi lintas kategori seperti `Pusat Perbelanjaan` (*Grand Indonesia Mall*) dan `Cagar Alam` (*Kebun Teh Nglinggo*).

**Kelebihan dan Kekurangan Collaborative Filtering:**
- **Kelebihan:** Mampu memberikan rekomendasi yang dipersonalisasi dan lebih beragam (lintas kategori) berdasarkan pola selera pengguna lain tanpa bergantung pada kelengkapan teks deskripsi destinasi.
- **Kekurangan:** Mengalami masalah *cold-start* untuk pengguna baru atau destinasi baru yang belum memiliki riwayat rating, serta membutuhkan data interaksi yang memadai agar vektor embedding dapat belajar dengan baik.

---

## Evaluation

Evaluasi dilakukan menggunakan metrik yang sesuai dengan karakteristik masalah dan tujuan masing-masing pendekatan sistem rekomendasi.

### 1. Evaluasi Content-Based Filtering: Precision@K

**Alasan Pemilihan Metrik:**  
Pada *Content-Based Filtering*, keluaran model berupa daftar peringkat kemiripan antar destinasi berdasarkan teks konten (`Category`, `City`, `Description`), bukan prediksi nilai rating numerik. Oleh karena itu, metrik akurasi regresi seperti RMSE tidak sesuai, dan digunakan **Precision@K** untuk mengukur relevansi daftar *Top-K* destinasi yang direkomendasikan terhadap destinasi acuan.

**Formula dan Cara Kerja:**

$$\text{Precision@}K = \frac{\text{Jumlah rekomendasi relevan pada Top-}K}{K}$$

Metrik ini bekerja dengan mengecek $K$ destinasi teratas hasil rekomendasi untuk suatu destinasi acuan: setiap destinasi rekomendasi yang memiliki kategori (`Category`) sama dengan destinasi acuan dihitung sebagai item relevan, lalu jumlahnya dibagi $K$. Agar hasil mewakili performa keseluruhan sistem (bukan hanya satu tempat wisata), perhitungan dilakukan pada **seluruh 437 destinasi wisata** di dataset lalu diambil rata-ratanya.

**Hasil Numerik:**
- **Rata-rata Precision@5** (seluruh 437 destinasi): **`0.8037` (`80,37%`)** — rata-rata sekitar 4 dari 5 rekomendasi teratas memiliki kategori yang sama dengan destinasi referensi.
- **Rata-rata Precision@10** (seluruh 437 destinasi): **`0.7817` (`78,17%`)** — rata-rata sekitar 7–8 dari 10 rekomendasi teratas tetap relevan, dengan penurunan kecil yang wajar saat $K$ diperbesar.

---

### 2. Evaluasi Collaborative Filtering: Root Mean Squared Error (RMSE)

**Alasan Pemilihan Metrik:**  
Model `RecommenderNet` memprediksi skor ketertarikan pengguna terhadap destinasi wisata dalam bentuk nilai kontinu (ternormalisasi pada rentang `[0, 1]`). Oleh karena itu, digunakan **Root Mean Squared Error (RMSE)** untuk mengukur seberapa dekat rating prediksi model dengan rating aktual yang diberikan pengguna.

**Formula dan Cara Kerja:**

$$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

Di mana $y_i$ adalah rating aktual ternormalisasi, $\hat{y}_i$ adalah rating prediksi model, dan $n$ adalah jumlah sampel evaluasi. Metrik ini menghitung selisih antara nilai aktual dan prediksi pada setiap interaksi, mengkuadratkannya (sehingga kesalahan prediksi yang besar mendapat penalti lebih berat), merata-ratakannya, lalu menarik akar kuadrat agar kembali ke skala target `[0, 1]`. Semakin kecil nilai RMSE mendekati `0`, semakin akurat model memprediksi rating pengguna.

**Hasil Numerik:**
Pelatihan model `RecommenderNet` berhenti pada **epoch ke-8** karena aktivasi *callback* `EarlyStopping(monitor='val_root_mean_squared_error', patience=5, restore_best_weights=True)` dengan hasil:
- **Train RMSE terbaik**: **`0.2316`** (dicapai pada epoch ke-8; pada epoch ke-3 saat bobot validasi terbaik dipulihkan, Train RMSE sebesar `0.3249`)
- **Validation RMSE terbaik**: **`0.3434`** (dicapai pada epoch ke-3)

Setelah bug *dot product* diperbaiki menggunakan `tf.reduce_sum(..., axis=1, keepdims=True)`, model mampu mempelajari preferensi individual setiap pasangan pengguna dan destinasi secara nyata, terlihat dari turunnya *Train RMSE* secara konsisten dari `0.3418` (epoch ke-1) menjadi `0.2316` (epoch ke-8). *Validation RMSE* mencapai titik terendah `0.3434` pada epoch ke-3 sebelum mulai naik perlahan (gejala *overfitting* ringan pada dataset interaksi berukuran 9.597 baris yang berhasil ditahan oleh `EarlyStopping(..., restore_best_weights=True)`). Nilai *Validation RMSE* di kisaran `0.34` pada skala `[0, 1]` juga mencerminkan distribusi rating `tourism_rating.csv` yang tersebar hampir seragam di angka 1–5 (`1.706`–`2.106` per skor), sehingga pengembangan selanjutnya dapat ditingkatkan melalui regularisasi lebih kuat, *dropout*, atau penambahan fitur konteks pengguna.

---

### 3. Perbandingan Kualitas Rekomendasi Kedua Pendekatan

| Aspek Perbandingan | Content-Based Filtering (TF-IDF + Cosine Similarity) | Collaborative Filtering (`RecommenderNet`) |
|---|---|---|
| **Metrik & Skor Evaluasi** | **Precision@5 = `80,37%`**, **Precision@10 = `78,17%`** | **Train RMSE = `0.2316`** (`0.3249` pada epoch terbaik), **Validation RMSE = `0.3434`** (berhenti pada epoch ke-8) |
| **Kesesuaian Konten/Tema** | Sangat tinggi; pada pengujian *Monumen Nasional* dan *Candi Borobudur*, **5/5 (`100%`)** rekomendasi berada pada kategori yang sama (`Budaya`). | Baik; untuk `User_Id: 43` yang menyukai `Budaya` & `Taman Hiburan`, **8/10 (`80%`)** rekomendasi selaras dengan kedua kategori tersebut. |
| **Keberagaman (*Diversity*)** | Cenderung rendah karena berfokus pada kemiripan teks dan kategori yang identik. | Lebih tinggi; selain kategori favorit pengguna, model juga merekomendasikan lintas kategori (`Pusat Perbelanjaan` dan `Cagar Alam`). |
| **Ketahanan *Cold-Start*** | Unggul untuk destinasi baru (cukup bermodalkan deskripsi dan kategori). | Rentan *cold-start* bagi pengguna/destinasi baru yang belum memiliki riwayat rating. |

---

### 4. Keterkaitan dengan Business Understanding & Dampak Bisnis

**Pencapaian Problem Statements dan Goals:**
1. **Problem Statement 1 & Goal 1 (*Content-Based Filtering*) — Tercapai:**  
   Dengan mengolah `Category`, `City`, dan `Description` melalui TF-IDF dan *Cosine Similarity*, sistem mampu menghasilkan *Top-N* destinasi wisata yang serupa tanpa memerlukan riwayat rating pengguna, dibuktikan oleh rata-rata **Precision@5 sebesar `80,37%`** dan **Precision@10 sebesar `78,17%`** pada seluruh 437 destinasi.
2. **Problem Statement 2 & Goal 2 (*Collaborative Filtering*) — Tercapai:**  
   Model `RecommenderNet` (dengan *dot product* per pasangan pengguna–destinasi) berhasil mempelajari pola preferensi dari 9.597 interaksi rating unik dan menyajikan *Top-10* destinasi yang belum pernah dikunjungi pengguna (seperti pada `User_Id: 43` dengan rentang `Predicted_Rating` `3.38`–`3.21`), dengan **Validation RMSE terbaik sebesar `0.3434`** pada epoch ke-3.
3. **Problem Statement 3 & Goal 3 (*Evaluasi & Perbandingan*) — Tercapai:**  
   Kedua pendekatan telah dievaluasi menggunakan metrik yang tepat (*Precision@K* untuk CBF dan *RMSE* untuk CF) serta dibandingkan kualitas rekomendasinya: CBF unggul dalam menjaga konsistensi kemiripan tema destinasi (`Precision@5 = 80,37%`), sedangkan CF unggul dalam menghadirkan rekomendasi personal yang menggabungkan preferensi historis pengguna dan keberagaman lintas kategori (`Validation RMSE = 0.3434`).

**Dampak Solusi terhadap Konteks Bisnis:**
- **Bagi Wisatawan:** Membantu mengatasi *information overload* di tengah ratusan pilihan destinasi pada 5 kota besar (Jakarta, Yogyakarta, Bandung, Semarang, Surabaya). Wisatawan dapat langsung menemukan destinasi alternatif yang mirip dengan tempat favoritnya (*Content-Based*) maupun menjelajahi destinasi baru sesuai profil preferensinya (*Collaborative*), sehingga perencanaan perjalanan menjadi lebih cepat dan pengalaman wisata lebih memuaskan.
- **Bagi Pengelola Destinasi dan Platform Wisata:** Mendorong eksposur destinasi wisata yang kurang populer (*long-tail destinations*) agar tidak hanya terpusat pada tempat wisata arus utama. Rekomendasi lintas kota dan lintas kategori (seperti memunculkan *Monumen Jalesveva Jayamahe*, *Taman Kasmaran*, atau *Kebun Teh Nglinggo* untuk pengguna asal Cirebon yang sebelumnya menyukai wisata di Jakarta/Yogyakarta/Semarang) berpotensi meningkatkan pemerataan kunjungan wisatawan dan keterlibatan pengguna (*user engagement*) pada platform pariwisata.

**---Ini adalah bagian akhir laporan---**
