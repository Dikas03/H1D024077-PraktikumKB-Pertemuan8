# Praktikum Kecerdasan Buatan - Pertemuan 8
## Jaringan Syaraf Tiruan 3 (Convolutional Neural Network)

Repositori ini memuat implementasi *source code* untuk tugas **Praktikum Kecerdasan Buatan (KB) Pertemuan 8**. Topik utama pada praktikum ini adalah klasifikasi citra (*Image Classification*) menggunakan arsitektur **Convolutional Neural Network (CNN)**.

---

### 📌 Tujuan Praktikum
1. Memahami konsep dasar dan cara kerja dari *Convolutional Neural Network* (CNN).
2. Membangun, melatih, dan mengevaluasi model CNN dari awal (*from scratch*) untuk mengklasifikasikan data gambar.

---

### 📊 Dataset
Dataset yang digunakan adalah **Rock Paper Scissors** (Batu Kertas Gunting). Dataset ini berisi ribuan gambar tangan yang merepresentasikan tiga kategori:
- `rock` (Batu)
- `paper` (Kertas)
- `scissors` (Gunting)

*Data preprocessing* telah diaplikasikan dengan membagi proporsi dataset:
- **80%** untuk *Training Data* (melatih model).
- **20%** untuk *Validation Data* (mengevaluasi performa model).

---

### 🧠 Arsitektur Model CNN
Model ini dirancang khusus menggunakan pustaka **TensorFlow Keras** dengan arsitektur tipe *Sequential*. Berikut adalah rincian *layer* (lapisan) yang digunakan:

| Layer Type | Parameters | Fungsi / Penjelasan |
| :--- | :--- | :--- |
| **Conv2D** | 32 filters, 3x3 kernel, ReLU | Mengekstraksi fitur awal dari citra (tepi, garis, dll). |
| **MaxPooling2D** | 2x2 pool size | Mereduksi dimensi spasial untuk efisiensi komputasi. |
| **Conv2D** | 64 filters, 3x3 kernel, ReLU | Ekstraksi fitur menengah yang lebih kompleks. |
| **MaxPooling2D** | 2x2 pool size | Reduksi dimensi spasial lebih lanjut. |
| **Conv2D** | 128 filters, 3x3 kernel, ReLU | Ekstraksi fitur tingkat tinggi (pola keseluruhan). |
| **MaxPooling2D** | 2x2 pool size | Mereduksi gambar secara signifikan menjaga fitur penting. |
| **Flatten** | - | Mengubah matriks 2D menjadi vektor 1D untuk masuk ke Fully Connected Layer. |
| **Dense** | 512 units, ReLU | Lapisan *Hidden Network* (Fully Connected). |
| **Dense** | 3 units, Softmax | *Output Layer*: Menghasilkan probabilitas tiap kelas gambar (Batu, Kertas, Gunting). |

---

### ⚙️ Konfigurasi Training
- **Loss Function:** `categorical_crossentropy` (Digunakan karena klasifikasi *multi-class*, >2 kategori).
- **Optimizer:** `adam` (Adaptive Moment Estimation).
- **Metrics Evaluasi:** `accuracy`
- **Epochs:** 10 Iterasi

---

### 🚀 Cara Penggunaan & Eksekusi Program

**1. Persiapan Lingkungan (Environment Setup)**
Pastikan *Library* dasar telah terpasang:
```bash
pip install tensorflow numpy pandas
```

**2. Persiapan Folder Dataset**
Dataset diekstrak tepat dalam direktori folder yang sama dengan skrip Python ini, dengan struktur berikut:
```text
📦 NIM-PraktikumKB-Pertemuan8/
├── 📄 pertemuan8.py
├── 📄 README.md
└── 📂 rockpaperscissors/
    ├── 📂 rock/
    ├── 📂 paper/
    └── 📂 scissors/
```

**3. Eksekusi Program Utama**
Jalankan file python melalui terminal atau IDE Anda:
```bash
python pertemuan8.py
```

Saat program dijalankan, secara otomatis sistem akan memuat gambar, membuat model CNN, menampilkannya (summary), melatih model, hingga mengevaluasi *loss* & *accuracy* akhir berdasarkan data validasi.

---

### 📈 Hasil Eksekusi (Output Terminal)

Berikut adalah output lengkap dari eksekusi program `pertemuan8.py`:

**Data Loading:**
```
Found 1751 images belonging to 3 classes.
Found 437 images belonging to 3 classes.
```

**Model Summary:**
```
Model: "sequential"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Layer (type)                         ┃ Output Shape                ┃         Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ conv2d (Conv2D)                      │ (None, 148, 148, 32)        │             896 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ max_pooling2d (MaxPooling2D)         │ (None, 74, 74, 32)          │               0 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ conv2d_1 (Conv2D)                    │ (None, 72, 72, 64)          │          18,496 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ max_pooling2d_1 (MaxPooling2D)       │ (None, 36, 36, 64)          │               0 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ conv2d_2 (Conv2D)                    │ (None, 34, 34, 128)         │          73,856 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ max_pooling2d_2 (MaxPooling2D)       │ (None, 17, 17, 128)         │               0 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ flatten (Flatten)                    │ (None, 36992)               │               0 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense (Dense)                        │ (None, 512)                 │      18,940,416 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense_1 (Dense)                      │ (None, 3)                   │           1,539 │
└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘
 Total params: 19,035,203 (72.61 MB)
 Trainable params: 19,035,203 (72.61 MB)
 Non-trainable params: 0 (0.00 B)
```

**Training Log (10 Epochs):**
```
Epoch 1/10
55/55 ━━━━━━━━━━━━━━━━━━━━ 36s 601ms/step - accuracy: 0.6733 - loss: 0.7882 - val_accuracy: 0.8696 - val_loss: 0.3950
Epoch 2/10
55/55 ━━━━━━━━━━━━━━━━━━━━ 29s 523ms/step - accuracy: 0.9086 - loss: 0.2661 - val_accuracy: 0.9542 - val_loss: 0.1477
Epoch 3/10
55/55 ━━━━━━━━━━━━━━━━━━━━ 20s 364ms/step - accuracy: 0.9577 - loss: 0.1178 - val_accuracy: 0.9680 - val_loss: 0.1201
Epoch 4/10
55/55 ━━━━━━━━━━━━━━━━━━━━ 20s 363ms/step - accuracy: 0.9834 - loss: 0.0524 - val_accuracy: 0.9611 - val_loss: 0.0949
Epoch 5/10
55/55 ━━━━━━━━━━━━━━━━━━━━ 29s 537ms/step - accuracy: 0.9726 - loss: 0.0799 - val_accuracy: 0.9748 - val_loss: 0.0892
Epoch 6/10
55/55 ━━━━━━━━━━━━━━━━━━━━ 33s 592ms/step - accuracy: 0.9914 - loss: 0.0291 - val_accuracy: 0.9771 - val_loss: 0.0746
Epoch 7/10
55/55 ━━━━━━━━━━━━━━━━━━━━ 31s 570ms/step - accuracy: 0.9960 - loss: 0.0125 - val_accuracy: 0.9565 - val_loss: 0.1357
Epoch 8/10
55/55 ━━━━━━━━━━━━━━━━━━━━ 27s 482ms/step - accuracy: 0.9989 - loss: 0.0047 - val_accuracy: 0.9703 - val_loss: 0.1114
Epoch 9/10
55/55 ━━━━━━━━━━━━━━━━━━━━ 26s 463ms/step - accuracy: 1.0000 - loss: 0.0013 - val_accuracy: 0.9771 - val_loss: 0.0893
Epoch 10/10
55/55 ━━━━━━━━━━━━━━━━━━━━ 20s 362ms/step - accuracy: 1.0000 - loss: 3.6206e-04 - val_accuracy: 0.9817 - val_loss: 0.0796
```

**Evaluasi Model:**
```
14/14 ━━━━━━━━━━━━━━━━━━━━ 2s 126ms/step - accuracy: 0.9817 - loss: 0.0796
Validation loss: 0.07956023514270782
Validation accuracy: 0.9816933870315552
```

**Prediksi (Probabilitas tiap kelas):**
```
[[9.9995792e-01 4.2054071e-05 1.3126100e-09]
 [8.2341245e-09 1.0000000e+00 1.6521172e-12]
 [2.8210437e-10 2.0317757e-05 9.9997973e-01]
 ...
 [6.1427605e-13 1.5615679e-07 9.9999988e-01]
 [9.9999964e-01 3.0772364e-07 1.9066644e-14]
 [1.0673101e-19 4.6972273e-11 1.0000000e+00]]
```

---

### ✅ Kesimpulan
Model CNN berhasil dilatih dan mencapai performa yang sangat baik:
- **Training Accuracy:** 100%
- **Validation Accuracy:** 98.17%
- **Validation Loss:** 0.0796

Hasil ini menunjukkan bahwa arsitektur CNN dengan 3 lapisan konvolusi mampu mengklasifikasikan gambar Batu, Kertas, dan Gunting dengan tingkat akurasi yang sangat tinggi.

---
*Dikerjakan untuk memenuhi Modul Acara Praktikum 8 JST 3.*
