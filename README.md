# Dashboard PAM

Dashboard prediksi laka, kunjungan RS, dan pengajuan klaim selama Nataru dan Lebaran. **Seluruh data adalah data dummy (sintetis).**

| Berkas | Fungsi |
|---|---|
| `app.py` | Tampilan dengan komponen Streamlit dan grafik Plotly |
| `olah.py` | Memuat model joblib, menghitung prediksi, rekonsiliasi, SHAP, skor risiko, dan metrik |
| `gaya.css` | Warna, jarak, dan bentuk kartu |
| `models/` | Model terlatih dari notebook. Booster XGBoost disimpan sebagai JSON di dalam joblib |
| `data/` | Fitur, riwayat, dan hasil uji dari notebook |
| `static/` | Logo dan `poppins.css` (font Poppins) |

Model dimuat dan prediksi dihitung saat aplikasi dibuka. Tidak ada pelatihan ulang.

## Windows

Perlu Python 3.12 atau 3.13. Buka PowerShell di folder ini:

```
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

Hentikan server dengan Ctrl+C.

## Streamlit Community Cloud

1. Unggah seluruh isi folder ini ke GitHub, termasuk `data`, `models`, `static`, dan `.streamlit`. Jangan unggah `.venv312`.
2. Buat aplikasi dengan main file `app.py` dan pilih Python 3.12 di Advanced settings.

## Memperbarui data dan model

Jalankan `UC10_PAM.ipynb` sampai selesai. Sel terakhir membuat folder `paket_streamlit`. Salin `data` dan `models` dari sana ke folder ini.

Lisensi font ada di `LICENSE-font.txt`, lisensi peta di `LICENSE-map.txt`.
