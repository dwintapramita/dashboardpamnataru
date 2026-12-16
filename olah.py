"""Data, prediksi model, dan perhitungan untuk Dashboard PAM.

Tidak ada pelatihan di sini. Model joblib dimuat, lalu dipakai untuk memprediksi.
"""
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from scipy.optimize import nnls

DASAR = Path(__file__).parent
TARGET = ["Laka", "Kunjungan", "Klaim"]
LABEL = {"Laka": "Kejadian laka", "Kunjungan": "Kunjungan RS", "Klaim": "Pengajuan klaim"}
SATUAN = {"Laka": "kejadian laka", "Kunjungan": "kunjungan RS", "Klaim": "pengajuan klaim"}
PAM_LALU = {"Nataru 2026": "Nataru 2025", "Lebaran 2027": "Lebaran 2026"}
NAMA_PAM = {"Nataru 2026": "Nataru 2026/2027", "Lebaran 2027": "Lebaran 2027",
            "Nataru 2025": "Nataru 2025/2026", "Lebaran 2026": "Lebaran 2026",
            "Nataru 2024": "Nataru 2024/2025", "Lebaran 2025": "Lebaran 2025"}
BULAN = "Jan Feb Mar Apr Mei Jun Jul Agu Sep Okt Nov Des".split()


# ---------- Format angka Indonesia ----------
def bulat(x):
    return int(np.floor(x + 0.5))


def angka(x, n=0):
    if x is None or pd.isna(x):
        return "—"
    x = bulat(x) if n == 0 else x
    return f"{x:,.{n}f}".replace(",", "_").replace(".", ",").replace("_", ".").replace("-", "−")


def rupiah(x):
    return "Rp" + angka(x)


def tumbuh(baru, lama):
    """Perubahan dalam persen. None jika tidak ada pembanding."""
    return 100 * (baru / lama - 1) if lama else None


def persen(x):
    if x is None or pd.isna(x):
        return "Tanpa basis"
    return ("↑ " if x > 0 else "↓ " if x < 0 else "") + angka(abs(x), 2) + "%"


def tgl(t):
    return f"{t.day} {BULAN[t.month - 1]} {t.year}"


def hari(h):
    return "H" if h == 0 else f"H{int(h):+d}".replace("-", "−")


def nama_fitur(x, target="Laka"):
    x = x.replace("_", " ").replace(" flag", "").replace("rerata hist", "rerata historis")
    x = re.sub(r"(\d+)h$", r"\1 hari", x)
    x = x[0].upper() + x[1:]
    return x.replace("Hari pam", "Hari PAM").replace("Target ", f"Riwayat {LABEL[target].lower()} ").replace("rs ", "RS ")


# ---------- Pemuatan ----------
@st.cache_data(show_spinner=False)
def baca(nama):
    return pd.read_parquet(DASAR / "data" / f"{nama}.parquet")


class Model:
    """Imputasi median, lalu XGBoost. Booster disimpan sebagai JSON agar bisa dibuka di semua sistem."""

    def __init__(self, isi):
        self.median = np.asarray(isi["median"], float)
        self.booster = xgb.Booster()
        self.booster.load_model(bytearray(isi["booster_json"]))

    def matriks(self, x):
        x = np.asarray(x, float)
        return xgb.DMatrix(np.where(np.isnan(x), self.median, x).astype("float32"))

    def prediksi(self, x):
        return self.booster.predict(self.matriks(x)).astype(float)

    def shap(self, x):
        return self.booster.predict(self.matriks(x), pred_contribs=True)[:, :-1]


@st.cache_resource(show_spinner="Memuat model")
def muat_model(target):
    isi = joblib.load(DASAR / "models" / f"{target}.joblib")
    return isi, Model(isi)


@st.cache_data(show_spinner=False)
def garis_pantai():
    """Poligon GSHHG di sekitar Indonesia pada proyeksi peta (20 satuan per derajat)."""
    x, y = [], []
    for bagian in re.split("[Mm]", (DASAR / "data/pantai_svg.txt").read_text()):
        xy = np.array(re.findall(r"(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)", bagian), float) / 10
        if len(xy) < 3 or xy[:, 0].max() < -400 or xy[:, 0].min() > 1400 or xy[:, 1].max() < -300 or xy[:, 1].min() > 800:
            continue
        x += [*xy[:, 0], xy[0, 0], None]
        y += [*xy[:, 1], xy[0, 1], None]
    return np.array(x, float), np.array(y, float)


@st.cache_data(show_spinner=False)
def tata_titik(lat, lon, laka):
    """Letakkan titik kecamatan pada bidang 1000 x 440. Titik yang bertumpuk digeser melingkar."""
    xx, yy = (np.array(lon) - 93) * 20, (9 - np.array(lat)) * 20
    lebar = max(0.8, (xx.max() - xx.min()) * 1.3, (yy.max() - yy.min()) * 3.1)
    kiri, atas = (xx.max() + xx.min() - lebar) / 2, (yy.max() + yy.min() - lebar * 0.44) / 2
    asal = np.column_stack([(xx - kiri), (yy - atas)]) * 1000 / lebar
    akar = np.sqrt(laka)
    jari = 3 + np.minimum(3, akar * 0.6) if len(xx) > 80 else 9 + np.minimum(8, akar)
    sudut = np.arange(501)
    spiral = 3.5 * np.sqrt(sudut)[:, None] * np.column_stack([np.cos(sudut * 2.4), np.sin(sudut * 2.4)])
    letak = np.empty_like(asal)
    for i, titik in enumerate(asal):
        calon = titik + spiral
        if i:
            jarak = np.hypot(*(calon[:, None] - letak[None, :i]).transpose(2, 0, 1))
            bebas = (jarak >= jari[:i] + jari[i] + 2).all(1)
            calon = calon[bebas.argmax() if bebas.any() else -1]
        else:
            calon = calon[0]
        letak[i] = calon
    return asal, letak, jari, (kiri, atas, lebar)


# ---------- Prediksi ----------
def rekonsiliasi(kantor, atas, S, metode):
    """Samakan jumlah kantor, wilayah, dan nasional memakai metode hasil validasi."""
    if metode.startswith("Bottom-up"):
        return kantor
    tingkat = [np.maximum(0, Model(a).prediksi(a["x"]).reshape(len(kantor), -1) * a["skala"]) for a in atas]
    semua = np.column_stack([*tingkat, kantor])
    bobot = 1 / np.sqrt(S.sum(1))
    wls = np.array([nnls(S * bobot[:, None], baris * bobot)[0] for baris in semua])
    return 0.5 * (kantor + wls) if metode == "Campuran" else wls


@st.cache_data(show_spinner="Model sedang menghitung prediksi")
def prediksi():
    """Jalankan ketiga model XGBoost untuk semua kantor dan hari PAM."""
    df = baca("jadwal").copy()
    for t in TARGET:
        isi, model = muat_model(t)
        kantor = np.maximum(0, model.prediksi(baca(f"fitur_{t}")[isi["fitur"]]))
        df[t] = rekonsiliasi(kantor.reshape(-1, len(baca("kantor"))), isi["atas"], isi["S"], isi["metode"]).ravel()
    df["MD"], df["LL"] = df.Laka * df.rasio_md, df.Laka * df.rasio_ll
    return df


@st.cache_data(show_spinner=False)
def shap(target):
    """TreeSHAP per kantor dan hari, dihitung langsung dari model yang dimuat."""
    isi, model = muat_model(target)
    nilai = model.shap(baca(f"fitur_{target}")[isi["fitur"]])
    jadwal = baca("jadwal")[["periode_pam", "tanggal", "kode_kantor"]]
    return pd.concat([jadwal, pd.DataFrame(nilai, columns=isi["fitur"])], axis=1)


def faktor(target, pam, kode):
    """Kontribusi bertanda per hari dan porsi absolut tiap fitur pada cakupan."""
    s = shap(target)
    s = s[(s.periode_pam == pam) & s.kode_kantor.isin(kode)]
    nilai = s.drop(columns=["periode_pam", "tanggal", "kode_kantor"])
    mutlak = nilai.abs().sum()
    df = pd.DataFrame({"SHAP per hari": nilai.sum() / s.tanggal.nunique(), "Porsi": 100 * mutlak / mutlak.sum()})
    return df.reindex(df["SHAP per hari"].abs().sort_values(ascending=False).index)


# ---------- Ringkasan per cakupan ----------
@st.cache_data(show_spinner=False)
def gabungan(pam):
    """Prediksi dan PAM lalu per kantor per hari, disejajarkan menurut hari relatif."""
    lama = baca("riwayat")
    lama = lama[lama.periode_pam == PAM_LALU[pam]].drop(columns="periode_pam")
    baru = prediksi()
    df = baru[baru.periode_pam == pam].merge(
        lama, on=["kode_kantor", "hari_relatif_pam"], suffixes=("", "_lalu"), validate="1:1")
    df = df.merge(baca("kantor")[["kode_kantor", "nama_kantor", "jenis_kantor", "kode_kanwil", "nama_kanwil"]], on="kode_kantor")
    total = df.groupby("kode_kantor")[["Pengajuan", "Klaim_lalu"]].transform("sum")
    rata = df.Pengajuan.sum() / df.Klaim_lalu.sum()
    tarif = (total.Pengajuan / total.Klaim_lalu.where(total.Klaim_lalu > 0)).fillna(rata)
    df["Nominal_prediksi"] = np.floor(df.Klaim.round(9) * tarif + 0.5)
    return df


def harian(df):
    kolom = [*TARGET, "MD", "LL", *[t + "_lalu" for t in TARGET], "MD_lalu", "LL_lalu", "Nominal_prediksi", "Pengajuan"]
    return df.groupby(["hari_relatif_pam", "tanggal", "tanggal_lalu"])[kolom].sum().reset_index()


def skor_risiko(h):
    """40% volume, 30% pertumbuhan, 20% MD, 10% LL. Bobot usulan, belum divalidasi."""
    def peringkat(nilai, acuan):
        return np.array([100 * ((v > acuan).mean() + 0.5 * (v == acuan).mean()) for v in nilai])
    basis = h.Laka_lalu.to_numpy(float)
    naik = np.where(basis > 0, np.clip(50 + 100 * (h.Laka / np.where(basis > 0, basis, 1) - 1), 0, 100), 50)
    skor = (0.4 * peringkat(h.Laka, basis) + 0.3 * naik + 0.2 * peringkat(h.MD, h.MD_lalu.to_numpy())
            + 0.1 * peringkat(h.LL, h.LL_lalu.to_numpy()))
    return np.floor(skor + 0.5).astype(int)


def kelas_risiko(n):
    return "Rendah" if n < 40 else "Sedang" if n < 70 else "Tinggi"


def bagi_bulat(nilai, total):
    """Pembulatan sisa terbesar agar jumlah rincian sama dengan totalnya."""
    nilai = np.asarray(nilai, float)
    dasar = np.floor(nilai).astype(int)
    for i in np.argsort(-(nilai - dasar), kind="stable")[:max(0, total - dasar.sum())]:
        dasar[i] += 1
    return dasar


@st.cache_data(show_spinner=False)
def skor_rinci(pam):
    """Skor risiko harian tiap Kanwil dan tiap unit. Dihitung ulang, tidak dijumlahkan."""
    df = gabungan(pam)
    skor = {("kanwil", k): skor_risiko(harian(g)) for k, g in df.groupby("kode_kanwil")}
    skor.update({("unit", k): skor_risiko(harian(g)) for k, g in df.groupby("kode_kantor")})
    return skor


@st.cache_data(show_spinner=False)
def rincian(pam, target, i, kanwil=None):
    """Rincian satu hari per Kanwil, atau per unit di bawah satu Kanwil.

    Pembulatan memakai sisa terbesar supaya setiap tingkat berjumlah sama.
    """
    df = gabungan(pam)
    h = harian(df).iloc[i]
    d = df[df.hari_relatif_pam == h.hari_relatif_pam]
    kolom = [target, "MD", "LL"]
    semua = kolom + [target + "_lalu", "Nominal_prediksi", "Pengajuan"]
    g = d.groupby("kode_kanwil", sort=False)[semua].sum()
    bulat_ = pd.DataFrame({k: bagi_bulat(g[k], bulat(h[k])) for k in kolom}, index=g.index)
    skor = skor_rinci(pam)
    if kanwil is None:
        r = g.assign(**{k + "_bulat": bulat_[k] for k in kolom}, skor=[skor["kanwil", k][i] for k in g.index])
        r = r.sort_values("Nominal_prediksi" if target == "Klaim" else [target + "_bulat", target], ascending=False)
        total = h[semua].to_dict() | {k + "_bulat": bulat(h[k]) for k in kolom} | {"skor": skor_risiko(harian(df))[i]}
    else:
        u = d[d.kode_kanwil == kanwil].set_index("kode_kantor")
        r = u[semua].assign(**{k + "_bulat": bagi_bulat(u[k], bulat_.loc[kanwil, k]) for k in kolom},
                            skor=[skor["unit", k][i] for k in u.index])
        total = g.loc[kanwil].to_dict() | {k + "_bulat": bulat_.loc[kanwil, k] for k in kolom} | {"skor": skor["kanwil", kanwil][i]}
    return r, total


# ---------- Evaluasi ----------
def metrik(prediksi_, aktual):
    p, a = np.asarray(prediksi_, float), np.asarray(aktual, float)
    e = np.abs(p - a)
    return {"MAE": e.mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "sMAPE (%)": (200 * e / np.maximum(p + a, 1e-9)).mean(),
            "WAPE (%)": 100 * e.sum() / a.sum() if a.sum() else np.nan}
