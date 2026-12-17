"""Dashboard PAM Nataru dan Lebaran. Jalankan dengan: streamlit run app.py

app.py    tampilan: komponen Streamlit dan grafik Plotly
olah.py   memuat model joblib, menghitung prediksi, SHAP, skor, dan metrik
gaya.css  warna, jarak, dan bentuk kartu
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw

import olah as o

LOGO = str(Path(__file__).parent / "static/logo.svg")
st.set_page_config(page_title="PAM | Keselamatan Transportasi", page_icon=LOGO, layout="wide")
st.html(Path(__file__).parent / "static/poppins.css")
st.html(Path(__file__).with_name("gaya.css"))

BIRU, JINGGA, MERAH, ABU = "#0579ae", "#ef9342", "#dc4853", "#a6b5c3"
WARNA = {"Laka": "#056fa7", "Kunjungan": "#00998c", "Klaim": "#395f94"}
HALAMAN = ["Ringkasan", "Profil Historis", "Prediksi Harian & Evaluasi Model", "Rekomendasi"]
LENCANA = {"Tinggi": "red", "Sedang": "orange", "Rendah": "green"}
SEMUA = "Semua"

ss = st.session_state
for kunci_, awal in dict(hal=0, target="Laka", reg="Nasional", kan=SEMUA, cab=SEMUA, versi=0, ek=SEMUA, eu=SEMUA,
                         ev=0, urut="Aktivitas", turun=True, rinci=None).items():
    ss.setdefault(kunci_, awal)


def atur(**nilai):
    """Callback tombol: simpan pilihan ke session_state."""
    for k, v in nilai.items():
        ss[k] = v


# ---------- Alat bantu tampilan ----------
def kunci(teks):
    return re.sub(r"\W+", "_", teks.lower())


def kartu(judul, keterangan=None, wadah=st, tinggi="content"):
    c = wadah.container(key="kartu_" + kunci(judul), height=tinggi)
    c.markdown(f"## {judul}")
    if keterangan:
        c.caption(keterangan)
    return c


def kpi(wadah, n, label, nilai, catatan="", garis=None):
    c = wadah.container(key=f"kpi{n}_{kunci(label)}", height="stretch")
    c.markdown(label)
    kiri, kanan = c.columns([1, 1], vertical_alignment="center") if garis is not None else (c, None)
    kiri.markdown(f"{'####' if len(nilai) > 9 else '###'} {nilai}")
    if catatan:
        (kiri if garis is not None else c).caption(catatan)
    if garis is not None:
        kanan.image(garis_mini(garis, list(WARNA.values())[n - 1]), width="stretch")


def garis_mini(nilai, warna):
    """Garis tren kecil sebagai gambar, supaya ukurannya selalu mengikuti kartu."""
    lebar, tinggi, tepi = 1200, 480, 24
    y = np.array(nilai, float)
    y = tepi + (tinggi - 2 * tepi) * (1 - y / max(y.max(), 1e-9))
    titik = [(float(a), float(b)) for a, b in zip(np.linspace(tepi, lebar - tepi, len(y)), y)]
    gmb = Image.new("RGBA", (lebar, tinggi), warna + "00")
    pena = ImageDraw.Draw(gmb)
    pena.line(titik, fill=warna, width=22, joint="curve")
    return gmb.resize((lebar // 3, tinggi // 3), Image.LANCZOS)


def gambar(wadah, fig, tinggi, kunci_, tepi=6):
    fig.update_layout(height=tinggi, margin=dict(l=tepi, r=tepi, t=tepi, b=tepi), separators=",.", showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", bargap=.2,
                      font=dict(family="Poppins, sans-serif", color="#07354d", size=12),
                      hoverlabel=dict(bgcolor="#082f46", bordercolor="#082f46", font=dict(color="white", family="Poppins, sans-serif", size=12)))
    wadah.plotly_chart(fig, key=kunci_, theme=None, config={"displayModeBar": False})


def ubah(baru, lama):
    x = o.tumbuh(baru, lama)
    if x is None:
        return "Tanpa basis"
    return f":{'green' if x > 0 else 'red' if x < 0 else 'gray'}[{o.persen(x)}]"


def lencana(skor):
    k = o.kelas_risiko(skor)
    return f":{LENCANA[k]}-badge[**{skor} · {k}**]"


def tabel(wadah, df, sorot=None):
    """Tabel baca. Isi berupa teks yang sudah diformat."""
    df = df.reset_index(drop=True)
    if sorot is not None:
        df = df.style.apply(lambda r: ["background-color: #e6f8f3; color: #006b5a; font-weight: 600" if r.name == sorot else ""] * len(r), axis=1)
    wadah.table(df, border="horizontal")


def kisi(wadah, nama, kepala, baris, lebar, klik, total=None, urut=False, gulir=False):
    """Tabel yang barisnya bisa diklik. klik(i) mengembalikan argumen callback baris ke-i."""
    c = wadah.container(key=f"kisi_{nama}")
    t = c.container(key=f"tajuk_{nama}").columns(lebar, vertical_alignment="center")
    for i, (kol, x) in enumerate(zip(t, kepala)):
        if urut and i < 4:
            panah = (" ↓" if ss.turun else " ↑") if ss.urut == x else " ↕"
            kol.button(x + panah, key=f"urut_{nama}_{i}", type="tertiary", on_click=atur,
                       kwargs=dict(urut=x, turun=not ss.turun if ss.urut == x else True))
        else:
            kol.markdown(x)
    isi = c.container(key=f"gulir_{nama}", gap=None) if gulir else c
    for i, r in enumerate(baris):
        kol = isi.columns(lebar, vertical_alignment="center")
        if klik:
            kol[0].button(f"{r[0]}  ›", key=f"baris_{nama}_{i}", type="tertiary", on_click=atur, kwargs=klik(i))
        else:
            kol[0].markdown(r[0])
        for k, x in zip(kol[1:], r[1:]):
            k.markdown(x or " ")
    if total:
        for k, x in zip(c.container(key=f"jumlah_{nama}").columns(lebar, vertical_alignment="center"), total):
            k.markdown(x or " ")


def batang(wadah, nama, porsi, teks, kunci_, letak=(.36, .74), penuh=100):
    """Baris label, batang di atas lintasan abu, dan nilai di kanan. penuh = persen saat batang terisi penuh."""
    y = list(range(len(nama)))
    fig = go.Figure([
        go.Bar(y=y, x=[penuh] * len(y), orientation="h", marker=dict(color="#edf4fa", cornerradius=5), width=.4, hoverinfo="skip"),
        go.Bar(y=y, x=porsi, orientation="h", marker=dict(color="#117fae", cornerradius=5), width=.4, customdata=list(zip(nama, teks)),
               hovertemplate="%{customdata[0]}: %{customdata[1]}<extra></extra>")])
    # Semua label dipasang sekaligus. Memasangnya satu per satu sangat lambat untuk daftar panjang.
    label = lambda x, i, t, sisi: dict(x=x, xref="paper", y=i, text=t, showarrow=False, xanchor=sisi)
    catatan = [label(0, i, a, "left") for i, a in enumerate(nama)] + [label(1, i, f"<b>{b}</b>", "right") for i, b in enumerate(teks)]
    fig.update_layout(barmode="overlay", annotations=catatan)
    fig.update_xaxes(visible=False, range=[0, penuh], domain=list(letak), fixedrange=True)
    fig.update_yaxes(visible=False, range=[len(y) - .5, -.5], fixedrange=True)
    gambar(wadah, fig, 33 * len(y) + 4, kunci_, 2)


def dua_arah(wadah, nama, nilai, teks, warna, kunci_):
    """Baris label, batang ke kiri atau kanan dari garis tengah, dan nilai di kanan."""
    batas = max(abs(v) for v in nilai) or 1
    y = list(range(len(nama)))
    fig = go.Figure(go.Bar(y=y, x=nilai, orientation="h", marker=dict(color=warna, cornerradius=2), width=.42,
                           customdata=list(zip(nama, teks)), hovertemplate="%{customdata[0]}: %{customdata[1]}<extra></extra>"))
    for i, (a, b) in enumerate(zip(nama, teks)):
        fig.add_annotation(x=0, xref="paper", y=i, text=a, showarrow=False, xanchor="left")
        fig.add_annotation(x=1, xref="paper", y=i, text=f"<b>{b}</b>", showarrow=False, xanchor="right")
    fig.add_vline(x=0, line=dict(color="#b7cddd", width=2))
    fig.update_xaxes(visible=False, range=[-batas * 1.02, batas * 1.02], domain=[.36, .84], fixedrange=True)
    fig.update_yaxes(visible=False, range=[len(y) - .5, -.5], fixedrange=True)
    gambar(wadah, fig, 34 * len(y), kunci_, 0)


def legenda(wadah, *isi, kanan=False):
    """Legenda berupa teks berwarna."""
    nama = {BIRU: "blue", JINGGA: "orange", MERAH: "red"}
    wadah.container(key=f"{'kanan' if kanan else 'kiri'}_{kunci(''.join(t for _, t in isi))}_{ss.hal}").markdown(
        "　".join(f":{nama[w]}[●] {t}" for w, t in isi))


def tren(wadah, prediksi, banding, nama_banding, tip, kunci_, juta=False):
    legenda(wadah, (BIRU, "Prediksi"), (JINGGA, nama_banding), kanan=True)
    puncak_ = int(np.ceil(max(1, *prediksi, *banding) / 4) * 4)
    skala = [puncak_ * i / 4 for i in range(5)]
    fig = go.Figure()
    gaya = lambda w: dict(mode="lines+markers", line=dict(color=w, width=3), marker=dict(size=10, color=w, line=dict(color="white", width=1)))
    fig.add_scatter(x=label_hari, y=list(banding), hoverinfo="skip", **gaya(JINGGA))
    fig.add_scatter(x=label_hari, y=list(prediksi), fill="tozeroy", fillcolor="rgba(21,135,205,.07)", customdata=tip,
                    hovertemplate="%{customdata}<extra></extra>", **gaya(BIRU))
    fig.update_yaxes(range=[0, puncak_ * 1.06], tickvals=skala, ticktext=[o.angka(v / 1e6, 1) if juta else o.angka(v) for v in skala],
                     gridcolor="#dbe6ed", griddash="dash", zeroline=False, tickfont_color="#587688", fixedrange=True)
    fig.update_xaxes(type="category", showgrid=False, tickfont_color="#587688", range=[-.15, len(label_hari) - .85], fixedrange=True)
    fig.update_layout(xaxis_automargin=True, yaxis_automargin=True)
    gambar(wadah, fig, 290, kunci_)


# ---------- Cakupan ----------
kantor = o.baca("kantor").set_index("kode_kantor", drop=False)
induk = kantor[kantor.jenis_kantor == "Kanwil"]
NAMA = (kantor.jenis_kantor + " " + kantor.nama_kantor).to_dict()


def set_wilayah():
    atur(reg=ss[f"reg_{ss.versi}"], kan=SEMUA, cab=SEMUA, versi=ss.versi + 1)


def set_kanwil():
    k = ss[f"kan_{ss.versi}"]
    atur(reg=ss.reg if k == SEMUA else kantor.nama_kanwil[k], kan=k, cab=SEMUA, versi=ss.versi + 1)


def set_cabang():
    atur(kan=SEMUA, cab=ss[f"cab_{ss.versi}"], versi=ss.versi + 1)


def tujuan(nama):
    """Pilihan saat baris prioritas diklik: wilayah, loket Kanwil, atau cabang."""
    if ss.reg == "Nasional":
        return dict(reg=nama, kan=SEMUA, cab=SEMUA, versi=ss.versi + 1)
    loket = kantor.jenis_kantor[nama] == "Kanwil"
    return dict(kan=nama if loket else SEMUA, cab=SEMUA if loket else nama, versi=ss.versi + 1)


def kepala():
    atas = st.container(key="atas")
    with atas.container(key="kepala"):
        k = st.columns([3.4, 1, 1, 1, 1], vertical_alignment="center")
        with k[0].container(key="merek", horizontal=True, vertical_alignment="center"):
            st.image(LOGO, width=44)
            t = st.container(key="judul")
            t.markdown("MONITORING PAM　:red-badge[DATA DUMMY]")
            t.markdown("## Keselamatan Transportasi")
        tampil = ss.hal != 2
        pam = k[1 if tampil else 4].selectbox("PERIODE PAM", list(o.PAM_LALU), format_func=o.NAMA_PAM.get, key="pam")
        if tampil:
            pilihan = ["Nasional", *induk.nama_kanwil]
            k[2].selectbox("WILAYAH", pilihan, pilihan.index(ss.reg), key=f"reg_{ss.versi}", on_change=set_wilayah)
            pilihan = [SEMUA, *(induk if ss.reg == "Nasional" else induk[induk.nama_kanwil == ss.reg]).kode_kantor]
            k[3].selectbox("KANWIL", pilihan, pilihan.index(ss.kan), format_func=lambda x: NAMA.get(x, x), key=f"kan_{ss.versi}", on_change=set_kanwil)
            cabang = kantor[(kantor.nama_kanwil == ss.reg) & (kantor.jenis_kantor != "Kanwil")].kode_kantor.tolist()
            kosong = "Pilih wilayah" if ss.reg == "Nasional" else SEMUA if cabang else "Tanpa cabang"
            pilihan = [SEMUA, *cabang]
            k[4].selectbox("CABANG", pilihan, pilihan.index(ss.cab), format_func=lambda x: NAMA.get(x, kosong), disabled=not cabang,
                           key=f"cab_{ss.versi}", on_change=set_cabang)
    with atas.container(key="navigasi", horizontal=True):
        for i, n in enumerate(HALAMAN):
            st.button(f"0{i + 1}   {n}", key=f"nav_{'on' if i == ss.hal else 'off'}_{i}", type="tertiary", on_click=atur, kwargs=dict(hal=i))
    return pam


def cakupan_(reg, kan, cab):
    """Kode unit, kode cakupan, dan nama cakupan."""
    u = kan if kan != SEMUA else cab
    if u != SEMUA:
        return [u], u, NAMA[u] + (" • Loket" if u == kan else "")
    if reg != "Nasional":
        z = kantor[kantor.nama_kanwil == reg]
        return z.kode_kantor.tolist(), z.kode_wilayah.iloc[0], "Wilayah " + reg
    return kantor.kode_kantor.tolist(), "Nasional", "Nasional"


pam = kepala()
lalu, nama_pam = o.PAM_LALU[pam], o.NAMA_PAM[pam]
nama_lalu = o.NAMA_PAM[lalu]
kode, cakupan, area = cakupan_("Nasional", SEMUA, SEMUA) if ss.hal == 2 else cakupan_(ss.reg, ss.kan, ss.cab)
semua = o.gabungan(pam)
df = semua[semua.kode_kantor.isin(kode)]
h = o.harian(df)
label_hari = [o.hari(x) for x in h.hari_relatif_pam]


def puncak(kolom):
    return h.loc[h[kolom].idxmax()]


def judul(data, lampau=False):
    a, b = st.columns([6, 1], vertical_alignment="center")
    t = h.tanggal_lalu if lampau else h.tanggal
    a.markdown(f"# :red[0{ss.hal + 1}]　{HALAMAN[ss.hal]}　:blue-badge[**{area}**]")
    a.caption(f"{'Historis ' + nama_lalu if lampau else 'Prediksi ' + nama_pam}　 •　{o.tgl(t.iloc[0])} – {o.tgl(t.iloc[-1])}　 /　{len(h)} hari")
    b.download_button("↓　Unduh CSV", data.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"), mime="text/csv",
                      file_name=f"PAM_{HALAMAN[ss.hal]}_{nama_pam.replace('/', '-')}_{cakupan}.csv", width="stretch")


def tren_jumlah(t, kunci_):
    s, p = o.SATUAN[t], puncak(t)
    tip = [f"{o.hari(r.hari_relatif_pam)} • {o.tgl(r.tanggal)}<br>{area}<br>Prediksi {o.angka(r[t])} {s}<br>{o.tgl(r.tanggal_lalu)}: {o.angka(r[t + '_lalu'])}"
           + (f"<br>Estimasi {o.angka(r.MD)} MD dan {o.angka(r.LL)} LL" if t == "Laka" else "") for _, r in h.iterrows()]
    c = kartu(f"Tren harian • {o.LABEL[t]}", f"Puncak prediksi {o.tgl(p.tanggal)} ({o.hari(p.hari_relatif_pam)}) • {o.angka(p[t])} {s}")
    tren(c, h[t], h[t + "_lalu"], "Jumlah laka PAM tahun lalu" if t == "Laka" else f"Jumlah {s} PAM tahun lalu", tip, kunci_)


# ---------- 01 Ringkasan ----------
def peta(wadah):
    c = kartu(f"Peta laka per kecamatan • {nama_lalu}", "Historis PAM sebelumnya. Arahkan kursor ke titik untuk melihat laka, MD dan LL awal.", wadah, "stretch")
    z = o.baca("kecamatan")
    z = z[(z.periode_pam == lalu) & z.kode_kantor.isin(kode)]
    if z.empty:
        c.info("Tidak ada kejadian pada periode ini.")
        return
    a, b = c.columns([1, 2], vertical_alignment="center")
    kota = sorted(z.kota.unique())
    with a.container(key="fokus"):
        fokus = st.selectbox("Fokus kota", ["", *kota], format_func=lambda k: k or f"Semua kota ({len(kota)})",
                             key=f"kota_{pam}_{cakupan}", label_visibility="collapsed")
    z = z[z.kota == fokus] if fokus else z
    b.container(key="kanan_ringkas").markdown(f"**{len(z)} kecamatan · {o.angka(z.Laka.sum())} laka · {o.angka(z.MD.sum())} MD · {o.angka(z.LL.sum())} LL**")
    asal, letak, jari, (kiri, atas, lebar) = o.tata_titik(tuple(z.lat), tuple(z.lon), tuple(z.Laka))
    x, y = o.garis_pantai()
    fig = go.Figure(go.Scatter(x=(x - kiri) * 1000 / lebar, y=(y - atas) * 1000 / lebar, fill="toself", mode="lines",
                               line=dict(color="#e0edf5", width=.5), fillcolor="#e0edf5", hoverinfo="skip"))
    geser = np.abs(asal - letak).max(1) > 1e-9
    garis = np.stack([asal[geser], letak[geser], np.full_like(asal[geser], np.nan)], 1).reshape(-1, 2)
    fig.add_scatter(x=garis[:, 0], y=garis[:, 1], mode="lines", line=dict(color="#537d97", width=1.1), hoverinfo="skip")
    fig.add_scatter(x=letak[:, 0], y=letak[:, 1], mode="markers+text" if len(z) <= 5 else "markers", text=z.kecamatan, textposition="top center",
                    marker=dict(size=jari * 1.75, color=np.where(z.MD > 0, "#df4c42", "#0573a6"), line=dict(color="white", width=1.3), opacity=1),
                    customdata=[f"{r.kota} • {r.kecamatan}<br>{r.Laka} laka, {r.MD} MD, {r.LL} LL" for r in z.itertuples()],
                    hovertemplate="%{customdata}<extra></extra>")
    fig.update_xaxes(visible=False, range=[0, 1000], fixedrange=True)
    fig.update_yaxes(visible=False, range=[440, 0], fixedrange=True, scaleanchor="x", constrain="range")
    gambar(c, fig, 355, "peta", 0)
    c.markdown(":red[●] Ada MD　 :blue[●] Tanpa MD　 · Ukuran titik mengikuti jumlah laka.")
    c.caption("Titik memakai rata-rata koordinat laka per kecamatan. Titik berdekatan digeser dengan garis penunjuk. Pilih kota untuk memperbesar. Peta dasar GSHHG.")
    r = z.sort_values("Laka", ascending=False)[["kota", "kecamatan", "Laka", "MD", "LL"]]
    r.columns = ["Kota", "Kecamatan", "Laka", "MD", "LL"]
    tabel(c.expander("Rincian kecamatan"), r.astype(str))


def ringkasan():
    per = "nama_kanwil" if ss.reg == "Nasional" else "kode_kantor"
    r = df.groupby(per, sort=False)[["Laka_lalu", "Laka"]].sum().reset_index()
    r.columns = ["Cakupan", "PAM lalu", "Prediksi laka"]
    r["Aktivitas"] = [o.tumbuh(a, b) or 0 for a, b in zip(r["Prediksi laka"], r["PAM lalu"])]
    r["Prioritas"] = np.select([r.Aktivitas >= 20 - 1e-9, r.Aktivitas >= 10 - 1e-9], ["Tinggi", "Sedang"], "Rendah")
    r["Fitur model teratas"] = [o.nama_fitur(o.faktor("Laka", pam, df.loc[df[per] == n, "kode_kantor"].unique()).Porsi.idxmax()) for n in r.Cakupan]
    nama = (lambda x: x) if per == "nama_kanwil" else NAMA.get
    r = r.sort_values(ss.urut, ascending=not ss.turun).reset_index(drop=True)
    judul(r.assign(Cakupan=r.Cakupan.map(nama)))

    k = st.container(key="deret_kpi").columns(4)
    for n, t in [(1, "Laka"), (2, "Kunjungan")]:
        kpi(k[n - 1], n, o.LABEL[t], o.angka(h[t].sum()), ubah(h[t].sum(), h[t + "_lalu"].sum()) + " vs PAM lalu", h[t].tolist())
    uang, uang_lalu, p = h.Nominal_prediksi.sum(), h.Pengajuan.sum(), puncak("Laka")
    kpi(k[2], 3, "Nominal pengajuan klaim", o.rupiah(uang),
        f"**{o.angka(h.Klaim.sum())} berkas**  \nPAM lalu {o.rupiah(uang_lalu)} · {ubah(uang, uang_lalu)}")
    kpi(k[3], 4, "Puncak laka", o.tgl(p.tanggal), f"{o.hari(p.hari_relatif_pam)} · {o.angka(p.Laka)} kejadian")

    a, b = st.container(key="tumpuk_peta").columns([1.7, 1])
    peta(a)
    c = kartu("Pertumbuhan volume laka", f"Dibandingkan dengan {nama_lalu}", b, "stretch")
    jumlah = [int((r.Prioritas == x).sum()) for x in LENCANA]
    x, y = c.columns([1.5, 1], vertical_alignment="center")
    fig = go.Figure(go.Pie(labels=list(LENCANA), values=jumlah, hole=.72, sort=False, direction="clockwise", textinfo="none",
                           marker_colors=["#eb4050", "#f79e20", "#107fb3"], hovertemplate="%{label}: %{value}<extra></extra>"))
    fig.add_annotation(text=f"<b>{len(r)}</b>", showarrow=False, font_size=24, y=.56)
    fig.add_annotation(text="Wilayah" if per == "nama_kanwil" else "Unit", showarrow=False, font=dict(size=10, color="#57738b"), y=.38)
    gambar(x, fig, 160, "donat")
    for w, n, v in zip(["red", "orange", "blue"], LENCANA, jumlah):
        y.markdown(f":{w}[●] {n}　**{v}**")
    top = r.sort_values("Aktivitas", ascending=False).head(3)
    tabel(c, pd.DataFrame({"Cakupan": top.Cakupan.map(nama), "Laka": top["Prediksi laka"].map(o.angka),
                           "Aktivitas": [ubah(1 + v / 100, 1) for v in top.Aktivitas]}))

    tren_jumlah("Laka", "tren_ringkasan")
    c = kartu("Prioritas wilayah", "Ambang prioritas berdasarkan pertumbuhan • tinggi ≥20,00%, sedang 10,00–<20,00%, rendah <10,00%. "
              "Klik judul kolom untuk mengurutkan, klik nama untuk membuka cakupannya.")
    kisi(c, "prioritas", list(r.columns), [[nama(q[0]), o.angka(q[1]), o.angka(q[2]), ubah(1 + q[3] / 100, 1), f":{LENCANA[q[4]]}[**{q[4]}**]", q[5]]
                                           for q in r.itertuples(index=False)],
         [2.3, 1, 1.3, 1, 1, 2], lambda i: tujuan(r.Cakupan[i]), urut=True)


# ---------- 02 Profil historis ----------
# Tiap baris: jumlah batang yang langsung terlihat, lalu kartu-kartunya. Sisanya digulir di dalam kartu.
PROFIL = [(4, [("kelompok_usia", "Usia korban"), ("posisi_korban", "Posisi korban")]),
          (9, [("pekerjaan", "Pekerjaan"), ("kelompok_jam_kejadian", "Jam kejadian")]),
          (7, [("lokasi_kejadian", "Lokasi kejadian"), ("kendaraan", "Jenis kendaraan")]),
          (5, [("jenis_jalan", "Jenis jalan"), ("cuaca", "Cuaca")]),
          (3, [("jenis_kelamin", "Jenis kelamin"), ("kondisi_cahaya", "Kondisi cahaya"), ("status_tol", "Tol dan non-tol")])]
KENDARAAN = ["Motor", "Mobil", "Truk", "Bus", "Lainnya"]
KORBAN = {"kelompok_usia", "pekerjaan", "jenis_kelamin", "posisi_korban"}


def isi_profil():
    z = o.baca("profil")
    z = z[(z.periode_pam == lalu) & z.kode_kantor.isin(kode) & ~z.variabel.isin(["Motor", "Bus"])]
    lokasi = z.variabel == "lokasi_kejadian"
    z = z.assign(kategori=z.kategori.where(~lokasi, z.kategori + " - " + z.kode_kantor.map(kantor.nama_kanwil)))
    z = z.groupby(["variabel", "kategori"], sort=False).jumlah.sum().reset_index()
    z["porsi"] = 100 * z.jumlah / z.groupby("variabel").jumlah.transform("sum")
    # Satu kejadian dapat melibatkan beberapa kendaraan, jadi pembaginya jumlah kejadian.
    v = o.baca("kendaraan")
    v = v[(v.periode_pam == lalu) & v.kode_kantor.isin(kode)][["kejadian", *KENDARAAN]].sum()
    if v.kejadian:
        z = pd.concat([z, pd.DataFrame({"variabel": "kendaraan", "kategori": KENDARAAN, "jumlah": [int(v[k]) for k in KENDARAAN],
                                        "porsi": [100 * v[k] / v.kejadian for k in KENDARAAN]})], ignore_index=True)
    return z


def profil_historis():
    z = isi_profil()
    judul(z, lampau=True)
    for n, (w, label, v) in enumerate(zip(st.container(key="deret_kpi").columns(4), ["Kejadian laka", "Total korban", "Korban MD awal", "Korban LL awal"],
                                          [h.Laka_lalu.sum(), (h.MD_lalu + h.LL_lalu).sum(), h.MD_lalu.sum(), h.LL_lalu.sum()]), 1):
        kpi(w, n, label, o.angka(v))
    for i, (terlihat, baris) in enumerate(PROFIL):
        for w, (nama, teks) in zip(st.container(key=f"tumpuk_profil_{i}").columns(len(baris)), baris):
            a = z[z.variabel == nama]
            if nama == "kelompok_usia":
                a = a.set_index("kategori").reindex(["0–5", "6–25", "26–55", "≥56"]).dropna().reset_index()
            else:
                a = a.sort_values("kategori") if nama == "kelompok_jam_kejadian" else a.sort_values("jumlah", ascending=False, kind="stable")
            ket, opsi = f"{o.angka(a.jumlah.sum())} {'korban' if nama in KORBAN else 'kejadian'}", {}
            if nama == "kendaraan":
                ket = f"{o.angka(h.Laka_lalu.sum())} kejadian. Satu kejadian dapat melibatkan beberapa kendaraan."
            if nama == "lokasi_kejadian" and len(a):
                ket += f" di {len(a)} lokasi. Panjang batang dibandingkan dengan lokasi terbanyak."
                ket += " Gulir untuk melihat semuanya." if len(a) > terlihat else ""
                opsi = dict(letak=(.5, .76), penuh=a.porsi.max())
            c = kartu(teks, ket, w, "stretch").container(key=f"daftar_{nama}", height=33 * terlihat + 12, border=False)
            if len(a):
                batang(c, a.kategori.tolist(), a.porsi.tolist(), [f"{o.angka(n)} · {o.angka(p, 2)}%" for n, p in zip(a.jumlah, a.porsi)], f"profil_{nama}", **opsi)

    s = df[["Kunjungan_lalu", "Klaim_lalu", "GL", "Bayar", "Nominal", "Pengajuan"]].sum()
    tabel(kartu("Aktivitas pelayanan", "Berdasarkan tanggal transaksi"),
          pd.DataFrame([[o.angka(v) for v in s]], columns=["Kunjungan RS", "Pengajuan klaim", "GL terbit", "Pembayaran", "Nominal bayar (Rp)", "Nominal pengajuan (Rp)"]))

    j = o.baca("jam")
    slot = sorted(j.kelompok_jam_kejadian.unique())
    j = j[(j.periode_pam == lalu) & j.kode_kantor.isin(kode)].pivot_table(index="kelompok_jam_kejadian", columns="tanggal", values="jumlah", aggfunc="sum")
    m = j.reindex(index=slot, columns=h.tanggal_lalu).fillna(0).to_numpy()
    c = kartu(f"Pola jam kecelakaan • {area}", f"{nama_lalu} · {o.angka(m.sum())} kejadian. Biru lebih gelap menunjukkan lebih banyak laka pada rentang tiga jam tersebut. "
              f"Skala 0 sampai {o.angka(m.max())} laka.")
    hari_ = [o.tgl(t).rsplit(" ", 1)[0] for t in h.tanggal_lalu]
    nx, ny = len(hari_), len(slot)
    warna = ["#edf6ff", "#d7ebff", "#b7dafa", "#8fc5f5", "#65afe9", "#398bd7", "#1d69b6", "#124e98", "#073b80"]
    tingkat = np.ceil(8 * m / max(m.max(), 1)).astype(int)
    penuh = np.full((ny + 1, nx + 1), -1)
    penuh[:ny, :nx] = tingkat
    tip = [[f"{hari_[b]} · {slot[a]} · {int(m[a, b])} kejadian laka" if a < ny and b < nx else "Total" for b in range(nx + 1)] for a in range(ny + 1)]
    skala = [[i / 10, w] for i, w in enumerate(["#eff5fa"] + warna) for i in (i, i + 1)]
    fig = go.Figure(go.Heatmap(z=penuh, zmin=-1.5, zmax=8.5, colorscale=skala, showscale=False, xgap=2, ygap=2, customdata=tip,
                               hovertemplate="%{customdata}<extra></extra>"))
    angka_ = np.block([[m, m.sum(1, keepdims=True)], [m.sum(0, keepdims=True), m.sum(keepdims=True).reshape(1, 1)]])
    fig.update_layout(annotations=[dict(x=b, y=a, text=f"<b>{o.angka(angka_[a, b])}</b>", showarrow=False,
                                        font=dict(size=11, color="white" if penuh[a, b] >= 6 else "#062e52"))
                                   for a in range(ny + 1) for b in range(nx + 1)])
    fig.update_xaxes(tickvals=list(range(nx + 1)), ticktext=[*hari_, "Total"], side="top", showgrid=False, zeroline=False, fixedrange=True, tickfont_size=10.5)
    fig.update_yaxes(tickvals=list(range(ny + 1)), ticktext=[*slot, "Total"], autorange="reversed", showgrid=False, zeroline=False, fixedrange=True, tickfont_size=10.5)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    gambar(c, fig, 300, "jam")


# ---------- 03 Prediksi harian dan evaluasi ----------
@st.dialog("Rincian", width="large")
def jendela(t, i):
    """Rincian satu hari: Kanwil, lalu loket dan cabang."""
    x, k = h.iloc[i], ss.rinci
    r, total = o.rincian(pam, t, i, k)
    st.caption(f"{o.tgl(x.tanggal)}　•　{o.hari(x.hari_relatif_pam)}　/　{nama_pam}")
    isi = (f"{o.rupiah(total['Nominal_prediksi'])} · PAM lalu {o.rupiah(total['Pengajuan'])}" if t == "Klaim" else f"{o.angka(total[t + '_bulat'])} {o.SATUAN[t]}")
    st.markdown(f"## {NAMA[k] if k else 'Nasional'} · {isi}")
    if k:
        with st.container(key="kembali"):
            st.button("← Semua Kanwil", type="tertiary", on_click=atur, kwargs=dict(rinci=None))
    else:
        st.caption("Pilih Kanwil untuk melihat loket dan cabang.")
    uang = lambda q: [o.rupiah(q["Nominal_prediksi"]), o.rupiah(q["Pengajuan"]), ubah(q["Nominal_prediksi"], q["Pengajuan"])]

    def baris(nama, q):
        jumlah = [o.angka(q[t + "_bulat"]), o.angka(q[t + "_lalu"])]
        if t == "Klaim":
            return [nama, *uang(q), *jumlah]
        return [nama, *jumlah, *([o.angka(q["MD_bulat"]), o.angka(q["LL_bulat"]), lencana(int(q["skor"]))] if t == "Laka" else [])]
    kolom = {"Laka": ["Prediksi kejadian laka", "PAM tahun lalu", "Estimasi MD", "Estimasi LL", "Skor risiko"], "Kunjungan": ["Prediksi kunjungan RS", "PAM tahun lalu"],
             "Klaim": ["Estimasi nominal", "Nominal PAM lalu", "Δ nominal", "Pengajuan", "Pengajuan PAM lalu"]}[t]
    nama = [NAMA[u] if not k else ("Loket " if u == k else "") + NAMA[u] for u in r.index]
    kisi(st, "rinci", ["Unit layanan" if k else "Kanwil", *kolom], [baris(n, q) for n, (_, q) in zip(nama, r.iterrows())], [2.2] + [1.1] * len(kolom),
         None if k else lambda j: dict(rinci=r.index[j]), total=baris("Total", total), gulir=True)
    st.caption("Pembulatan mengikuti sisa pecahan terbesar agar jumlah setiap tingkat sama dengan total hariannya.")


def prediksi_harian():
    t = ss.target
    s, p = h[t], puncak(t)
    r = pd.DataFrame({"Tanggal": [o.tgl(x) for x in h.tanggal], "Hari": label_hari, "Prediksi": s.map(o.bulat), "PAM lalu": h[t + "_lalu"],
                      "Aktivitas (%)": [o.tumbuh(a, b) for a, b in zip(s, h[t + "_lalu"])]})
    skor = o.skor_risiko(h)
    if t == "Laka":
        r["Estimasi MD"], r["Estimasi LL"], r["Skor risiko"] = h.MD.map(o.bulat), h.LL.map(o.bulat), skor
    if t == "Klaim":
        r["Estimasi nominal"], r["Nominal PAM lalu"] = h.Nominal_prediksi, h.Pengajuan
    judul(r)
    with st.container(key="target", horizontal=True):
        for x in o.TARGET:
            st.button(o.LABEL[x], key=f"tab_{'on' if x == t else 'off'}_{x}", on_click=atur, kwargs=dict(target=x))
    k = st.container(key="deret_kpi").columns(4)
    uang, uang_lalu = h.Nominal_prediksi.sum(), h.Pengajuan.sum()
    if t == "Klaim":
        q = puncak("Nominal_prediksi")
        kpi(k[0], 1, "Estimasi nominal pengajuan", o.rupiah(uang), f"**{o.angka(s.sum())} berkas** · {nama_pam}")
        kpi(k[1], 2, "Nominal pengajuan PAM lalu", o.rupiah(uang_lalu), f"**{o.angka(h.Klaim_lalu.sum())} berkas** · {nama_lalu}")
        kpi(k[2], 3, "Aktivitas nominal", ubah(uang, uang_lalu), ("+" if uang > uang_lalu else "−") + o.rupiah(abs(uang - uang_lalu)))
        kpi(k[3], 4, "Puncak nominal", o.tgl(q.tanggal), f"{o.rupiah(q.Nominal_prediksi)} · **{o.angka(q.Klaim)} berkas**")
        tip = [f"{o.tgl(x.tanggal)} ({o.hari(x.hari_relatif_pam)})<br>Estimasi {o.rupiah(x.Nominal_prediksi)}<br>{o.tgl(x.tanggal_lalu)}: {o.rupiah(x.Pengajuan)}" for x in h.itertuples()]
        tren(kartu("Tren harian • Nominal pengajuan klaim (Rp juta)", f"Puncak prediksi {o.tgl(q.tanggal)} ({o.hari(q.hari_relatif_pam)}) • {o.rupiah(q.Nominal_prediksi)}"),
             h.Nominal_prediksi, h.Pengajuan, "Nominal PAM tahun lalu", tip, "tren_nominal", juta=True)
        st.container(key="catatan_nominal").markdown("Estimasi nominal memakai prediksi jumlah pengajuan sebelum pembulatan × rata-rata nominal pengajuan per kantor pada PAM lalu. "
                                                     "Kantor tanpa riwayat memakai rata-rata nasional. Pembanding memakai tanggal pengajuan.")
    else:
        kpi(k[0], 1, "Jumlah prediksi", o.angka(s.sum()))
        kpi(k[1], 2, "Jumlah PAM lalu", o.angka(h[t + "_lalu"].sum()))
        kpi(k[2], 3, "Aktivitas", ubah(s.sum(), h[t + "_lalu"].sum()))
        kpi(k[3], 4, "Hari puncak", o.tgl(p.tanggal))
        tren_jumlah(t, "tren_prediksi")

    buka = None
    if t == "Laka":
        c = kartu("Skor risiko harian", "Bobot usulan belum divalidasi. Risiko dihitung ulang pada tiap tingkat dan tidak dijumlahkan. Klik satu hari untuk rinciannya.")
        for i, (w, n) in enumerate(zip(c.container(key="strip").columns(len(h)), skor)):
            if w.button(f"{label_hari[i]}\n\n**{n}**", key=f"risiko_{o.kelas_risiko(n)}_{i}", on_click=atur, kwargs=dict(rinci=None), width="stretch"):
                buka = i
        c.caption("Rendah 0–39　 •　 Sedang 40–69　 •　 Tinggi 70–100")
        c.expander("Dasar perhitungan").markdown(
            "40% volume laka, 30% pertumbuhan, 20% estimasi MD dan 10% estimasi LL. Volume dan korban memakai persentil terhadap hari PAM sebelumnya di cakupan yang sama. "
            "Pertumbuhan memakai skor 50 ditambah selisih dalam poin persentase, dibatasi 0–100, dan 50 jika tanpa basis. MD dan LL berasal dari rasio historis sehingga "
            "sebagian informasi volume terhitung kembali. Skor ini bukan probabilitas.")

    c = kartu("Rincian harian", "Klik tanggal untuk melihat Kanwil, lalu pilih Kanwil untuk rincian loket dan cabang. " + (
        "MD dan LL memakai rasio historis. Total MD dan LL menjumlahkan estimasi harian yang sudah dibulatkan. Total prediksi utama dan persentase memakai nilai asli."
        if t == "Laka" else "Jumlah pengajuan ditampilkan sebagai informasi pendukung." if t == "Klaim" else ""))
    jumlah = [[o.angka(a), o.angka(b), ubah(a, b)] for a, b in zip(s, h[t + "_lalu"])] + [[o.angka(s.sum()), o.angka(h[t + "_lalu"].sum()), ubah(s.sum(), h[t + "_lalu"].sum())]]
    tambah = [[]] * (len(h) + 1)
    kepala_ = ["Tanggal", "Hari", f"Prediksi {o.LABEL[t]}", f"Jumlah {'laka' if t == 'Laka' else o.SATUAN[t]} PAM tahun lalu", "Aktivitas"]
    if t == "Laka":
        kepala_ += ["Estimasi MD", "Estimasi LL", "Skor risiko"]
        tambah = [[o.angka(a), o.angka(b), lencana(n)] for a, b, n in zip(h.MD, h.LL, skor)] + [[o.angka(r["Estimasi MD"].sum()), o.angka(r["Estimasi LL"].sum()), "—"]]
    nilai = [a + b for a, b in zip(jumlah, tambah)]
    if t == "Klaim":
        kepala_ = ["Tanggal", "Hari", "Estimasi nominal", "Nominal PAM lalu", "Δ nominal", "Pengajuan", "Pengajuan PAM lalu", "Δ jumlah"]
        depan = [[o.rupiah(a), o.rupiah(b), ubah(a, b)] for a, b in zip([*h.Nominal_prediksi, uang], [*h.Pengajuan, uang_lalu])]
        nilai = [a + b for a, b in zip(depan, jumlah)]
    kisi(c, "harian", kepala_, [[a, b, *n] for a, b, n in zip(r.Tanggal, label_hari, nilai)], [1.3, .6, 1.4, 1.7, 1, 1, 1, 1.4][:len(kepala_)],
         lambda i: dict(rinci=None), total=["Total", "", *nilai[-1]])
    buka = next((i for i in range(len(h)) if ss.get(f"baris_harian_{i}")), buka)

    evaluasi(t)
    if buka is not None:
        jendela(t, buka)


def saring_evaluasi():
    """Filter khusus faktor prediksi dan hasil uji. Prediksi harian di atas tetap nasional."""
    c = st.container(key="saring")
    a, b, d, e = c.columns([1.6, 1, 1, .5], vertical_alignment="center")
    kode_, cak, nama = cakupan_("Nasional" if ss.ek == SEMUA else kantor.nama_kanwil[ss.ek], SEMUA, SEMUA) if ss.eu == SEMUA else ([ss.eu], ss.eu, ("Loket " if ss.eu == ss.ek else "") + NAMA[ss.eu])
    if ss.ek != SEMUA and ss.eu == SEMUA:
        nama = NAMA[ss.ek] + " • Semua unit"
    a.markdown("## Filter evaluasi model")
    a.caption("Faktor prediksi dan hasil uji mengikuti pilihan ini. Prediksi harian di atas tetap nasional.")
    a.markdown(f":blue-badge[**{nama}**]")
    pilih = [SEMUA, *induk.kode_kantor]
    b.selectbox("Kanwil", pilih, pilih.index(ss.ek), format_func=lambda x: "Nasional" if x == SEMUA else kantor.nama_kanwil[x], key=f"ek_{ss.ev}",
                on_change=lambda: atur(ek=ss[f"ek_{ss.ev}"], eu=SEMUA, ev=ss.ev + 1))
    unit = [] if ss.ek == SEMUA else kantor[kantor.kode_kanwil == ss.ek].kode_kantor.tolist()
    pilih = [SEMUA, *unit]
    d.selectbox("Loket / Cabang", pilih, pilih.index(ss.eu), disabled=not unit, key=f"eu_{ss.ev}",
                format_func=lambda x: ("Semua unit" if unit else "Pilih Kanwil") if x == SEMUA else ("Loket " if x == ss.ek else "") + NAMA[x],
                on_change=lambda: atur(eu=ss[f"eu_{ss.ev}"], ev=ss.ev + 1))
    e.button("Atur ulang", type="tertiary", on_click=lambda: atur(ek=SEMUA, eu=SEMUA, ev=ss.ev + 1))
    return kode_, cak, nama


def evaluasi(t):
    kode_, cak, nama = saring_evaluasi()
    isi, _ = o.muat_model(t)
    terpilih, satuan = isi["metode"], o.LABEL[t].lower().replace("rs", "RS")

    f = o.faktor(t, pam, kode_)
    c = kartu(f"Faktor prediksi · {o.LABEL[t]}", f"Rata-rata kontribusi SHAP • {nama} • per hari sebelum rekonsiliasi. Urutan mengikuti besar kontribusi bersih.")
    a, b = c.container(key="tumpuk_shap").columns([1.7, 1], vertical_alignment="center")
    legenda(a, (BIRU, "Menurunkan prediksi"), (MERAH, "Menaikkan prediksi"))
    nilai = f["SHAP per hari"].head(10)
    dua_arah(a, [o.nama_fitur(n, t) for n in nilai.index], nilai.tolist(), [("+" if v > 0 else "") + o.angka(v, 3) for v in nilai],
             [MERAH if v > 0 else "#1677b3" for v in nilai], "shap")
    with b.container(key="samping_shap"):
        st.caption("RINGKASAN MODEL")
        for x, kata in [(f[f["SHAP per hari"] > 0], "Menambah"), (f[f["SHAP per hari"] < 0], "Mengurangi")]:
            if len(x):
                st.markdown(f"## {o.nama_fitur(x.index[0], t)}")
                st.markdown(f"{kata} {o.angka(abs(x['SHAP per hari'].iloc[0]), 3)} {satuan} per hari terhadap nilai dasar model.")
        st.caption("Nilai positif dan negatif dapat saling mengimbangi antarhari. Angka ini tidak menunjukkan efek kausal.")
    tabel(c.expander("Semua faktor dan porsi absolut"), pd.DataFrame({"Faktor": [o.nama_fitur(n, t) for n in f.index],
                                                                     "SHAP per hari": [o.angka(v, 4) for v in f["SHAP per hari"]], "Porsi |SHAP|": [o.angka(v, 2) + "%" for v in f.Porsi]}))

    if t == "Klaim":
        evaluasi_nominal(kode_, nama)

    st.markdown(f"# Evaluasi model · {'Jumlah berkas klaim' if t == 'Klaim' else o.LABEL[t]}")
    st.caption(f"Uji {nama_lalu} • {o.tgl(h.tanggal_lalu.iloc[0])} – {o.tgl(h.tanggal_lalu.iloc[-1])} • {len(h)} hari • {nama}")
    u = o.baca("uji")
    u = u[(u.periode_pam == lalu) & (u.Target == t) & u.kode_kantor.isin(kode_)]
    z = o.baca("uji_hierarki")
    z = z[(z.PAM == lalu) & (z.Target == t) & (z.Unit == cak)].sort_values("tanggal")
    akhir, nyata, duga = o.metrik(z.Terpilih, z.Aktual), z.loc[z.Aktual.idxmax()], z.loc[z.Terpilih.idxmax()]
    keluarga, paket, dalam = isi["pemenang"].split()
    c = st.container(key="pilihan_model")
    c.markdown("PILIHAN VALIDASI GLOBAL")
    c.markdown(f"## {keluarga} {paket} · kedalaman {dalam[1:]}　 /　{'Campuran 50,00% bottom-up dan 50,00% WLS' if terpilih == 'Campuran' else terpilih}")
    c.markdown(f"Uji {nama_lalu} • {nama}　 /　 WAPE akhir {'—' if pd.isna(akhir['WAPE (%)']) else o.angka(akhir['WAPE (%)'], 2) + '%'}　 /　 "
               f"Puncak aktual {o.tgl(nyata.tanggal)} · prediksi {o.tgl(duga.tanggal)}")
    c = kartu(f"Tren uji • {o.LABEL[t]}", f"Puncak prediksi {o.tgl(duga.tanggal)} • {o.angka(duga.Terpilih)} {o.SATUAN[t]}")
    tren(c, z.Terpilih, z.Aktual, "Aktual uji", [f"{o.tgl(r.tanggal)}<br>Prediksi {o.angka(r.Terpilih)}<br>Data uji {o.angka(r.Aktual)}" for r in z.itertuples()], "tren_uji")

    teks = lambda m: pd.DataFrame([[r["Metode"], *[o.angka(r[k], 3 if i < 2 else 2) for i, k in enumerate(["MAE", "RMSE", "sMAPE (%)", "WAPE (%)"])]] for r in m],
                                  columns=["Metode", "MAE", "RMSE", "sMAPE (%)", "WAPE (%)"])
    m = sorted([{"Metode": n, **o.metrik(u[n], u.Aktual)} for n in ["Seasonal Naïve", "SARIMAX", "XGBoost"]], key=lambda r: r["MAE"])
    tabel(kartu("Perbandingan model kantor", "MAE terkecil pada cakupan ini ditandai hijau. Metrik dihitung per kantor per hari. Seasonal Naïve adalah baseline."), teks(m), 0)
    cara = ["Bottom-up", "Langsung", "WLS", "Campuran"]
    tabel(kartu("Rekonsiliasi hierarki", f"Metrik dihitung setelah agregasi ke {nama}. Baris hijau mengikuti pilihan validasi."),
          teks([{"Metode": n, **o.metrik(z[n], z.Aktual)} for n in cara]), cara.index(terpilih))
    if t == "Laka":
        posko = o.shap(t)
        posko = posko[(posko.periode_pam == pam) & posko.kode_kantor.isin(kode_)].groupby("tanggal").posko_tahun_lalu.sum()
        rata = posko.mean()
        c = kartu(f"Jumlah posko tahun lalu • {nama}", f"Kontribusi SHAP bertanda terhadap prediksi laka {nama_pam} sebelum rekonsiliasi.")
        c.container(key="catatan_posko").markdown(
            f"**Rata-rata {'positif' if rata > 0 else 'negatif' if rata < 0 else 'netral'} · {'+' if rata > 0 else ''}{o.angka(rata, 4)} kejadian per hari**  \n"
            f"{(posko < 0).sum()} hari negatif dan {(posko > 0).sum()} hari positif. Nilai negatif berarti fitur ini menarik prediksi ke bawah dari nilai dasar model. "
            "Angka ini tidak mengukur dampak penambahan satu posko.")
    st.container(key="catatan_batas").markdown(
        "**Keterbatasan.** Data latih dan data uji berasal dari generator yang sama. Angka di atas menunjukkan pipeline berjalan, bukan akurasi di lapangan. "
        "Kesalahan per kantor jauh lebih besar daripada total nasional karena kejadian hariannya sedikit.")


def evaluasi_nominal(kode_, nama):
    y, tarif = o.baca("uji_hierarki"), o.baca("tarif_uji")
    y = y[(y.PAM == lalu) & (y.Target == "Klaim") & (y.Level == "Kantor") & y.Unit.isin(kode_)]
    y = y.merge(tarif[tarif.periode_pam == lalu], left_on="Unit", right_on="kode_kantor")
    duga = np.floor(y.Terpilih * y.tarif + .5).groupby(y.tanggal).sum()
    nyata = semua[semua.kode_kantor.isin(kode_)].groupby("tanggal_lalu").Pengajuan.sum()
    e = (duga - nyata).abs()
    st.markdown("# Evaluasi nominal klaim")
    st.caption(f"Uji {nama_lalu} • {nama} · Berdasarkan tanggal pengajuan")
    k = st.container(key="deret_kpi_nominal").columns(4)
    kpi(k[0], 1, "Estimasi nominal uji", o.rupiah(duga.sum()), f"**{o.angka(y.Terpilih.sum())} berkas**")
    kpi(k[1], 2, "Nominal aktual uji", o.rupiah(nyata.sum()), f"**{o.angka(y.Aktual.sum())} berkas**")
    kpi(k[2], 3, "MAE nominal harian", o.rupiah(e.mean()), "Rata-rata selisih absolut")
    kpi(k[3], 4, "WAPE nominal", o.angka(100 * e.sum() / nyata.sum(), 2) + "%" if nyata.sum() else "—", "Kesalahan absolut tertimbang")
    acuan = {"Nataru 2025": "Nataru 2024/2025", "Lebaran 2026": "Lebaran 2025"}[lalu]
    st.container(key="catatan_uji").markdown(f"Estimasi uji memakai prediksi jumlah berkas per kantor × rata-rata nominal pengajuan {acuan}. "
                                             "Jika kantor belum memiliki riwayat, dipakai rata-rata nasional. SHAP dan tabel model menjelaskan jumlah berkas.")


# ---------- 04 Rekomendasi ----------
def rekomendasi():
    r = o.baca("rekomendasi")
    r = r[(r.periode_pam == pam) & (r.cakupan == cakupan)][["nama_intervensi", "Dasar", "Waktu", "jenis_kolaborator"]]
    r.columns = ["Usulan kegiatan", "Dasar historis", "Waktu usulan", "Mitra"]
    judul(r)
    z = isi_profil()
    jam = z[z.variabel == "kelompok_jam_kejadian"].sort_values("jumlah", ascending=False, kind="stable")
    lok = o.baca("profil")
    lok = lok[(lok.periode_pam == lalu) & (lok.variabel == "lokasi_kejadian") & lok.kode_kantor.isin(kode)]
    lok = lok.assign(nama=[NAMA[k] + (" • Loket" if k in induk.index else "") for k in lok.kode_kantor]).sort_values(["jumlah", "nama", "kategori"], ascending=[False, True, True])
    p, k = puncak("Laka"), st.container(key="deret_kpi").columns(4)
    kpi(k[0], 1, "Prediksi laka", o.angka(h.Laka.sum()), ubah(h.Laka.sum(), h.Laka_lalu.sum()) + " vs PAM lalu")
    kpi(k[1], 2, "Puncak laka", o.tgl(p.tanggal), o.hari(p.hari_relatif_pam))
    kpi(k[2], 3, "Jam terbanyak sebelumnya", jam.kategori.iloc[0] if len(jam) else "—", f"{o.angka(jam.jumlah.max() if len(jam) else 0)} kejadian")
    sama = int((lok.jumlah == lok.jumlah.max()).sum())
    kpi(k[3], 4, "Lokasi terbanyak sebelumnya", lok.nama.iloc[0] if len(lok) else "—",
        f"{lok.kategori.iloc[0]} · {o.angka(lok.jumlah.iloc[0])} kejadian" + (f"  \n{sama} lokasi sama tinggi" if sama > 1 else "") if len(lok) else "")

    c = kartu("Prediksi harian dan hari puncak", "Batang berwarna menandai prediksi tertinggi sebelum pembulatan. Setiap baris memiliki skala sendiri. Arahkan kursor untuk melihat tanggal dan jumlah.")
    for t, w in WARNA.items():
        p = puncak(t)
        a, b, d = c.container(key=f"barispuncak_{t}").columns([1.2, 5.4, 1.3], vertical_alignment="center")
        a.markdown(f"## {o.LABEL[t]}")
        a.caption(f"{o.tgl(p.tanggal)} · {o.hari(p.hari_relatif_pam)}")
        fig = go.Figure(go.Bar(x=label_hari, y=h[t], customdata=[f"{o.tgl(x)} · {q} • {o.angka(n)} {o.SATUAN[t]}" for x, q, n in zip(h.tanggal, label_hari, h[t])],
                               marker=dict(color=[w if i == p.name else "#cce2ef" for i in h.index], cornerradius=3), hovertemplate="%{customdata}<extra></extra>"))
        fig.update_yaxes(visible=False, fixedrange=True)
        fig.update_xaxes(automargin=True, type="category", tickfont=dict(color="#5a7287", size=11), fixedrange=True)
        gambar(b, fig, 105, f"puncak_{t}", 2)
        with d.container(key=f"nilai_{t}"):
            st.markdown(f"## {o.angka(p[t])} {o.SATUAN[t]}")
            st.caption("pada hari puncak")

    c = kartu(f"Tiga usulan keselamatan • {area}", f"Profil {nama_lalu} menjadi dasar penentuan sasaran. Tanggal puncak membantu menentukan kapan harus bersiap.")
    tabel(c, r)
    c.container(key="catatan_usulan").markdown("Urutan mengikuti aturan yang menggabungkan proporsi historis dan kelompok fitur model. Profil menunjukkan konsentrasi kejadian, tanpa menyimpulkan penyebab "
                                               "atau efektivitas kegiatan. Waktu usulan adalah acuan perencanaan. Sesuaikan kegiatan yang jadwalnya telah lewat.")
    siap = ["Koordinasikan kesiapan petugas PAM", "Tinjau jadwal petugas kunjungan bersama RS", "Tinjau kapasitas petugas pengajuan klaim"]
    tabel(kartu("Kesiapan pelayanan", "Jumlah tertinggi yang diprediksi dalam satu hari, dibulatkan ke satuan terdekat."),
          pd.DataFrame([[o.LABEL[t], o.tgl(puncak(t).tanggal), f"{o.angka(puncak(t)[t])} {o.SATUAN[t]}", x] for t, x in zip(o.TARGET, siap)],
                       columns=["Aktivitas", "Puncak", "Prediksi pada hari puncak", "Usulan persiapan"]))
    fatalitas()


def fatalitas():
    v = o.baca("kendaraan")
    v = v[(v.periode_pam == lalu) & v.kode_kantor.isin(kode)].drop(columns=["periode_pam", "kode_kantor"]).sum()
    jenis = ["Motor", "Mobil", "Truk", "Bus", "Lainnya"]
    x1 = [100 * v[j] / v.kejadian if v.kejadian else 0 for j in jenis]
    x2 = [100 * v[j + "_fatal"] / v.fatal if v.fatal else 0 for j in jenis]
    c = kartu(f"Frekuensi dan fatalitas · {area}", f"{nama_lalu} · {o.angka(v.kejadian)} kejadian, termasuk {o.angka(v.fatal)} kejadian dengan korban MD. Satu kejadian dapat melibatkan beberapa jenis kendaraan.")
    a, b = c.container(key="tumpuk_fatal").columns([1.7, 1], vertical_alignment="center")
    legenda(a, (BIRU, "Seluruh laka"), (JINGGA, "Laka dengan MD"))
    y = list(range(5))
    fig = go.Figure([go.Bar(y=y, x=[-n for n in x1], orientation="h", width=.42, marker=dict(color="#1577b2", cornerradius=2), customdata=jenis, text=[o.angka(n, 2) + "%" for n in x1],
                            textposition="none", hovertemplate="%{customdata}: %{text} dari seluruh laka<extra></extra>"),
                     go.Bar(y=y, x=x2, orientation="h", width=.42, marker=dict(color="#ed902f", cornerradius=2), customdata=jenis, text=[o.angka(n, 2) + "%" for n in x2],
                            textposition="none", hovertemplate="%{customdata}: %{text} dari laka dengan MD<extra></extra>")])
    for i, j in enumerate(jenis):
        for x, teks, jangkar, geser in [(0, f"<b>{j}</b>", "left", 0), (0, o.angka(x1[i], 2) + "%", "left", 66), (1, o.angka(x2[i], 2) + "%" if v.fatal else "—", "right", 0)]:
            fig.add_annotation(x=x, xref="paper", y=i, text=teks, showarrow=False, xanchor=jangkar, xshift=geser)
    fig.add_vline(x=0, line=dict(color="#b7cddd", width=2))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(visible=False, range=[-100, 100], domain=[.24, .9], fixedrange=True)
    fig.update_yaxes(visible=False, range=[4.5, -.5], fixedrange=True)
    gambar(a, fig, 170, "fatal", 0)
    with b.container(key="samping_fatal"):
        st.caption("POLA HISTORIS")
        if v.kejadian:
            st.markdown(f"## {jenis[int(np.argmax(x1))]} paling sering terlibat")
        st.markdown(f"Keterlibatan terbanyak pada laka dengan MD adalah {jenis[int(np.argmax(x2))].lower()}." if v.fatal else "Tidak ada laka dengan MD pada cakupan ini.")
        st.caption("Proporsi keterlibatan belum menunjukkan risiko per perjalanan.")

    w = o.baca("odds")
    w = w[w.periode_pam == lalu].sort_values("odds", ascending=False)
    c = kartu("Faktor yang berkaitan dengan fatalitas · Nasional", f"{nama_lalu} · Analisis regresi logistik eksploratif. Target berupa kejadian dengan sedikitnya satu korban MD.")
    a, b = c.container(key="tumpuk_odds").columns([1.7, 1], vertical_alignment="center")
    dua_arah(a, w.faktor.tolist(), np.log(w.odds).tolist(), [o.angka(n, 2) + "×" for n in w.odds],
             [ABU if lo <= 1 <= hi else MERAH if n > 1 else "#1677b3" for n, lo, hi in zip(w.odds, w.bawah, w.atas)], "odds")
    with b.container(key="samping_odds"):
        st.markdown("**Cara membaca odds ratio**")
        st.caption("Garis tengah 1×. Merah menunjukkan odds MD lebih tinggi, biru lebih rendah. Abu-abu berarti interval kepercayaan 95% mencakup 1.")
        st.markdown("Setiap kendaraan dibandingkan dengan ketidakhadirannya, dengan faktor lain tetap. Malam pukul 18.00–05.59 dibandingkan siang. Skala logaritmik.")
    tabel(c.expander("Lihat interval kepercayaan nasional"), pd.DataFrame(
        [[r.faktor, o.angka(r.odds, 2) + "×", f"{o.angka(r.bawah, 2)} – {o.angka(r.atas, 2)}"] for r in w.itertuples()], columns=["Faktor", "Odds ratio", "IK 95%"]))


with st.container(key="isi"):
    [ringkasan, profil_historis, prediksi_harian, rekomendasi][ss.hal]()
    st.container(key="kaki").caption("**Data dummy (sintetis)**　 •　 Prediksi per 17 Des 2026　 •　 Riwayat sampai 14 Des 2026")
