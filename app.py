from pathlib import Path
from datetime import date, time
import json
import io

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

try:
    import plotly.express as px
except ImportError:
    px = None

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "dataset" / "heart_disease_cleveland_synthetic.csv"

st.set_page_config(page_title="Heart Disease Data Explorer", page_icon="❤️", layout="wide")

@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if DEFAULT_DATA.exists():
        return pd.read_csv(DEFAULT_DATA)
    return pd.DataFrame()


def target_label(value):
    return "Positif (1)" if int(value) == 1 else "Negatif (0)"


def page_header(title, description):
    st.title(title)
    st.caption(description)
    st.divider()


df = load_data()

with st.sidebar:
    st.title("❤️ Heart Data Explorer")
    st.caption("Praktik Streamlit — Modul Bab 1 & 2")
    page = st.radio(
        "Navigasi praktik",
        [
            "Beranda & Bab 1",
            "Dasar dan Elemen Teks",
            "Menampilkan Data",
            "Menampilkan Grafik",
            "Layout & Container",
        ],
    )
    st.divider()
    st.subheader("Dataset")
    uploaded_csv = st.file_uploader("Ganti dataset (CSV)", type=["csv"], key="global_csv")
    if uploaded_csv is not None:
        df = load_data(uploaded_csv)
        st.success("Dataset unggahan berhasil dibaca.")
    else:
        st.caption("Menggunakan dataset bawaan project.")

if df.empty:
    st.error("Dataset tidak ditemukan. Pastikan file CSV berada di folder dataset.")
    st.stop()

# Prepare common dataset information without silently changing source values.
missing_total = int(df.isna().sum().sum())
num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in df.columns if c not in num_cols]

if page == "Beranda & Bab 1":
    page_header("Heart Disease Data Explorer", "Aplikasi praktik pembuatan web menggunakan Python dan Streamlit berdasarkan modul Bab 1–2.")
    st.write("Selamat datang! Aplikasi ini dibuat dari awal menggunakan Streamlit dan dataset penyakit jantung milik kelompok.")
    st.subheader("Ringkasan dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah baris", f"{len(df):,}")
    c2.metric("Jumlah kolom", len(df.columns))
    c3.metric("Nilai kosong", missing_total)
    c4.metric("Kolom target", "target" if "target" in df.columns else "Tidak tersedia")
    st.subheader("Praktik Bab 1 — Aplikasi pertama")
    st.write("Hello World! Aplikasi Streamlit berhasil dijalankan.")
    st.info("Bab 1 meliputi pengenalan Streamlit, instalasi lingkungan Python, pembuatan file Python, dan menjalankan aplikasi dengan perintah `streamlit run app.py`.")
    st.subheader("Pratinjau dataset")
    st.dataframe(df.head(10), use_container_width=True)
    st.caption("Dataset yang digunakan: heart_disease_cleveland_synthetic.csv")

elif page == "Dasar dan Elemen Teks":
    page_header("Bab 2.1–2.2 | Dasar Streamlit & Elemen Teks", "Contoh penggunaan write, markdown, title, header, subheader, caption, code, text, latex, dan divider.")
    st.write("Ini contoh `st.write()` untuk menampilkan teks, angka, dan objek Python.")
    st.write("Jumlah baris dataset:", len(df))
    st.markdown("Teks **tebal**, *miring*, dan :blue[berwarna biru].")
    st.title("Contoh st.title()")
    st.header("Contoh st.header()")
    st.subheader("Contoh st.subheader()")
    st.caption("Contoh st.caption() — teks keterangan berukuran kecil.")
    st.code("import streamlit as st\nst.write('Hello World!')", language="python")
    st.text("Contoh st.text() menampilkan teks biasa.")
    st.latex(r"P(target=1) = \frac{jumlah\ data\ positif}{jumlah\ seluruh\ data}")
    st.divider()
    st.write("Informasi tipe data kolom:")
    st.json({col: str(dtype) for col, dtype in df.dtypes.items()})

elif page == "Menampilkan Data":
    page_header("Bab 2.3 | Menampilkan Data", "Praktik st.dataframe, st.table, st.metric, dan st.json menggunakan dataset kelompok.")
    st.subheader("DataFrame interaktif")
    st.dataframe(df, use_container_width=True, height=320)
    st.subheader("Tabel statis")
    st.table(df.head(5))
    st.subheader("Metrik dataset")
    a, b, c = st.columns(3)
    a.metric("Rata-rata usia", f"{df['age'].mean():.1f}" if "age" in df else "-", help="Rata-rata kolom age")
    b.metric("Rata-rata kolesterol", f"{df['chol'].mean():.1f}" if "chol" in df else "-", help="Rata-rata kolom chol")
    c.metric("Total nilai kosong", missing_total)
    st.subheader("Struktur JSON")
    st.json({"jumlah_baris": len(df), "jumlah_kolom": len(df.columns), "kolom": df.columns.tolist(), "nilai_kosong_per_kolom": df.isna().sum().to_dict()})
    st.subheader("Editor data")
    st.caption("Data dapat diedit pada tampilan ini. Perubahan hanya berlaku selama sesi aplikasi dan tidak menimpa file CSV asli.")
    edited = st.data_editor(df.head(20), use_container_width=True, num_rows="dynamic", key="data_editor")
    st.write("Jumlah baris pada editor:", len(edited))

elif page == "Menampilkan Grafik":
    page_header("Bab 2.4 | Menampilkan Grafik", "Grafik garis, area, batang, Matplotlib, Plotly, dan peta. Pilih atribut dataset untuk mengeksplorasi pola.")
    numeric = num_cols or ["age"]
    selected = st.multiselect("Pilih atribut numerik", numeric, default=numeric[: min(3, len(numeric))])
    if selected:
        chart_df = df[selected].apply(pd.to_numeric, errors="coerce").dropna(how="all").reset_index(drop=True)
        st.subheader("Grafik garis — st.line_chart")
        st.line_chart(chart_df)
        st.subheader("Grafik area — st.area_chart")
        st.area_chart(chart_df)
        st.subheader("Grafik batang — st.bar_chart")
        st.bar_chart(chart_df.head(30))
        st.subheader("Grafik Matplotlib — st.pyplot")
        fig, ax = plt.subplots()
        if "age" in df.columns:
            df["age"].dropna().plot(kind="hist", bins=15, ax=ax)
            ax.set_xlabel("Usia")
            ax.set_ylabel("Frekuensi")
            ax.set_title("Distribusi Usia")
        else:
            chart_df.head(20).plot(ax=ax)
        st.pyplot(fig)
        plt.close(fig)
        if px is not None:
            st.subheader("Grafik interaktif Plotly — st.plotly_chart")
            if "age" in df.columns and "chol" in df.columns:
                plot_df = df.dropna(subset=["age", "chol"]).copy()
                color_col = "target" if "target" in plot_df else None
                fig_plotly = px.scatter(plot_df, x="age", y="chol", color=color_col, title="Usia dan Kolesterol")
                st.plotly_chart(fig_plotly, use_container_width=True)
            else:
                st.plotly_chart(px.histogram(df, x=selected[0]), use_container_width=True)
        else:
            st.warning("Plotly belum terpasang. Jalankan pip install plotly.")
    else:
        st.warning("Pilih minimal satu atribut numerik.")
    st.subheader("Peta — st.map")
    st.caption("Dataset penyakit jantung ini tidak memiliki kolom latitude dan longitude, sehingga tidak tepat jika titik lokasi dibuat-buat. Contoh peta hanya ditampilkan jika dataset yang diunggah menyediakan kedua kolom tersebut.")
    if {"latitude", "longitude"}.issubset(df.columns):
        st.map(df[["latitude", "longitude"]].dropna())
    else:
        st.info("Peta tidak ditampilkan karena dataset tidak memiliki koordinat geografis.")

elif page == "Layout & Container":
    page_header("Bab 2.7 | Layout dan Container", "Praktik sidebar, columns, tabs, expander, container, dan empty.")
    st.sidebar.success("Ini contoh elemen sidebar dari halaman Layout.")
    left, right = st.columns(2)
    with left:
        st.subheader("Kolom kiri")
        st.metric("Jumlah data", len(df))
    with right:
        st.subheader("Kolom kanan")
        st.metric("Jumlah atribut", len(df.columns))
    tab1, tab2, tab3 = st.tabs(["Data", "Statistik", "Tentang"])
    with tab1:
        st.dataframe(df.head(10), use_container_width=True)
    with tab2:
        st.write(df.describe(include="all").transpose())
    with tab3:
        st.write("Aplikasi ini menggabungkan latihan dasar Streamlit dengan dataset penyakit jantung kelompok.")
    with st.expander("Buka penjelasan dataset"):
        st.write("Setiap baris mewakili satu catatan observasi. Kolom-kolom numerik berisi atribut pasien dan `target` merupakan label kelas pada dataset.")
    with st.container(border=True):
        st.write("Contoh st.container(): beberapa komponen dikelompokkan dalam satu wadah.")
        st.progress(0.75, text="Contoh progress tampilan")
    placeholder = st.empty()
    placeholder.info("Contoh st.empty(): placeholder dapat diisi atau diganti.")
    if st.button("Ganti isi placeholder"):
        placeholder.success("Isi placeholder berhasil diganti!")

st.sidebar.divider()
st.sidebar.caption("Materi: Modul Implementasi Algoritma Machine Learning Berbasis Web dengan Streamlit — Bab 1 & 2")
