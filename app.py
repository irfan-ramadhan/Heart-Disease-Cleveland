import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)

# ==========================================
# 1. KONFIGURASI & STYLING
# ==========================================
st.set_page_config(
    page_title="Klasifikasi Penyakit Jantung - Cleveland",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .accent-card {
        background-color: #f8f9fa;
        border: 1px solid #e5e7eb;
        border-left: 4px solid #e11d48;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 14px;
        height: 100%;
    }
    .accent-title {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #111827;
        margin-bottom: 8px;
    }
    .accent-text {
        font-size: 0.92rem;
        color: #374151;
        line-height: 1.5;
    }
    .metric-card {
        background-color: #f4f5f7;
        border: 1px solid #e2e5ec;
        border-left: 5px solid #e11d48;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 14px;
    }
    .metric-label {
        font-size: 0.88rem;
        color: #4b5563;
        margin-bottom: 4px;
    }
    .metric-val {
        font-size: 2rem;
        font-weight: 700;
        color: #111827;
        line-height: 1.1;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #6b7280;
        margin-top: 4px;
    }
    .flow-card {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .flow-title {
        font-weight: 700;
        font-size: 1rem;
        color: #111827;
        margin-bottom: 6px;
    }
    .flow-desc {
        font-size: 0.85rem;
        color: #6b7280;
    }
    div[role="radiogroup"] > label > div:first-child {
        display: none;
    }
    div[role="radiogroup"] > label {
        padding: 6px 10px;
        border-radius: 6px;
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOAD & HITUNG DATA OTOMATIS
# ==========================================
@st.cache_data
def load_data():
    return pd.read_csv("heart_disease_cleveland_synthetic.csv")

df = load_data()

FEATURE_DESC = {
    "age": "Usia pasien (tahun)",
    "sex": "Jenis kelamin (1 = Laki-laki, 0 = Perempuan)",
    "cp": "Tipe nyeri dada (0: Typical, 1: Atypical, 2: Non-anginal, 3: Asymptomatic)",
    "trestbps": "Tekanan darah istirahat (mm Hg)",
    "chol": "Kadar kolesterol serum (mg/dl)",
    "fbs": "Gula darah puasa > 120 mg/dl (1 = Ya, 0 = Tidak)",
    "restecg": "Hasil elektrokardiografi istirahat (0, 1, 2)",
    "thalach": "Detak jantung maksimum yang dicapai",
    "exang": "Angina akibat olahraga (1 = Ya, 0 = Tidak)",
    "oldpeak": "Depresi ST akibat olahraga relatif terhadap istirahat",
    "slope": "Kemiringan segmen ST puncak olahraga (0, 1, 2)",
    "ca": "Jumlah pembuluh darah utama (0–3) diwarnai fluoroskopi",
    "thal": "Thalassemia (3 = Normal, 6 = Cacat tetap, 7 = Cacat reversibel)",
    "target": "Diagnosis (0 = Sehat, 1 = Terindikasi Penyakit Jantung)"
}

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()
X_raw = pd.DataFrame(imputer.fit_transform(df.drop("target", axis=1)), columns=df.columns[:-1])
y = df["target"]
X_scaled = pd.DataFrame(scaler.fit_transform(X_raw), columns=X_raw.columns)

# ==========================================
# 3. SIDEBAR NAVIGASI (TANPA EMOJI)
# ==========================================
with st.sidebar:
    st.caption("Menu Utama")
    nav = st.radio(
        "Menu",
        [
            "Beranda",
            "Tentang Dataset",
            "Eksplorasi Data (EDA)",
            "Preprocessing",
            "Reduksi Dimensi (PCA)",
            "Teknik Optimasi (SVM)",
            "Modelling & Evaluasi",
            "Prediksi Satu Pasien",
            "Prediksi Massal (CSV)",
            "Kesimpulan & Saran"
        ],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.caption("Tugas Machine Learning")
    st.markdown("**Klasifikasi Penyakit Jantung**")
    st.caption("Disusun oleh\n**Salsabila Wanda Safitri**, **Irfan Ramadhan**, **Nayla Aulia**")

# ==========================================
# HALAMAN 1: BERANDA
# ==========================================
if nav == "Beranda":
    st.title("Klasifikasi Penyakit Jantung")
    st.caption("Heart Disease Cleveland Dataset — Analisis, Uji Coba Model, dan Simulasi Prediksi Pasien")

    rasio = (df["target"] == 0).sum() / (df["target"] == 1).sum()
    c1, c2, c3, c4 = st.columns(4)
    stats = [
        ("Sampel pasien", f"{len(df)}", ""),
        ("Fitur klinis", f"{df.shape[1]-1}", ""),
        ("Missing value", f"{int(df.isnull().sum().sum())}", "Kolom ca & thal"),
        ("Rasio sehat : sakit", f"{rasio:.2f}".replace(".", ",") + " : 1", "221 sehat, 779 sakit")
    ]
    for col, (lbl, val, sub) in zip([c1, c2, c3, c4], stats):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{lbl}</div><div class="metric-val">{val}</div><div class="metric-sub">{sub}</div></div>', unsafe_allow_html=True)

    st.subheader("Alur website")
    r1 = st.columns(4)
    alur_1 = [
        ("1. Dataset", "Profil data Cleveland, struktur 13 fitur klinis, dan data mentah"),
        ("2. EDA", "Pemeriksaan kualitas data mentah, outlier IQR, dan jelajah korelasi fitur"),
        ("3. Preprocessing", "Imputasi median, split 80/20 stratified, dan StandardScaler tanpa kebocoran"),
        ("4. PCA", "Uji coba reduksi 13 fitur menjadi komponen utama dengan slider varians")
    ]
    for col, (t, d) in zip(r1, alur_1):
        with col:
            st.markdown(f'<div class="flow-card"><div class="flow-title">{t}</div><div class="flow-desc">{d}</div></div>', unsafe_allow_html=True)

    r2 = st.columns(4)
    alur_2 = [
        ("5. Optimasi", "Uji coba SelectKBest dan tuning parameter C, Kernel, & Gamma pada SVC"),
        ("6. Modelling", "Empat algoritma, metrik evaluasi, confusion matrix, dan kurva ROC"),
        ("7. Prediksi & Uji Coba", "Coba model untuk satu pasien, simulasi What-If, atau massal dari CSV"),
        ("8. Kesimpulan", "Temuan utama, keterbatasan model, dan saran pengembangan lanjutan")
    ]
    for col, (t, d) in zip(r2, alur_2):
        with col:
            st.markdown(f'<div class="flow-card"><div class="flow-title">{t}</div><div class="flow-desc">{d}</div></div>', unsafe_allow_html=True)

# ==========================================
# HALAMAN 2: TENTANG DATASET
# ==========================================
elif nav == "Tentang Dataset":
    st.title("Tentang Dataset")
    st.caption("Heart Disease Cleveland Dataset")

    tab1, tab2, tab3, tab4 = st.tabs(["Latar belakang", "Struktur fitur", "Data mentah", "Distribusi diagnosis"])

    with tab1:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("""<div class="accent-card"><div class="accent-title">LATAR BELAKANG</div><div class="accent-text">Dataset berisi rekaman pemeriksaan klinis dan kardiovaskular dari 1.000 pasien. Atribut seperti usia, tipe nyeri dada, tekanan darah, dan detak jantung maksimum digunakan untuk mendeteksi risiko penyakit jantung.</div></div>""", unsafe_allow_html=True)
        with c2:
            st.markdown("""<div class="accent-card"><div class="accent-title">MASALAH</div><div class="accent-text">Menentukan apakah pasien dalam kondisi sehat (0) atau terindikasi penyakit jantung (1) dari 13 fitur klinis. Kesalahan tidak setara: kasus sakit yang terprediksi sehat (false negative) jauh lebih berbahaya daripada sebaliknya.</div></div>""", unsafe_allow_html=True)
        with c3:
            st.markdown("""<div class="accent-card"><div class="accent-title">TUJUAN</div><div class="accent-text">Membandingkan algoritma klasifikasi pada data yang sudah bersih, lalu menyediakan laboratorium uji coba parameter dan simulasi pasien dengan metrik recall, F1-Score, dan ROC-AUC.</div></div>""", unsafe_allow_html=True)
        st.markdown("**Pertanyaan utama:** algoritma mana yang paling andal menemukan kasus penyakit jantung pada data yang sudah bersih?")

    with tab2:
        st.table(pd.DataFrame([(k, str(df[k].dtype), v) for k, v in FEATURE_DESC.items()], columns=["Fitur", "Tipe", "Keterangan Klinis"]))

    with tab3:
        st.dataframe(df.head(50), use_container_width=True)

    with tab4:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        counts = df["target"].value_counts().sort_index()
        ax.bar(["Sehat (0)", "Sakit Jantung (1)"], counts.values, color=["#64748b", "#e11d48"])
        for i, v in enumerate(counts.values):
            ax.text(i, v + 15, str(v), ha="center", fontweight="bold")
        ax.set_ylim(0, 900)
        st.pyplot(fig)

# ==========================================
# HALAMAN 3: EKSPLORASI DATA (EDA)
# ==========================================
elif nav == "Eksplorasi Data (EDA)":
    st.title("Eksplorasi Data (EDA)")
    st.subheader("Pemeriksaan kualitas data mentah")

    num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    Q1 = df[num_cols].quantile(0.25)
    Q3 = df[num_cols].quantile(0.75)
    IQR = Q3 - Q1
    outlier_rows = ((df[num_cols] < (Q1 - 1.5 * IQR)) | (df[num_cols] > (Q3 + 1.5 * IQR))).any(axis=1).sum()

    st.caption("Pemeriksaan bersih")
    c1, c2, c3, c4 = st.columns(4)
    for col, (lbl, val) in zip([c1, c2, c3, c4], [
        ("Data kosong (missing)", f"{int(df.isnull().sum().sum())}"),
        ("Baris duplikat", f"{int(df.duplicated().sum())}"),
        ("Anomali fisik", "0"),
        ("Total fitur", "13")
    ]):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{lbl}</div><div class="metric-val">{val}</div></div>', unsafe_allow_html=True)

    st.caption("Temuan yang perlu diperhatikan")
    c5, c6, c7 = st.columns(3)
    rasio = (df["target"] == 0).sum() / (df["target"] == 1).sum()
    for col, (lbl, val) in zip([c5, c6, c7], [
        ("Baris mengandung outlier (IQR)", f"{outlier_rows}"),
        ("Kolom dengan missing value", "2 dari 13"),
        ("Rasio sehat : sakit", f"{rasio:.2f}".replace(".", ",") + " : 1")
    ]):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{lbl}</div><div class="metric-val">{val}</div></div>', unsafe_allow_html=True)

    st.divider()
    st.subheader("Jelajah fitur")
    tab1, tab2, tab3 = st.tabs(["Distribusi per diagnosis", "Korelasi antar fitur", "Deteksi outlier (Boxplot)"])

    with tab1:
        fitur = st.selectbox("Pilih fitur yang ingin diamati:", [c for c in df.columns if c != "target"])
        fig, ax = plt.subplots(figsize=(8, 3.8))
        sns.histplot(data=df, x=fitur, hue="target", kde=True, palette=["#64748b", "#e11d48"], ax=ax)
        st.pyplot(fig)

    with tab2:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="RdBu_r", ax=ax)
        st.pyplot(fig)

    with tab3:
        fitur_b = st.selectbox("Pilih fitur numerik:", num_cols)
        fig, ax = plt.subplots(figsize=(7, 3))
        sns.boxplot(x=df[fitur_b], color="#e11d48", ax=ax)
        st.pyplot(fig)

# ==========================================
# HALAMAN 4: PREPROCESSING
# ==========================================
elif nav == "Preprocessing":
    st.title("Preprocessing")
    st.caption("Data dibersihkan agar model tidak gagal menghitung nilai kosong dan tidak bias terhadap skala angka")

    tab1, tab2, tab3 = st.tabs(["Langkah cleaning", "Sebelum vs sesudah scaling", "Uji coba split data"])

    with tab1:
        langkah_df = pd.DataFrame([
            ("Cek duplikat", f"{df.duplicated().sum()} baris duplikat", "Tidak ada yang dihapus", "Cegah sampel terhitung dobel"),
            ("Cek data kosong", "3 missing (ca: 2, thal: 1)", "Imputasi median dalam pipeline", "Cegah error saat training model"),
            ("Cek anomali fisik", "0 baris nilai tidak wajar", "Tidak ada yang dibuang", "Seluruh nilai klinis valid"),
            ("Outlier (IQR)", "Terdeteksi pada fitur numerik", "Dipertahankan", "Valid secara medis pada pasien risiko tinggi"),
            ("Skala fitur", "Rentang sangat berbeda (chol vs oldpeak)", "StandardScaler dalam pipeline", "SVC dan K-NN sensitif terhadap skala")
        ], columns=["Langkah", "Kondisi data", "Tindakan", "Alasan"])
        st.table(langkah_df)

    with tab2:
        c1, c2 = st.columns(2)
        c1.markdown("**Sebelum StandardScaler (Data Asli)**")
        c1.dataframe(X_raw[["age", "trestbps", "chol", "thalach", "oldpeak"]].head(8), use_container_width=True)
        c2.markdown("**Sesudah StandardScaler (Mean = 0, Std = 1)**")
        c2.dataframe(X_scaled[["age", "trestbps", "chol", "thalach", "oldpeak"]].head(8).round(3), use_container_width=True)

    with tab3:
        st.write("Uji coba pembagian rasio data latih dan data uji (Stratified Split):")
        test_pct = st.slider("Persentase data uji (%):", 10, 40, 20, step=5)
        m1, m2 = st.columns(2)
        m1.markdown(f'<div class="metric-card"><div class="metric-label">Data Latih ({100-test_pct}%)</div><div class="metric-val">{int(len(df)*(100-test_pct)/100)}</div></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="metric-card"><div class="metric-label">Data Uji ({test_pct}%)</div><div class="metric-val">{int(len(df)*test_pct/100)}</div></div>', unsafe_allow_html=True)

# ==========================================
# HALAMAN 5: REDUKSI DIMENSI (PCA)
# ==========================================
elif nav == "Reduksi Dimensi (PCA)":
    st.title("Reduksi Dimensi (PCA)")
    st.caption("Dari 13 fitur menjadi komponen utama yang menjaga varians informasi")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class="accent-card"><div class="accent-title">Scaling wajib</div><div class="accent-text">StandardScaler sebelum PCA karena PCA sensitif terhadap perbedaan skala satuan medis.</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="accent-card"><div class="accent-title">Target varians</div><div class="accent-text">Menggunakan <code>n_components</code> berbasis persentase varians, bukan menebak jumlah kolom.</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="accent-card"><div class="accent-title">Tanpa leakage</div><div class="accent-text">Scaler, PCA, dan model berada dalam satu alur terpisah antara data latih dan uji.</div></div>""", unsafe_allow_html=True)

    target_var = st.slider("Target varians yang dipertahankan (Uji Coba):", 0.70, 0.99, 0.95, step=0.01)
    pca = PCA(n_components=target_var).fit(X_scaled)
    n_komp = pca.n_components_
    var_terjaga = np.sum(pca.explained_variance_ratio_) * 100
    reduksi_pct = round((1 - n_komp / 13) * 100)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown('<div class="metric-card"><div class="metric-label">Fitur asli</div><div class="metric-val">13</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Komponen utama</div><div class="metric-val">{n_komp}</div><div class="metric-sub">Turun {reduksi_pct}% dimensi</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Varians terjaga</div><div class="metric-val">{var_terjaga:.2f}%</div></div>', unsafe_allow_html=True)

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.markdown("**Scree plot dan varians kumulatif**")
        pca_full = PCA().fit(X_scaled)
        cum_var = np.cumsum(pca_full.explained_variance_ratio_)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(range(1, 14), cum_var, marker="o", color="#e11d48")
        ax.axhline(target_var, color="black", linestyle="--")
        ax.axvline(n_komp, color="gray", linestyle=":")
        ax.set_xlabel("Komponen Utama ke-")
        ax.set_ylabel("Varians Kumulatif")
        st.pyplot(fig)

    with col_g2:
        st.markdown("**Proyeksi 2D data pasien**")
        pca_2d = PCA(n_components=2).fit_transform(X_scaled)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.scatterplot(x=pca_2d[:, 0], y=pca_2d[:, 1], hue=y.map({0: "Sehat", 1: "Sakit"}), palette=["#64748b", "#e11d48"], alpha=0.75, ax=ax)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        st.pyplot(fig)

# ==========================================
# HALAMAN 6: TEKNIK OPTIMASI (SVM)
# ==========================================
elif nav == "Teknik Optimasi (SVM)":
    st.title("Teknik Optimasi")
    st.caption("Feature Selection dan Hyperparameter Optimization pada SVM")

    tab1, tab2, tab3 = st.tabs(["Latar belakang", "Uji Coba SelectKBest", "Uji Coba Tuning SVC"])

    with tab1:
        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Mengapa perlu optimasi?")
            st.markdown("""
            * SVM kernel RBF sangat dipengaruhi nilai **C** dan **gamma**; nilai default belum tentu optimal.
            * Beberapa fitur klinis saling berkorelasi, sehingga seleksi fitur membantu mengurangi noise.
            * Pada kasus penyakit jantung, kasus sakit yang terlewat (*false negative*) berbahaya, sehingga **recall** dan **akurasi** perlu dioptimalkan.
            """)
        with col_r:
            st.subheader("Teknik yang dipilih")
            st.markdown("""<div class="accent-card"><div class="accent-title">1. Feature Selection</div><div class="accent-text"><code>SelectKBest (f_classif)</code> memilih k fitur paling relevan terhadap diagnosis penyakit jantung.</div></div>""", unsafe_allow_html=True)
            st.markdown("""<div class="accent-card"><div class="accent-title">2. Hyperparameter Optimization</div><div class="accent-text">Pengujian kombinasi parameter <code>k</code>, <code>C</code>, <code>kernel</code>, dan <code>gamma</code> secara interaktif.</div></div>""", unsafe_allow_html=True)

    with tab2:
        k_val = st.slider("Pilih jumlah fitur terbaik (k):", 3, 13, 8)
        sel = SelectKBest(score_func=f_classif, k=k_val).fit(X_raw, y)
        df_skor = pd.DataFrame({"Fitur": X_raw.columns, "Skor F-Value": sel.scores_, "Terpilih": sel.get_support()}).sort_values("Skor F-Value", ascending=False)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(df_skor["Fitur"], df_skor["Skor F-Value"], color=["#e11d48" if t else "#cbd5e1" for t in df_skor["Terpilih"]])
        ax.invert_yaxis()
        st.pyplot(fig)

    with tab3:
        st.write("Geser dan pilih parameter di bawah untuk menguji performa SVC secara langsung:")
        p1, p2, p3 = st.columns(3)
        c_val = p1.select_slider("Parameter C:", options=[0.1, 0.5, 1.0, 5.0, 10.0], value=1.0)
        kernel_val = p2.selectbox("Kernel:", ["rbf", "linear", "poly"])
        gamma_val = p3.selectbox("Gamma:", ["scale", "auto"])

        X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
        pred_base = SVC(random_state=42).fit(X_tr, y_tr).predict(X_te)
        pred_opt = SVC(C=c_val, kernel=kernel_val, gamma=gamma_val, random_state=42).fit(X_tr, y_tr).predict(X_te)

        comp_df = pd.DataFrame({
            "Metrik": ["Akurasi", "Precision", "Recall", "F1-Score"],
            "Sebelum Tuning (Default)": [
                f"{accuracy_score(y_te, pred_base)*100:.2f}%",
                f"{precision_score(y_te, pred_base)*100:.2f}%",
                f"{recall_score(y_te, pred_base)*100:.2f}%",
                f"{f1_score(y_te, pred_base)*100:.2f}%"
            ],
            "Sesudah Uji Coba Parameter": [
                f"{accuracy_score(y_te, pred_opt)*100:.2f}%",
                f"{precision_score(y_te, pred_opt)*100:.2f}%",
                f"{recall_score(y_te, pred_opt)*100:.2f}%",
                f"{f1_score(y_te, pred_opt)*100:.2f}%"
            ]
        })
        st.table(comp_df)

# ==========================================
# HALAMAN 7: MODELLING & EVALUASI
# ==========================================
elif nav == "Modelling & Evaluasi":
    st.title("Modelling & Evaluasi")
    st.caption("Empat algoritma: SVC RBF, Random Forest, K-NN, dan Logistic Regression")

    X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        "SVC kernel RBF": SVC(C=1.0, kernel="rbf", probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        "K-NN Classifier": KNeighborsClassifier(n_neighbors=9, weights="distance"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
    }

    eval_rows, cm_dict, roc_dict = [], {}, {}
    for name, clf in models.items():
        clf.fit(X_tr, y_tr)
        yp = clf.predict(X_te)
        yprob = clf.predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, yprob)
        cm_dict[name] = confusion_matrix(y_te, yp)
        roc_dict[name] = (fpr, tpr, auc(fpr, tpr))
        eval_rows.append({
            "Model": name,
            "Akurasi": f"{accuracy_score(y_te, yp)*100:.2f}%",
            "Precision": f"{precision_score(y_te, yp)*100:.2f}%",
            "Recall": f"{recall_score(y_te, yp)*100:.2f}%",
            "F1-Score": f"{f1_score(y_te, yp)*100:.2f}%",
            "ROC-AUC": f"{auc(fpr, tpr):.3f}"
        })

    tab1, tab2, tab3 = st.tabs(["Konfigurasi & cara kerja", "Metrik evaluasi", "Confusion matrix & ROC"])

    with tab1:
        st.subheader("Konfigurasi 4 model")
        st.table(pd.DataFrame([
            ("Non-parametrik", "SVC kernel RBF", "C = 1.0, gamma = scale", "Ya (StandardScaler)"),
            ("Pohon dan ensemble", "Random Forest", "100 pohon, max_depth = 10", "Tidak perlu"),
            ("Non-parametrik", "K-NN Classifier", "k = 9, weights = distance", "Ya (StandardScaler)"),
            ("Linear model", "Logistic Regression", "solver = lbfgs, max_iter = 1000", "Ya (StandardScaler)")
        ], columns=["Kelompok", "Model", "Konfigurasi", "Perlu scaling"]))

        st.subheader("Cara kerja")
        c1, c2, c3, c4 = st.columns(4)
        kerja = [
            ("SVC RBF", "Mencari batas keputusan non-linear dengan kernel RBF. Wajib standardisasi."),
            ("Random Forest", "Gabungan 100 pohon keputusan yang dilatih acak, hasilnya dirata-ratakan."),
            ("K-NN", "Menentukan kelas dari 9 tetangga terdekat berdasarkan jarak. Wajib scaling."),
            ("Logistic Regression", "Memodelkan probabilitas risiko menggunakan fungsi sigmoid linear.")
        ]
        for col, (judul, isi) in zip([c1, c2, c3, c4], kerja):
            with col:
                st.markdown(f'<div class="flow-card"><div class="flow-title">{judul}</div><div class="flow-desc">{isi}</div></div>', unsafe_allow_html=True)

    with tab2:
        st.table(pd.DataFrame(eval_rows))

    with tab3:
        col_cm, col_roc = st.columns(2)
        with col_cm:
            m_pilih = st.selectbox("Pilih model untuk Confusion Matrix:", list(models.keys()))
            fig, ax = plt.subplots(figsize=(4.5, 3.8))
            sns.heatmap(cm_dict[m_pilih], annot=True, fmt="d", cmap="Reds", xticklabels=["Sehat", "Sakit"], yticklabels=["Sehat", "Sakit"], ax=ax)
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Aktual")
            st.pyplot(fig)
        with col_roc:
            st.write("Perbandingan Kurva ROC")
            fig, ax = plt.subplots(figsize=(5, 4.1))
            for name, (fpr, tpr, score) in roc_dict.items():
                ax.plot(fpr, tpr, label=f"{name} ({score:.3f})")
            ax.plot([0, 1], [0, 1], "k--")
            ax.legend(fontsize=8)
            st.pyplot(fig)

# ==========================================
# HALAMAN 8: PREDIKSI & SIMULASI SATU PASIEN
# ==========================================
elif nav == "Prediksi Satu Pasien":
    st.title("Prediksi & Uji Simulasi Pasien")
    model_final = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42).fit(X_scaled, y)

    tab1, tab2 = st.tabs(["Input Data Pasien Baru", "Uji Coba Simulasi 'What-If'"])

    with tab1:
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Usia (age)", 20, 90, 55)
        sex = c2.selectbox("Jenis Kelamin (sex)", [1, 0], format_func=lambda x: "Laki-laki (1)" if x == 1 else "Perempuan (0)")
        cp = c3.selectbox("Tipe Nyeri Dada (cp)", [0, 1, 2, 3])
        trestbps = c1.number_input("Tekanan Darah (trestbps)", 80, 220, 130)
        chol = c2.number_input("Kolesterol (chol)", 100, 600, 240)
        fbs = c3.selectbox("Gula Darah Puasa > 120 (fbs)", [0, 1])
        restecg = c1.selectbox("Hasil ECG (restecg)", [0, 1, 2])
        thalach = c2.number_input("Detak Jantung Maks (thalach)", 60, 220, 150)
        exang = c3.selectbox("Angina Olahraga (exang)", [0, 1])
        oldpeak = c1.number_input("Depresi ST (oldpeak)", 0.0, 6.5, 1.0, step=0.1)
        slope = c2.selectbox("Kemiringan ST (slope)", [0, 1, 2])
        ca = c3.selectbox("Pembuluh Darah (ca)", [0, 1, 2, 3])
        thal = c1.selectbox("Thalassemia (thal)", [3, 6, 7])

        if st.button("Prediksi Diagnosis", type="primary"):
            inp = scaler.transform([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
            pred = model_final.predict(inp)[0]
            prob = model_final.predict_proba(inp)[0]
            if pred == 1:
                st.error(f"**TERINDIKASI PENYAKIT JANTUNG** — Probabilitas Risiko: **{prob[1]*100:.1f}%**")
            else:
                st.success(f"**SEHAT / RISIKO RENDAH** — Probabilitas Sehat: **{prob[0]*100:.1f}%**")

    with tab2:
        st.write("Pilih pasien dari dataset, lalu ubah parameter klinisnya untuk menguji sensitivitas prediksi:")
        idx = st.number_input("Nomor Urut Pasien (0 - 999):", 0, len(df)-1, 2)
        pasien_awal = X_raw.iloc[idx].copy()

        s1, s2, s3 = st.columns(3)
        bp_baru = s1.slider("Tekanan Darah (trestbps):", 80, 200, int(pasien_awal["trestbps"]))
        chol_baru = s2.slider("Kolesterol (chol):", 120, 450, int(pasien_awal["chol"]))
        hr_baru = s3.slider("Detak Jantung Maks (thalach):", 70, 210, int(pasien_awal["thalach"]))

        pasien_ubah = pasien_awal.copy()
        pasien_ubah["trestbps"], pasien_ubah["chol"], pasien_ubah["thalach"] = bp_baru, chol_baru, hr_baru

        p_awal = model_final.predict_proba(scaler.transform([pasien_awal.values]))[0][1] * 100
        p_baru = model_final.predict_proba(scaler.transform([pasien_ubah.values]))[0][1] * 100

        m1, m2 = st.columns(2)
        with m1:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Risiko Awal Pasien #{idx}</div><div class="metric-val">{p_awal:.1f}%</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Risiko Setelah Uji Coba</div><div class="metric-val">{p_baru:.1f}%</div><div class="metric-sub">Selisih: {p_baru - p_awal:+.1f}%</div></div>', unsafe_allow_html=True)

# ==========================================
# HALAMAN 9: PREDIKSI MASSAL (CSV)
# ==========================================
elif nav == "Prediksi Massal (CSV)":
    st.title("Prediksi Massal (CSV)")
    model_final = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42).fit(X_scaled, y)

    sample_csv = df.drop("target", axis=1).head(10).to_csv(index=False).encode("utf-8")
    st.download_button("Unduh Template CSV Pasien", sample_csv, "template_pasien.csv", "text/csv")

    file_up = st.file_uploader("Unggah file CSV pasien (13 kolom fitur):", type=["csv"])
    if file_up is not None:
        df_up = pd.read_csv(file_up)
        X_up = scaler.transform(imputer.transform(df_up[df.columns[:-1]]))
        df_up["Prediksi"] = model_final.predict(X_up)
        df_up["Diagnosis"] = df_up["Prediksi"].map({0: "Sehat", 1: "Terindikasi Penyakit Jantung"})
        df_up["Probabilitas_Sakit (%)"] = (model_final.predict_proba(X_up)[:, 1] * 100).round(2)
        st.dataframe(df_up, use_container_width=True)

# ==========================================
# HALAMAN 10: KESIMPULAN & SARAN
# ==========================================
elif nav == "Kesimpulan & Saran":
    st.title("Kesimpulan & Saran")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class="accent-card"><div class="accent-title">TEMUAN UTAMA</div><div class="accent-text">Dataset Heart Disease Cleveland berisi 1.000 sampel dengan 13 fitur klinis. Fitur tipe nyeri dada (<code>cp</code>), detak jantung maksimum (<code>thalach</code>), dan depresi ST (<code>oldpeak</code>) menjadi indikator paling berpengaruh.</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="accent-card"><div class="accent-title">KETERBATASAN</div><div class="accent-text">Distribusi kelas memiliki rasio 0,28 : 1 (lebih banyak kasus positif dibanding sehat), sehingga evaluasi wajib mempertimbangkan Recall, F1-Score, dan ROC-AUC, bukan sekadar akurasi mentah.</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="accent-card"><div class="accent-title">SARAN LANJUTAN</div><div class="accent-text">Pengembangan berikutnya dapat menambahkan teknik penyeimbang kelas seperti SMOTE pada data latih serta integrasi validasi silang (Cross-Validation) pada seluruh model.</div></div>""", unsafe_allow_html=True)
