"""
Website Prediksi Keselamatan Penumpang Titanic (Streamlit) - Tugas Machine Learning.
Satu file, banyak halaman (st.navigation + st.Page berbasis fungsi).
Jalankan:  streamlit run app.py      lalu buka  http://localhost:8501
"""
import warnings

warnings.filterwarnings("ignore")

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample

st.set_page_config(page_title="Prediksi Keselamatan Titanic", page_icon=":ship:", layout="wide")

# ======================= TEMA WARNA (CSS + komponen HTML) =======================
from string import Template
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

NAVY, BIRU, TOSCA = "#0B3C5D", "#1D6FA5", "#17A2B8"
HIJAU, MERAH, EMAS, UNGU = "#2E9E6B", "#E4572E", "#F4B942", "#7B5EA7"
PALET = [BIRU, MERAH, HIJAU, EMAS, UNGU, TOSCA, NAVY]
WARNA_KONDISI = {"Selamat": HIJAU, "Tidak Selamat": MERAH}      # dipakai di semua grafik
CMAP_DIV = LinearSegmentedColormap.from_list("div_titanic", [MERAH, "#FFFFFF", BIRU])
CMAP_SEQ = LinearSegmentedColormap.from_list("seq_titanic", ["#FFFFFF", TOSCA, NAVY])

CSS = Template("""
<style>
:root{--navy:$navy;--biru:$biru;--tosca:$tosca;--hijau:$hijau;--merah:$merah;--emas:$emas;--ungu:$ungu;}
.stApp{background:linear-gradient(180deg,#F4F8FC 0%,#EAF2FA 100%);}
[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:2rem;max-width:1250px;}
h1,h2,h3{color:var(--navy)!important;}
h2,h3{border-left:5px solid var(--tosca);padding-left:.6rem;}
.stMarkdown p,.stMarkdown li{color:#22364A;}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#DCEBF8 0%,#EFE9FA 100%);border-right:1px solid #D2E1EF;}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{color:var(--navy)!important;}
[data-testid="stSidebarNavLink"],[data-testid="stSidebarNav"] a{border-radius:10px;margin:2px 0;}
[data-testid="stSidebarNavLink"][aria-current="page"],[data-testid="stSidebarNav"] a[aria-current="page"]{
  background:linear-gradient(90deg,var(--biru),var(--tosca));box-shadow:0 3px 10px rgba(29,111,165,.35);}
[data-testid="stSidebarNavLink"][aria-current="page"] *,[data-testid="stSidebarNav"] a[aria-current="page"] *{color:#fff!important;}
.brand{background:linear-gradient(120deg,var(--navy),var(--biru));color:#fff;border-radius:12px;padding:10px 14px;
  font-weight:800;letter-spacing:.3px;margin:4px 0 10px 0;box-shadow:0 4px 12px rgba(11,60,93,.25);}

/* ---------- kartu metrik ---------- */
[data-testid="stMetric"]{background:#fff;border:1px solid #DCE7F2;border-left:6px solid var(--biru);border-radius:14px;
  padding:14px 16px;box-shadow:0 4px 14px rgba(11,60,93,.08);}
[data-testid="stMetricLabel"]{color:#5B7085;font-weight:600;}
[data-testid="stMetricValue"]{color:var(--navy);font-weight:800;}
[data-testid="column"]:nth-of-type(2) [data-testid="stMetric"]{border-left-color:var(--hijau);}
[data-testid="column"]:nth-of-type(3) [data-testid="stMetric"]{border-left-color:var(--emas);}
[data-testid="column"]:nth-of-type(4) [data-testid="stMetric"]{border-left-color:var(--ungu);}
[data-testid="stColumn"]:nth-of-type(2) [data-testid="stMetric"]{border-left-color:var(--hijau);}
[data-testid="stColumn"]:nth-of-type(3) [data-testid="stMetric"]{border-left-color:var(--emas);}
[data-testid="stColumn"]:nth-of-type(4) [data-testid="stMetric"]{border-left-color:var(--ungu);}

/* ---------- tab ---------- */
.stTabs [data-baseweb="tab-list"]{gap:6px;border-bottom:2px solid #D5E3F0;}
.stTabs [data-baseweb="tab"]{background:#fff;border-radius:10px 10px 0 0;padding:8px 16px;}
.stTabs [data-baseweb="tab"] p{font-weight:600;color:#47607A;}
.stTabs [aria-selected="true"]{background:linear-gradient(90deg,var(--biru),var(--tosca))!important;}
.stTabs [aria-selected="true"] p{color:#fff!important;}
.stTabs [data-baseweb="tab-highlight"]{background:transparent!important;}

/* ---------- tombol, expander, tabel, alert ---------- */
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{
  background:linear-gradient(90deg,var(--biru),var(--tosca));color:#fff;border:none;border-radius:10px;font-weight:700;}
.stButton>button p,.stDownloadButton>button p,[data-testid="stFormSubmitButton"]>button p{color:#fff!important;}
.stButton>button:hover,.stDownloadButton>button:hover{filter:brightness(1.08);box-shadow:0 4px 12px rgba(29,111,165,.35);}
[data-testid="stExpander"]{background:#fff;border:1px solid #D5E3F0;border-radius:12px;}
[data-testid="stDataFrame"]{border:1px solid #D5E3F0;border-radius:10px;overflow:hidden;}
[data-testid="stAlert"]{border-radius:12px;}
.stProgress div[role="progressbar"] > div{background:linear-gradient(90deg,var(--biru),var(--tosca))!important;}

/* ---------- komponen HTML buatan sendiri ---------- */
.hero{background:linear-gradient(120deg,var(--navy) 0%,var(--biru) 55%,var(--tosca) 100%);border-radius:18px;
  padding:26px 30px;margin-bottom:18px;box-shadow:0 8px 24px rgba(11,60,93,.25);position:relative;overflow:hidden;}
.hero:after{content:"";position:absolute;right:-50px;top:-50px;width:230px;height:230px;border-radius:50%;background:rgba(255,255,255,.09);}
.hero-t{color:#fff;font-size:2rem;font-weight:800;line-height:1.2;}
.hero-s{color:#DDF2FA;font-size:1.02rem;margin-top:6px;}
.chip{display:inline-block;background:rgba(255,255,255,.18);color:#fff;border-radius:20px;padding:3px 12px;
  font-size:.78rem;font-weight:600;margin:10px 6px 0 0;}
.kotak{border-radius:12px;padding:12px 18px;margin:.6rem 0;border-left:6px solid;color:#22364A;line-height:1.55;}
.kotak .lbl{display:inline-block;font-size:.7rem;font-weight:800;letter-spacing:.9px;padding:2px 10px;border-radius:20px;
  color:#fff;margin-bottom:6px;}
.kotak.info{background:#E7F2FC;border-color:var(--biru);} .kotak.info .lbl{background:var(--biru);}
.kotak.ok{background:#E5F6ED;border-color:var(--hijau);}  .kotak.ok .lbl{background:var(--hijau);}
.kotak.warn{background:#FFF5DD;border-color:var(--emas);} .kotak.warn .lbl{background:#C98A0B;}
.kotak.bad{background:#FDEBE6;border-color:var(--merah);}  .kotak.bad .lbl{background:var(--merah);}
.kartu{background:#fff;border-radius:14px;padding:14px 18px;border-top:5px solid;box-shadow:0 4px 14px rgba(11,60,93,.09);
  min-height:112px;margin-bottom:10px;}
.kartu .jd{font-weight:800;color:var(--navy);margin-bottom:4px;}
.kartu .is{color:#4A6074;font-size:.9rem;line-height:1.45;}
</style>
""").substitute(navy=NAVY, biru=BIRU, tosca=TOSCA, hijau=HIJAU, merah=MERAH, emas=EMAS, ungu=UNGU)


def pasang_tema():
    """Suntik CSS ke halaman dan seragamkan gaya grafik Matplotlib/Seaborn."""
    st.markdown(CSS, unsafe_allow_html=True)
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "axes.prop_cycle": cycler(color=PALET), "axes.titleweight": "bold", "axes.titlecolor": NAVY,
        "axes.labelcolor": "#3B4F63", "xtick.color": "#52667A", "ytick.color": "#52667A",
        "axes.edgecolor": "#CBD8E6", "grid.color": "#E6EDF5", "axes.facecolor": "#FBFDFF", "figure.facecolor": "white"})


def hero(judul, sub="", chips=None):
    isi = "".join(f'<span class="chip">{c}</span>' for c in (chips or []))
    st.markdown(f'<div class="hero"><div class="hero-t">{judul}</div><div class="hero-s">{sub}</div>{isi}</div>',
                unsafe_allow_html=True)


def kotak(isi, jenis="info", label=None):
    """Kotak berwarna. jenis: info (biru), ok (hijau), warn (kuning), bad (merah). Isi boleh HTML (<b>...</b>)."""
    lbl = f'<span class="lbl">{label}</span><br>' if label else ""
    st.markdown(f'<div class="kotak {jenis}">{lbl}{isi}</div>', unsafe_allow_html=True)


def kartu(judul, isi, warna=BIRU):
    return f'<div class="kartu" style="border-top-color:{warna}"><div class="jd">{judul}</div><div class="is">{isi}</div></div>'


pasang_tema()

# =============== ISI DATA KELOMPOK DI SINI ===============
NAMA_KELOMPOK = "Kelompok 8"
PEMBUAT = [("Muhammad Rezza Kusuma", "241011402029"), ("Pandu Barata Yakti", "241011400459"), ("Rakhsandrina Kaysa Syalwa", "241011402290")]
DOSEN = "Farizi Ilham S.Kom., M.Kom."
KAMPUS = "Teknik Informatika, Universitas Pamulang"
# =========================================================

SEED = 42
URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
NUM = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CAT = ["Sex", "Embarked"]
FITUR = NUM + CAT
LABELS = {0: "Tidak Selamat", 1: "Selamat"}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}
MODEL_NAMES = ["Logistic Regression", "K-NN", "SVC (RBF)", "Decision Tree", "Random Forest", "HistGradientBoosting"]

KAMUS = pd.DataFrame([
    ("PassengerId", "Identitas", "ID penumpang", "Dibuang (ID unik)"),
    ("Survived", "Target", "0 = tidak selamat, 1 = selamat", "Target"),
    ("Pclass", "Fitur", "Kelas tiket (1, 2, 3)", "Dipakai"),
    ("Name", "Teks", "Nama penumpang", "Dibuang (kardinalitas tinggi)"),
    ("Sex", "Fitur", "Jenis kelamin", "Dipakai (one-hot)"),
    ("Age", "Fitur", "Usia (tahun)", "Dipakai (imputasi median)"),
    ("SibSp", "Fitur", "Jumlah saudara/pasangan di kapal", "Dipakai"),
    ("Parch", "Fitur", "Jumlah orang tua/anak di kapal", "Dipakai"),
    ("Ticket", "Teks", "Nomor tiket", "Dibuang (kardinalitas tinggi)"),
    ("Fare", "Fitur", "Tarif tiket", "Dipakai"),
    ("Cabin", "Teks", "Nomor kabin", "Dibuang (77% kosong)"),
    ("Embarked", "Fitur", "Pelabuhan keberangkatan (C, Q, S)", "Dipakai (imputasi modus, one-hot)"),
], columns=["Kolom", "Kelompok", "Keterangan", "Keputusan"])


# ============================ LOGIKA ML ============================
def make_prep():
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)])


def make_models(balanced=True):
    cw = "balanced" if balanced else None
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight=cw, random_state=SEED),
        "K-NN": KNeighborsClassifier(n_neighbors=9, weights="distance"),
        "SVC (RBF)": SVC(probability=True, class_weight=cw, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, class_weight=cw, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3,
                                                class_weight=cw, random_state=SEED, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_depth=3,
                                                               class_weight=cw, random_state=SEED),
    }


def build_pipe(name, balanced=True, pca_k=None):
    steps = [("prep", make_prep())]
    if pca_k:
        steps.append(("pca", PCA(n_components=pca_k, random_state=SEED)))
    steps.append(("clf", make_models(balanced)[name]))
    return Pipeline(steps)


def metrik(y, proba, thr=0.5):
    pred = (np.asarray(proba) >= thr).astype(int)
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y, proba), "PR-AUC": average_precision_score(y, proba)}


def iqr_table(data, cols):
    rec = []
    for c in cols:
        s = data[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n = int(((s < lo) | (s > hi)).sum())
        rec.append({"Fitur": c, "Batas bawah": round(lo, 2), "Batas atas": round(hi, 2),
                    "Pencilan": n, "Persen": round(n / len(s) * 100, 2), "Maks": s.max()})
    return pd.DataFrame(rec)


def tampil(fig):
    st.pyplot(fig)
    plt.close(fig)


# ============================ CACHE ============================
@st.cache_data
def load_data():
    try:
        d = pd.read_csv("titanic.csv")
    except FileNotFoundError:
        d = pd.read_csv(URL)
    d["Kondisi"] = d["Survived"].map(LABELS)
    return d


@st.cache_data
def get_split():
    d = load_data()
    return train_test_split(d[FITUR], d["Survived"], test_size=0.2, random_state=SEED, stratify=d["Survived"])


@st.cache_resource
def get_models():
    Xtr, Xte, ytr, yte = get_split()
    return {n: build_pipe(n).fit(Xtr, ytr) for n in MODEL_NAMES}


@st.cache_data
def get_probas():
    Xtr, Xte, ytr, yte = get_split()
    return {n: m.predict_proba(Xte)[:, 1] for n, m in get_models().items()}


@st.cache_data
def tabel_uji():
    Xtr, Xte, ytr, yte = get_split()
    rows = [{"Model": n, **metrik(yte, p)} for n, p in get_probas().items()]
    return pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)


@st.cache_data
def get_cv():
    Xtr, Xte, ytr, yte = get_split()
    rows = []
    for n in MODEL_NAMES:
        s = cross_validate(build_pipe(n), Xtr, ytr, cv=CV, scoring=SCORING, n_jobs=-1)
        for i in range(CV.get_n_splits()):
            rows.append({"Model": n, "Fold": i + 1, **{k: s[f"test_{k}"][i] for k in SCORING}})
    return pd.DataFrame(rows)


@st.cache_data
def get_oof(name):
    Xtr, Xte, ytr, yte = get_split()
    return cross_val_predict(build_pipe(name), Xtr, ytr, cv=CV, method="predict_proba")[:, 1]


@st.cache_data
def kurva_threshold(name):
    Xtr, Xte, ytr, yte = get_split()
    oof = get_oof(name)
    rows = []
    for t in np.arange(0.05, 0.951, 0.01):
        m = metrik(ytr, oof, t)
        rows.append({"Threshold": round(float(t), 2), "Precision": m["Precision"], "Recall": m["Recall"], "F1": m["F1"]})
    return pd.DataFrame(rows)


@st.cache_data
def get_pca():
    Xtr, Xte, ytr, yte = get_split()
    prep = make_prep().fit(Xtr)
    Z = prep.transform(Xtr)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    pca = PCA(random_state=SEED).fit(Z)
    load = pd.DataFrame(pca.components_, columns=names, index=[f"PC{i + 1}" for i in range(pca.n_components_)])
    return pca.explained_variance_ratio_, load, Z, ytr.values


@st.cache_data
def get_pca_bench(name):
    Xtr, Xte, ytr, yte = get_split()
    n_feat = get_pca()[1].shape[1]
    rows = []
    for k in [None] + [k for k in (2, 3, 4, 5, 6) if k < n_feat]:
        s = cross_validate(build_pipe(name, pca_k=k), Xtr, ytr, cv=CV,
                           scoring={"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"}, n_jobs=-1)
        rows.append({"Praproses": "Tanpa PCA" if k is None else f"PCA {k} komponen",
                     "Accuracy": s["test_accuracy"].mean(), "F1": s["test_f1"].mean(), "ROC-AUC": s["test_roc_auc"].mean()})
    return pd.DataFrame(rows)


@st.cache_data
def eksperimen_imbalance():
    Xtr, Xte, ytr, yte = get_split()
    out = []
    p = build_pipe("Random Forest", balanced=False).fit(Xtr, ytr)
    out.append(("Tanpa penanganan", len(ytr), metrik(yte, p.predict_proba(Xte)[:, 1])))
    p = build_pipe("Random Forest", balanced=True).fit(Xtr, ytr)
    out.append(("Class weight = balanced", len(ytr), metrik(yte, p.predict_proba(Xte)[:, 1])))
    tr = pd.concat([Xtr, ytr], axis=1)
    mayor, minor = tr[tr["Survived"] == 0], tr[tr["Survived"] == 1]
    bal = pd.concat([mayor, resample(minor, replace=True, n_samples=len(mayor), random_state=SEED)])
    bal = bal.sample(frac=1, random_state=SEED)
    p = build_pipe("Random Forest", balanced=False).fit(bal[FITUR], bal["Survived"])
    out.append(("Random oversampling", len(bal), metrik(yte, p.predict_proba(Xte)[:, 1])))
    return pd.DataFrame([{"Strategi": n, "Data latih": k, **m} for n, k, m in out])


@st.cache_resource
def model_penuh(name):
    d = load_data()
    return build_pipe(name).fit(d[FITUR], d["Survived"])


try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset gagal dimuat: {e}. Letakkan titanic.csv di folder yang sama dengan app.py.")
    st.stop()


# ============================ 1. BERANDA ============================
def page_beranda():
    best = tabel_uji().iloc[0]
    hero("🚢 Prediksi Keselamatan Penumpang Titanic", "Implementasi Machine Learning berbasis web dengan Streamlit",
         ["891 penumpang", "6 algoritma", "PCA", "Prediksi massal"])
    st.markdown(
        "Website ini memaparkan seluruh tahapan proyek **prediksi keselamatan penumpang kapal Titanic** pada dataset "
        "*Titanic: Machine Learning from Disaster*: mulai dari pengenalan data, eksplorasi, preprocessing, reduksi dimensi "
        "(PCA), perbandingan enam algoritma klasifikasi, hingga **prediksi langsung** yang bisa dicoba pengguna.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah penumpang", f"{len(df):,}")
    c2.metric("Tingkat keselamatan", f"{df['Survived'].mean() * 100:.1f}%")
    c3.metric("Model terbaik (F1)", best["Model"])
    c4.metric("ROC-AUC model terbaik", f"{best['ROC-AUC']:.3f}")

    st.divider()
    st.subheader("Dataset")
    kotak("Dataset berisi <b>891 penumpang</b> dengan 12 kolom (sumber: repositori datasciencedojo). Tugasnya adalah "
          "klasifikasi biner dengan target <b>Survived</b> (1 = selamat, 0 = tidak selamat).", "info", "DATASET")

    st.subheader("Alur pengerjaan")
    a, b, c, d = st.columns(4)
    for kol, (jd, isi), w in zip([a, b, c, d], [
        ("1. Dataset", "Karakteristik data: 891 baris, 12 kolom, klasifikasi biner."),
        ("2. EDA & Preprocessing", "Menangani data hilang, split bebas leakage, encoding, scaling, dan ketidakseimbangan kelas."),
        ("3. Reduksi PCA", "Fitur hasil preprocessing dipadatkan menjadi beberapa komponen utama lalu diuji."),
        ("4. Modelling", "Enam algoritma dibandingkan, dievaluasi, di-tuning threshold-nya, lalu dipakai untuk prediksi."),
    ], [BIRU, TOSCA, UNGU, EMAS]):
        kol.markdown(kartu(jd, isi, w), unsafe_allow_html=True)

    st.divider()
    st.subheader(f"Anggota {NAMA_KELOMPOK}")
    cols = st.columns(len(PEMBUAT))
    for kol, (nama, nim), w in zip(cols, PEMBUAT, [BIRU, HIJAU, UNGU, EMAS, TOSCA]):
        kol.markdown(kartu(nama, f"NIM {nim}", w), unsafe_allow_html=True)
    st.write(f"Dosen pengampu: **{DOSEN}**")
    st.caption(KAMPUS)

    with st.expander("Mengapa memprediksi keselamatan Titanic?"):
        st.markdown(
            "- Titanic adalah kasus klasik untuk belajar klasifikasi biner pada data tabular.\n"
            "- Datanya memuat tipe fitur campuran (numerik, ordinal, nominal) dan nilai hilang, sehingga cocok untuk melatih alur preprocessing.\n"
            "- Kelas selamat hanya ~38,4% dari data, sehingga model dinilai dengan **Recall, F1, dan ROC-AUC**, bukan akurasi saja.")


# ============================ 2. TENTANG DATASET ============================
def page_dataset():
    hero("📂 Tentang Dataset", "Sumber: Titanic - Machine Learning from Disaster (format CSV)")
    tab1, tab2, tab3, tab4 = st.tabs(["Ringkasan", "Kamus Kolom", "Lihat Data", "Kualitas Data"])

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baris", f"{df.shape[0]:,}")
        c2.metric("Kolom", df.shape[1] - 1)
        c3.metric("Penumpang selamat", f"{int(df['Survived'].sum()):,}")
        c4.metric("Rasio kelas", f"{(df['Survived'] == 0).sum() / (df['Survived'] == 1).sum():.2f} : 1")
        st.markdown(
            "- **Jenis masalah:** klasifikasi biner (supervised learning)\n"
            "- **Target:** `Survived` (1 = selamat, 0 = tidak selamat)\n"
            "- **Tujuan:** memprediksi keselamatan penumpang dari data manifes\n"
            f"- **Rasio sampel terhadap fitur:** {df.shape[0]} / {len(FITUR)} = {df.shape[0] / len(FITUR):.0f} : 1, risiko overfitting rendah\n"
            "- **Catatan:** kelas tidak seimbang ringan, jadi akurasi saja tidak cukup")
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.countplot(data=df, x="Kondisi", hue="Kondisi", order=["Tidak Selamat", "Selamat"], palette=WARNA_KONDISI, legend=False, ax=ax)
        ax.set_title("Distribusi kelas target")
        ax.set_xlabel("")
        tampil(fig)
        st.dataframe(df[["Survived"] + NUM].describe().round(2))

    with tab2:
        kamus = KAMUS.copy()
        kamus["Tipe data"] = kamus["Kolom"].map(lambda c: str(df[c].dtype))
        pilih = st.multiselect("Filter kelompok", sorted(kamus["Kelompok"].unique()), default=sorted(kamus["Kelompok"].unique()))
        st.dataframe(kamus[kamus["Kelompok"].isin(pilih)], hide_index=True)

    with tab3:
        kiri, kanan = st.columns(2)
        kelas = kiri.multiselect("Kelas tiket", [1, 2, 3], default=[1, 2, 3])
        status = kanan.radio("Status", ["Semua", "Selamat", "Tidak selamat"], horizontal=True)
        sub = df[df["Pclass"].isin(kelas)]
        if status == "Selamat":
            sub = sub[sub["Survived"] == 1]
        elif status == "Tidak selamat":
            sub = sub[sub["Survived"] == 0]
        st.write(f"Menampilkan {len(sub):,} baris")
        st.dataframe(sub.drop(columns="Kondisi").head(500))
        st.download_button("Download data terfilter (CSV)", sub.drop(columns="Kondisi").to_csv(index=False).encode("utf-8"),
                           file_name="titanic_terfilter.csv", mime="text/csv")

    with tab4:
        st.subheader("Data hilang dan duplikat")
        miss = pd.DataFrame({"Jumlah kosong": df.isna().sum(), "Persen": (df.isna().mean() * 100).round(2)})
        miss = miss[miss["Jumlah kosong"] > 0].sort_values("Jumlah kosong", ascending=False)
        c1, c2, c3 = st.columns(3)
        c1.metric("Age kosong", int(df["Age"].isna().sum()), help="Diimputasi dengan median data latih.")
        c2.metric("Cabin kosong", int(df["Cabin"].isna().sum()), help="Terlalu banyak kosong, kolom dibuang.")
        c3.metric("Baris duplikat", int(df.duplicated().sum()))
        st.dataframe(miss)
        st.subheader("Pencilan (metode IQR)")
        st.dataframe(iqr_table(df, ["Age", "Fare", "SibSp", "Parch"]), hide_index=True)
        st.subheader("Kolom yang tidak dipakai sebagai fitur")
        st.dataframe(KAMUS[KAMUS["Keputusan"].str.startswith("Dibuang")][["Kolom", "Keputusan", "Keterangan"]], hide_index=True)
        kotak("Pencilan pada <b>Fare, SibSp, dan Parch</b> adalah penumpang sah (tiket mahal, keluarga besar), "
              "bukan kesalahan data, sehingga tidak dihapus.", "warn", "CATATAN")


# ============================ 3. EDA ============================
def page_eda():
    hero("📊 Eksplorasi Data (EDA)", "Pola apa yang membedakan penumpang yang selamat dan yang tidak?")

    with st.sidebar:
        st.header("Filter EDA")
        kelas = st.multiselect("Kelas tiket", [1, 2, 3], default=[1, 2, 3])
        umin, umax = st.slider("Rentang usia", 0, 80, (0, 80))
    dff = df[df["Pclass"].isin(kelas) & (df["Age"].between(umin, umax) | df["Age"].isna())]
    if dff.empty:
        st.warning("Tidak ada data untuk filter ini. Ubah filter di sidebar.")
        st.stop()

    c1, c2, c3 = st.columns(3)
    base, rate = df["Survived"].mean() * 100, dff["Survived"].mean() * 100
    c1.metric("Penumpang terfilter", f"{len(dff):,}")
    c2.metric("Tingkat selamat terfilter", f"{rate:.1f}%", f"{rate - base:+.1f} poin vs keseluruhan")
    c3.metric("Rata-rata tarif", f"{dff['Fare'].mean():.2f}")

    t1, t2, t3, t4, t5 = st.tabs(["Distribusi Target", "Fitur Kategorikal", "Fitur Numerik", "Korelasi", "Sebaran"])
    with t1:
        cnt = dff["Kondisi"].value_counts()
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(4.5, 3.5))
            ax.pie(cnt, labels=cnt.index, autopct="%1.1f%%", startangle=90, colors=[WARNA_KONDISI[i] for i in cnt.index],
                   wedgeprops={"edgecolor": "white", "linewidth": 2}, textprops={"color": "white", "fontweight": "bold"})
            tampil(fig)
        with b:
            st.metric("Rasio mayoritas : minoritas", f"{cnt.max() / cnt.min():.2f} : 1")
            kotak("Kelas tidak seimbang ringan: model yang menebak semua penumpang 'tidak selamat' sudah akurat "
                  "sekitar 61,6% tetapi recall kelas selamat-nya 0. Karena itu yang dipantau adalah <b>Recall, F1, dan ROC-AUC</b>.",
                  "warn", "KENAPA BUKAN AKURASI SAJA?")
    with t2:
        kolom = st.selectbox("Pilih fitur", ["Sex", "Pclass", "Embarked", "SibSp", "Parch"])
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sns.countplot(data=dff, x=kolom, hue="Kondisi", palette=WARNA_KONDISI, ax=ax)
            ax.set_title(f"Jumlah penumpang per {kolom}")
            tampil(fig)
        with b:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sns.barplot(data=dff.groupby(kolom)["Survived"].mean().reset_index(), x=kolom, y="Survived", ax=ax, color=BIRU)
            ax.set_ylabel("Tingkat selamat")
            ax.set_title(f"Tingkat selamat per {kolom}")
            tampil(fig)
        with st.expander("Lihat tabel angka"):
            tb = dff.groupby(kolom)["Survived"].agg(Jumlah="count", Selamat="sum", Tingkat_selamat="mean")
            tb["Tingkat_selamat"] = (tb["Tingkat_selamat"] * 100).round(1)
            st.dataframe(tb.sort_values("Tingkat_selamat", ascending=False))
    with t3:
        kolom = st.radio("Pilih fitur numerik", ["Age", "Fare", "SibSp", "Parch"], horizontal=True)
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sns.histplot(data=dff, x=kolom, hue="Kondisi", kde=True, bins=30, palette=WARNA_KONDISI, ax=ax)
            tampil(fig)
        with b:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sns.boxplot(data=dff, x="Kondisi", y=kolom, hue="Kondisi", palette=WARNA_KONDISI, legend=False, ax=ax)
            tampil(fig)
        st.caption(f"Skewness {kolom} = {dff[kolom].skew():.2f}. Fare sangat menceng ke kanan (banyak tiket murah, sedikit tiket sangat mahal).")
    with t4:
        kiri, kanan = st.columns([1, 1])
        with kiri:
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            sns.heatmap(dff[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]].corr(), annot=True, fmt=".2f",
                        cmap=CMAP_DIV, center=0, ax=ax)
            tampil(fig)
        with kanan:
            st.markdown("**Cara membaca:** nilai mendekati 1/-1 berarti hubungan kuat.\n\n"
                        "- `Pclass` berkorelasi negatif dengan `Survived` (kelas makin rendah, peluang selamat makin kecil).\n"
                        "- `Pclass` dan `Fare` berkorelasi negatif (kelas 1 membayar lebih mahal).\n"
                        "- Korelasi antarfitur tergolong rendah sehingga tidak ada multikolinearitas ekstrem.")
    with t5:
        a, b = st.columns(2)
        with a:
            st.markdown("**Tingkat selamat: Pclass x Sex**")
            fig, ax = plt.subplots(figsize=(4.5, 3.5))
            sns.heatmap(dff.pivot_table(index="Pclass", columns="Sex", values="Survived", aggfunc="mean"),
                        annot=True, fmt=".2f", cmap=CMAP_SEQ, ax=ax)
            tampil(fig)
        with b:
            st.markdown("**Usia vs tarif**")
            st.altair_chart(alt.Chart(dff.dropna(subset=["Age"])).mark_circle(size=50, opacity=0.7).encode(
                x="Age", y=alt.Y("Fare", scale=alt.Scale(type="symlog")), color=alt.Color("Kondisi", scale=alt.Scale(domain=list(WARNA_KONDISI), range=list(WARNA_KONDISI.values()))),
                tooltip=["Age", "Fare", "Sex", "Pclass", "Kondisi"]).interactive())

    with st.expander("Ringkasan temuan utama"):
        g = lambda col, val: df.loc[df[col] == val, "Survived"].mean() * 100
        st.markdown(
            f"- **Perempuan** selamat {g('Sex', 'female'):.1f}% vs laki-laki {g('Sex', 'male'):.1f}%.\n"
            f"- **Kelas 1** selamat {g('Pclass', 1):.1f}%, kelas 3 hanya {g('Pclass', 3):.1f}%.\n"
            f"- Pelabuhan **Cherbourg** selamat {g('Embarked', 'C'):.1f}% vs Southampton {g('Embarked', 'S'):.1f}%.")


# ============================ 4. PREPROCESSING ============================
def page_preprocessing():
    Xtr, Xte, ytr, yte = get_split()
    hero("🧹 Preprocessing", "Menyiapkan data agar siap dilatih dan bebas dari kebocoran informasi (data leakage).")
    st.progress(1.0, text="Alur: Cleaning -> Split -> Missing value -> Pencilan -> Encoding -> Scaling -> Ketidakseimbangan kelas")

    with st.expander("1. Data cleaning: pembuangan kolom", expanded=True):
        c1, c2 = st.columns(2)
        c1.metric("Kolom awal", df.shape[1] - 1)
        c2.metric("Kolom setelah dibersihkan (fitur)", len(FITUR))
        st.dataframe(KAMUS[KAMUS["Keputusan"].str.startswith("Dibuang")][["Kolom", "Keputusan"]], hide_index=True)
        st.write("`PassengerId`, `Name`, dan `Ticket` memiliki nilai hampir unik untuk setiap baris, sedangkan `Cabin` "
                 f"kosong {df['Cabin'].isna().mean() * 100:.1f}%. Keempatnya dibuang.")

    with st.expander("2. Train-test split", expanded=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Data latih", f"{len(Xtr):,}")
        c2.metric("Data uji", f"{len(Xte):,}")
        c3.metric("Proporsi selamat", f"{ytr.mean() * 100:.1f}% / {yte.mean() * 100:.1f}%")
        st.write("Pembagian 80:20 dengan `stratify` agar proporsi kelas sama di data latih dan uji. "
                 "Split dilakukan **sebelum** imputasi, scaling, dan encoding agar tidak ada kebocoran dari data uji.")

    with st.expander("3. Penanganan missing value"):
        imp_n = SimpleImputer(strategy="median").fit(Xtr[["Age"]])
        imp_c = SimpleImputer(strategy="most_frequent").fit(Xtr[["Embarked"]])
        kosong = Xtr.isna().sum()
        st.dataframe(kosong[kosong > 0].rename("Kosong di data latih"))
        st.write(f"- `Age` diisi **median data latih** = {imp_n.statistics_[0]:.1f}\n"
                 f"- `Embarked` diisi **modus data latih** = {imp_c.statistics_[0]}")

    with st.expander("4. Pencilan"):
        st.dataframe(iqr_table(Xtr, ["Age", "Fare", "SibSp", "Parch"]), hide_index=True)
        fig, ax = plt.subplots(figsize=(6, 2.8))
        sns.boxplot(data=Xtr, x="Fare", color=TOSCA, ax=ax)
        tampil(fig)
        kotak("Pencilan tidak dihapus karena merupakan penumpang sah. Dampaknya diredam oleh scaling dan model berbasis pohon.",
              "info", "KEPUTUSAN")

    with st.expander("5. Encoding dan scaling"):
        enc = pd.get_dummies(Xtr[["Sex", "Embarked"]].fillna("S"), drop_first=True).astype(int)
        num = Xtr[NUM].fillna(Xtr[NUM].median())
        scaled = pd.DataFrame(StandardScaler().fit_transform(num), columns=NUM)
        a, b = st.columns(2)
        with a:
            st.markdown("**One-hot (`drop='first'`)**")
            st.dataframe(pd.concat([Xtr[["Sex", "Embarked"]].fillna("S").head(6).reset_index(drop=True),
                                    enc.head(6).reset_index(drop=True)], axis=1))
        with b:
            st.markdown("**Standardisasi (mean 0, std 1)**")
            st.dataframe(scaled.describe().loc[["mean", "std"]].round(2))
        st.code('''num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler())])
cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                     ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))])
preprocess = ColumnTransformer([("num", num_pipe, num_cols),
                                ("cat", cat_pipe, cat_cols)])''', language="python")

    with st.expander("6. Penanganan ketidakseimbangan kelas", expanded=True):
        cnt = ytr.map(LABELS).value_counts()
        st.write(f"Rasio kelas pada data latih **{cnt.max() / cnt.min():.2f} : 1**. Penanganan yang dipakai: `stratify` saat split, "
                 "`class_weight='balanced'` pada model yang mendukungnya, serta evaluasi dengan Recall, F1, ROC-AUC, dan PR-AUC.")
        if st.button("Bandingkan strategi (Random Forest)"):
            st.dataframe(eksperimen_imbalance().set_index("Strategi").style.format(
                {c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]}))
            st.caption("Pada Titanic ketidakseimbangannya ringan, jadi selisih antarstrategi kecil. Class weight dipilih karena "
                       "tidak menggandakan data sehingga aman untuk cross-validation.")


# ============================ 5. PCA ============================
def page_pca():
    evr, load, Z, ysplit = get_pca()
    cum = np.cumsum(evr)
    n = len(evr)
    k90, k95 = int(np.argmax(cum >= 0.90) + 1), int(np.argmax(cum >= 0.95) + 1)
    hero("🧭 Reduksi Dimensi dengan PCA", "Pipeline bebas leakage: imputasi + scaling + one-hot -> PCA -> model. Semua fit hanya pada data latih.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fitur sebelum PCA", n)
    c2.metric("Komponen untuk 90% varians", k90, f"-{(1 - k90 / n) * 100:.0f}% dimensi", delta_color="off")
    c3.metric("Komponen untuk 95% varians", k95, f"-{(1 - k95 / n) * 100:.0f}% dimensi", delta_color="off")
    c4.metric("Varians PC1 + PC2", f"{evr[:2].sum() * 100:.1f}%")

    t1, t2, t3, t4 = st.tabs(["Scree Plot", "Interpretasi Komponen", "Benchmark Model", "Kesimpulan PCA"])
    with t1:
        k = st.slider("Pilih jumlah komponen", 1, n, k95)
        a, b = st.columns(2)
        a.metric("Varians yang dipertahankan", f"{cum[k - 1] * 100:.1f}%")
        b.metric("Pengurangan dimensi", f"{(1 - k / n) * 100:.0f}%")
        fig, ax = plt.subplots(figsize=(7, 3.6))
        x = np.arange(1, n + 1)
        ax.bar(x, evr, color=BIRU, label="Varians per komponen")
        ax.plot(x, cum, "o-", color=EMAS, lw=2.5, label="Kumulatif")
        ax.axvline(k, color=MERAH, ls="--", label=f"k = {k}")
        ax.axhline(0.95, color="gray", ls=":")
        ax.set_xlabel("Komponen utama")
        ax.set_ylabel("Proporsi varians")
        ax.legend()
        tampil(fig)
    with t2:
        st.write("Fitur dengan *loading* terbesar menentukan makna tiap komponen.")
        kol = st.columns(3)
        for i in range(3):
            top = load.iloc[i].abs().sort_values(ascending=False).head(3).index.tolist()
            with kol[i]:
                st.markdown(f"**PC{i + 1}** ({evr[i] * 100:.1f}%)")
                st.caption("Dominan: " + ", ".join(top))
                st.dataframe(load.iloc[i].round(3).rename("Loading"))
        fig, ax = plt.subplots(figsize=(7, 3.5))
        sns.heatmap(load.iloc[:4], annot=True, fmt=".2f", cmap=CMAP_DIV, center=0, ax=ax)
        tampil(fig)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        pc = Z @ load.iloc[:2].T.values
        for v, lab, col in [(0, "Tidak Selamat", MERAH), (1, "Selamat", HIJAU)]:
            ax.scatter(pc[ysplit == v, 0], pc[ysplit == v, 1], s=12, alpha=0.5, label=lab, color=col)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend()
        tampil(fig)
        st.caption("Proyeksi 2D menunjukkan kelas selamat dan tidak selamat masih tumpang tindih, sehingga 2 komponen saja belum cukup.")
    with t3:
        model = st.selectbox("Lihat benchmark untuk model", MODEL_NAMES, index=0)
        b = get_pca_bench(model)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        b.set_index("Praproses")[["Accuracy", "F1", "ROC-AUC"]].plot(kind="bar", ax=ax, color=[BIRU, TOSCA, EMAS])
        ax.set_ylim(0.5, 1)
        ax.set_xlabel("")
        plt.xticks(rotation=20)
        tampil(fig)
        st.dataframe(b.style.format({c: "{:.4f}" for c in ["Accuracy", "F1", "ROC-AUC"]}), hide_index=True)
        st.caption("Skor adalah rata-rata 5-fold cross-validation pada data latih.")
    with t4:
        b = get_pca_bench("Logistic Regression").set_index("Praproses")
        best_p = b["F1"].idxmax()
        st.markdown(
            f"- **Reduksi dimensi:** {n} kolom (setelah one-hot) menjadi {k90} komponen (90% varians) atau {k95} komponen (95%).\n"
            f"- **Kinerja:** pada Logistic Regression, F1 CV tanpa PCA = {b.loc['Tanpa PCA', 'F1']:.3f}; skenario terbaik = **{best_p}** "
            f"(F1 {b.loc[best_p, 'F1']:.3f}).\n"
            "- **PCA 2 komponen** hanya layak untuk visualisasi.")
        kotak("Dimensi dataset sudah kecil (rasio N/d sekitar 127 : 1) dan korelasi antarfitur rendah, sehingga PCA tidak mendesak. "
              "Komponen utama juga sulit dijelaskan, jadi model prediksi memakai <b>fitur asli</b> agar input pengguna tetap bermakna.",
              "info", "MENGAPA PAKAI FITUR ASLI?")


# ============================ 6. MODELLING & EVALUASI ============================
def page_modelling():
    Xtr, Xte, ytr, yte = get_split()
    probas = get_probas()
    tabel = tabel_uji()
    best = tabel.loc[0, "Model"]
    hero("🤖 Modelling & Evaluasi", "Enam algoritma klasifikasi dibandingkan pada data uji (20%) dengan metrik yang relevan untuk data tidak seimbang.")

    alasan = pd.DataFrame({"Algoritma": MODEL_NAMES, "Alasan dipilih": [
        "Baseline parametrik, koefisien mudah diinterpretasi", "Berbasis jarak, menangkap pola lokal",
        "Batas keputusan non-linear (kernel RBF)", "Aturan if-then yang mudah dijelaskan",
        "Ensemble bagging, stabil dan tahan overfitting", "Ensemble boosting, standar untuk data tabular"]})
    with st.expander("Enam algoritma yang dipakai"):
        st.dataframe(alasan, hide_index=True)

    mb = tabel.iloc[0]
    kotak(f"Model terbaik berdasarkan F1: <b>{best}</b> (F1 {mb['F1']:.3f}, Recall {mb['Recall']:.3f}, ROC-AUC {mb['ROC-AUC']:.3f}).",
          "ok", "MODEL TERBAIK")

    t1, t2, t3, t4, t5 = st.tabs(["Perbandingan", "Confusion Matrix", "Kurva ROC & PR", "Cross-validation", "Tuning Threshold"])
    with t1:
        st.dataframe(tabel.set_index("Model").style.format("{:.4f}").highlight_max(axis=0, color="#CFE0FB"))
        st.bar_chart(tabel.set_index("Model")[["Accuracy", "F1", "ROC-AUC"]], horizontal=True, color=[BIRU, TOSCA, EMAS])
        st.caption("Fokus pada Recall, F1, dan ROC-AUC untuk kelas selamat.")
    with t2:
        pilih = st.selectbox("Pilih model", MODEL_NAMES, index=MODEL_NAMES.index(best), key="cm")
        norm = st.checkbox("Normalisasi per baris")
        pred = (probas[pilih] >= 0.5).astype(int)
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(4.5, 4))
            ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=list(LABELS.values()),
                                                    normalize="true" if norm else None, cmap="Blues", ax=ax)
            tampil(fig)
        with b:
            tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
            st.metric("TP - selamat terdeteksi benar", int(tp))
            st.metric("FN - selamat yang terlewat", int(fn), help="Penumpang selamat yang diprediksi tidak selamat")
            st.metric("FP - salah ditandai selamat", int(fp))
            st.metric("TN - tidak selamat terdeteksi benar", int(tn))
    with t3:
        dipilih = st.multiselect("Model yang ditampilkan", MODEL_NAMES, default=MODEL_NAMES)
        if dipilih:
            a, b = st.columns(2)
            with a:
                fig, ax = plt.subplots(figsize=(5, 4))
                for n in dipilih:
                    RocCurveDisplay.from_predictions(yte, probas[n], name=n, ax=ax)
                ax.plot([0, 1], [0, 1], "k--", lw=0.8)
                ax.legend(fontsize=7)
                ax.set_title("Kurva ROC")
                tampil(fig)
            with b:
                fig, ax = plt.subplots(figsize=(5, 4))
                for n in dipilih:
                    PrecisionRecallDisplay.from_predictions(yte, probas[n], name=n, ax=ax)
                ax.legend(fontsize=7)
                ax.set_title("Kurva Precision-Recall")
                tampil(fig)
        else:
            st.info("Pilih minimal satu model.")
    with t4:
        st.write("Stratified 5-Fold pada data latih, menampilkan rata-rata dan simpangan baku.")
        cv = get_cv()
        rows = []
        for n in MODEL_NAMES:
            s = cv[cv["Model"] == n]
            rows.append({"Model": n, **{k.capitalize().replace("_auc", "-AUC"): f"{s[k].mean():.4f} ± {s[k].std():.4f}" for k in SCORING}})
        st.dataframe(pd.DataFrame(rows).set_index("Model"))
        fig, ax = plt.subplots(figsize=(7, 3.6))
        sns.boxplot(data=cv, x="f1", y="Model", hue="Model", palette=PALET[:6], legend=False, ax=ax)
        ax.set_xlabel("F1 per fold")
        tampil(fig)
    with t5:
        st.write("Threshold dicari dari **prediksi out-of-fold data latih** (bukan data uji) agar tidak bocor, lalu diuji di data uji.")
        pilih = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(best), key="th")
        curve = kurva_threshold(pilih)
        opt = float(curve.loc[curve["F1"].idxmax(), "Threshold"])
        thr = st.slider("Threshold klasifikasi", 0.05, 0.95, 0.50, 0.01)
        a, b = st.columns(2)
        with a:
            st.line_chart(curve.set_index("Threshold")[["Precision", "Recall", "F1"]], color=[BIRU, HIJAU, MERAH])
        with b:
            cmp = pd.DataFrame({"Default (0,50)": metrik(yte, probas[pilih], 0.5),
                                f"Optimal ({opt:.2f})": metrik(yte, probas[pilih], opt),
                                f"Pilihan Anda ({thr:.2f})": metrik(yte, probas[pilih], thr)}).T
            st.dataframe(cmp[["Accuracy", "Precision", "Recall", "F1"]].round(4))
            st.caption("Menurunkan threshold menaikkan Recall tetapi menurunkan Precision.")


# ============================ 7. PREDIKSI ============================
def page_prediksi():
    hero("🎯 Prediksi Keselamatan", "Prediksi satu penumpang lewat formulir, atau banyak penumpang sekaligus lewat unggah CSV.")
    a, b = st.columns(2)
    nama_model = a.selectbox("Model yang dipakai", MODEL_NAMES, index=MODEL_NAMES.index(tabel_uji().loc[0, "Model"]),
                             help="Model terbaik berdasarkan F1 dipilih secara bawaan.")
    ambang = b.slider("Threshold selamat", 0.1, 0.9, 0.5, 0.05)
    model = model_penuh(nama_model)
    tab1, tab2 = st.tabs(["Satu Penumpang", "Massal (CSV)"])

    with tab1:
        CONTOH = {"Isi manual": {}, "Contoh: peluang tinggi": {"Pclass": 1, "Sex": "female", "Age": 29, "Fare": 211.3, "Embarked": "S"},
                  "Contoh: peluang rendah": {"Pclass": 3, "Sex": "male", "Age": 35, "Fare": 8.05, "Embarked": "S"}}
        contoh = st.selectbox("Profil awal", list(CONTOH))
        d, k = CONTOH[contoh], contoh.replace(" ", "_")
        with st.form("form_prediksi"):
            c1, c2, c3 = st.columns(3)
            pclass = c1.selectbox("Pclass", [1, 2, 3], index=[1, 2, 3].index(d.get("Pclass", 3)), key=f"{k}_p")
            sex = c1.selectbox("Sex", ["male", "female"], index=["male", "female"].index(d.get("Sex", "male")), key=f"{k}_s")
            age = c2.slider("Age", 0, 80, int(d.get("Age", 25)), key=f"{k}_a")
            emb = c2.selectbox("Embarked", ["S", "C", "Q"], index=["S", "C", "Q"].index(d.get("Embarked", "S")), key=f"{k}_e")
            sibsp = c3.number_input("SibSp", 0, 8, 0, key=f"{k}_sb")
            parch = c3.number_input("Parch", 0, 6, 0, key=f"{k}_pa")
            fare = c3.number_input("Fare", 0.0, 520.0, float(d.get("Fare", 8.05)), 0.5, key=f"{k}_f")
            kirim = st.form_submit_button("Prediksi", type="primary")
        if kirim:
            baris = pd.DataFrame([{"Pclass": pclass, "Age": float(age), "SibSp": sibsp, "Parch": parch, "Fare": fare,
                                   "Sex": sex, "Embarked": emb}])[FITUR]
            proba = float(model.predict_proba(baris)[0, 1])
            st.divider()
            st.subheader(f"Hasil prediksi - {nama_model}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Peluang selamat", f"{proba * 100:.1f}%")
            m2.metric("Threshold", f"{ambang:.2f}")
            m3.metric("Keputusan", "SELAMAT" if proba >= ambang else "TIDAK SELAMAT")
            st.progress(min(max(proba, 0.0), 1.0), text="Peluang selamat")
            (st.success if proba >= ambang else st.error)(
                "Penumpang ini diprediksi **selamat**." if proba >= ambang else "Penumpang ini diprediksi **tidak selamat**.")
            with st.expander("Bandingkan dengan semua model"):
                rows = []
                for n in MODEL_NAMES:
                    pr = float(model_penuh(n).predict_proba(baris)[0, 1])
                    rows.append({"Model": n, "Peluang selamat (%)": round(pr * 100, 1), "Prediksi": "Selamat" if pr >= ambang else "Tidak selamat"})
                st.dataframe(pd.DataFrame(rows).set_index("Model"))
            st.caption("Hasil prediksi adalah estimasi statistik untuk pembelajaran, bukan kepastian.")

    with tab2:
        with st.expander("Kolom yang dibutuhkan"):
            st.write(", ".join(f"`{c}`" for c in FITUR))
            st.caption("Kolom lain (mis. Name, Survived) boleh ada dan akan dibawa ke hasil. Format sama dengan titanic.csv.")
            st.download_button("Download template CSV", df[FITUR].head(10).to_csv(index=False).encode("utf-8"),
                               file_name="template_penumpang.csv", mime="text/csv")
        file = st.file_uploader("Unggah file CSV", type=["csv"])
        pakai_contoh = st.checkbox("Tidak punya file? Pakai 50 baris contoh dari dataset")
        data = None
        if file is not None:
            try:
                data = pd.read_csv(file)
            except Exception as e:
                st.error(f"File tidak dapat dibaca: {e}")
        elif pakai_contoh:
            data = df.drop(columns="Kondisi").sample(50, random_state=7).reset_index(drop=True)
        if data is None:
            st.info("Unggah file CSV atau centang contoh data untuk memulai.")
            return
        hilang = [c for c in FITUR if c not in data.columns]
        if hilang:
            st.error("Kolom berikut tidak ada di file: " + ", ".join(hilang))
            return
        X = data[FITUR].copy()
        for c in NUM:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        proba = model.predict_proba(X)[:, 1]
        label = (proba >= ambang).astype(int)
        out = data.copy()
        out["Peluang Selamat"] = proba.round(4)
        out["Prediksi"] = pd.Series(label, index=out.index).map({1: "Selamat", 0: "Tidak selamat"})
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah penumpang", f"{len(out):,}")
        c2.metric("Diprediksi selamat", f"{int(label.sum()):,}")
        c3.metric("Persentase selamat", f"{label.mean() * 100:.1f}%")
        if "Survived" in data.columns:
            yt = data["Survived"]
            st.subheader("Kecocokan dengan label asli (kolom Survived ada di file)")
            d1, d2, d3 = st.columns(3)
            d1.metric("Accuracy", f"{accuracy_score(yt, label):.3f}")
            d2.metric("Recall selamat", f"{recall_score(yt, label):.3f}")
            d3.metric("F1", f"{f1_score(yt, label):.3f}")
            st.caption("Jika file berisi data yang dipakai melatih model, angka ini lebih optimistis daripada hasil pada data uji.")
        t1, t2 = st.tabs(["Tabel hasil", "Sebaran peluang"])
        with t1:
            awal = [c for c in ["PassengerId", "Name"] if c in out.columns]
            st.dataframe(out[awal + ["Peluang Selamat", "Prediksi"] + FITUR].sort_values("Peluang Selamat", ascending=False).head(200))
            st.download_button("Download hasil prediksi (CSV)", out.to_csv(index=False).encode("utf-8"),
                               file_name="hasil_prediksi_titanic.csv", mime="text/csv")
        with t2:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.hist(proba, bins=20, color=BIRU, edgecolor="white")
            ax.axvline(ambang, color=MERAH, ls="--", lw=2, label=f"threshold {ambang:.2f}")
            ax.set_xlabel("Peluang selamat")
            ax.legend()
            tampil(fig)


# ============================ 8. KESIMPULAN ============================
def page_kesimpulan():
    tabel = tabel_uji()
    mb = tabel.iloc[0]
    evr = get_pca()[0]
    cum = np.cumsum(evr)
    k90, k95 = int(np.argmax(cum >= 0.90) + 1), int(np.argmax(cum >= 0.95) + 1)
    g = lambda c, v: df.loc[df[c] == v, "Survived"].mean() * 100
    hero("✅ Kesimpulan & Saran", "Ringkasan temuan, saran pengembangan, dan keterbatasan.")

    st.subheader("Kesimpulan")
    st.markdown(
        f"1. **Model terbaik** berdasarkan F1 adalah **{mb['Model']}** dengan F1 {mb['F1']:.3f}, Recall {mb['Recall']:.3f}, "
        f"Precision {mb['Precision']:.3f}, dan ROC-AUC {mb['ROC-AUC']:.3f}.\n"
        f"2. Akurasi ({mb['Accuracy']:.3f}) tampak wajar tetapi tidak cukup karena kelas tidak seimbang ringan; **Recall** "
        f"menunjukkan model menangkap {mb['Recall'] * 100:.0f}% penumpang yang benar-benar selamat.\n"
        f"3. **PCA** memadatkan {len(evr)} fitur menjadi {k90}-{k95} komponen (90-95% varians), namun tidak meningkatkan kinerja "
        "dan menyulitkan interpretasi. Karena itu model prediksi memakai fitur asli.\n"
        f"4. Faktor paling berpengaruh dari EDA: **jenis kelamin** (perempuan {g('Sex', 'female'):.0f}% vs laki-laki {g('Sex', 'male'):.0f}% selamat) "
        f"dan **kelas tiket** (kelas 1 {g('Pclass', 1):.0f}% vs kelas 3 {g('Pclass', 3):.0f}%).\n"
        "5. Menurunkan *threshold* meningkatkan Recall tetapi menurunkan Precision, sehingga pilihannya bergantung pada tujuan penggunaan.")

    st.subheader("Perbandingan ringkas enam model")
    tb = tabel.set_index("Model")[["Recall", "F1", "ROC-AUC"]]
    st.dataframe(tb.style.format("{:.3f}"))

    st.subheader("Saran")
    st.markdown(
        "- Tambahkan **feature engineering**: gelar dari `Name`, ukuran keluarga (`SibSp + Parch + 1`), dan deck dari `Cabin`.\n"
        "- Lakukan **hyperparameter tuning** (GridSearchCV/RandomizedSearchCV) pada model terbaik.\n"
        "- Penumpang satu keluarga/tiket saling terkait; pertimbangkan `GroupKFold` agar evaluasi lebih jujur.\n"
        "- Gunakan threshold lebih rendah bila lebih penting menjaring penumpang yang selamat (Recall tinggi).")

    st.subheader("Keterbatasan")
    st.markdown(
        "- Dataset kecil (891 baris) sehingga hasil dapat berubah antar split; rata-rata cross-validation lebih dapat dipercaya.\n"
        "- Model memprediksi **kemungkinan**, bukan sebab-akibat.\n"
        "- Model ini untuk pembelajaran dan tidak boleh dipakai sebagai dasar keputusan nyata.")


halaman = {
    "Pengantar": [
        st.Page(page_beranda, title="Beranda", icon=":material/home:", url_path="beranda", default=True),
        st.Page(page_dataset, title="Tentang Dataset", icon=":material/database:", url_path="dataset"),
        st.Page(page_eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:", url_path="eda"),
    ],
    "Pengolahan & Model": [
        st.Page(page_preprocessing, title="Preprocessing", icon=":material/tune:", url_path="preprocessing"),
        st.Page(page_pca, title="Reduksi Dimensi (PCA)", icon=":material/scatter_plot:", url_path="pca"),
        st.Page(page_modelling, title="Modelling & Evaluasi", icon=":material/model_training:", url_path="modelling"),
    ],
    "Penerapan": [
        st.Page(page_prediksi, title="Prediksi (Satu & Massal)", icon=":material/upload_file:", url_path="prediksi"),
        st.Page(page_kesimpulan, title="Kesimpulan & Saran", icon=":material/task_alt:", url_path="kesimpulan"),
    ],
}
nav = st.navigation(halaman)
with st.sidebar:
    st.markdown('<div class="brand">🚢 Titanic Survival</div>', unsafe_allow_html=True)
    st.markdown("""
    **Disusun oleh**
                
    Muhammad Rezza Kusuma 241011402029
                
    Pandu Barata Yakti 241011400459
                
    Rakhsandrina Kaysa Syalwa 241011402290
    """)
    st.caption(f"Tugas Machine Learning - {NAMA_KELOMPOK}  \n{KAMPUS}")
nav.run()
