
import streamlit as st
import numpy as np
import pickle
from pathlib import Path

# Memuat model KNN
with open(Path(__file__).with_name("model_knn_gagal_jantung.pkl"), "rb") as f:
    model = pickle.load(f)


# Fungsi menghitung jarak Euclidean
def euclidean_distance(a, b):
    return float(np.sqrt(np.sum((np.asarray(a) - np.asarray(b)) ** 2)))


# Fungsi klasifikasi KNN
def predict_knn(x, X_train, y_train, k):
    distances = []

    for i in range(len(X_train)):
        distance = euclidean_distance(x, X_train[i])
        label = int(y_train[i])
        distances.append((distance, label, i))

    distances.sort(key=lambda z: (z[0], z[2]))
    neighbors = distances[:k]

    votes = {}

    for distance, label, idx in neighbors:
        votes[label] = votes.get(label, 0) + 1

    top = max(votes.values())
    winners = [label for label, count in votes.items() if count == top]

    pred = (
        winners[0] if len(winners) == 1
        else next(label for _, label, _ in neighbors if label in winners)
    )

    return pred, neighbors


# Pengaturan halaman
st.set_page_config(
    page_title="Demo KNN Gagal Jantung",
    page_icon="🫀"
)

st.title("Demo Klasifikasi KNN – Dataset Gagal Jantung")

st.caption(
    "Demo akademik klasifikasi DEATH_EVENT. "
)


# Mengambil data dari model
features = model["feature_names"]

mins = np.asarray(model["min_values"], dtype=float)
maxs = np.asarray(model["max_values"], dtype=float)

spans = maxs - mins
spans[spans == 0] = 1

X_train = np.asarray(model["X_train"], dtype=float)
y_train = np.asarray(model["y_train"], dtype=int)

k = int(model["k"])


# Nama atribut
labels = {
    "age": "Usia (tahun)",
    "anaemia": "Anaemia",
    "creatinine_phosphokinase": "Creatinine phosphokinase (kadar enzim CPK)",
    "diabetes": "Diabetes",
    "ejection_fraction": "Ejection fraction (presentase darah)",
    "high_blood_pressure": "Tekanan darah tinggi",
    "platelets": "Platelets (kadar trombosit)",
    "serum_creatinine": "Serum creatinine (kadar kreatinin)",
    "serum_sodium": "Serum sodium (kadar natrium)",
    "sex": "Sex",
    "smoking": "Smoking"
}


# Atribut biner yang hanya memiliki nilai 0 dan 1
binary_features = [
    "anaemia",
    "diabetes",
    "high_blood_pressure",
    "sex",
    "smoking"
]


values = {}


# Form input data
with st.form("input_data"):

    st.subheader("Masukkan Nilai Atribut")

    for col, low, high in zip(features, mins, maxs):

        # Input untuk atribut biner
        if col in binary_features:

            if col == "sex":
                options = {
                    "0 - Perempuan": 0,
                    "1 - Laki-laki": 1
                }
            else:
                options = {
                    "0 - Tidak": 0,
                    "1 - Ya": 1
                }

            selected = st.selectbox(
                labels[col],
                options=list(options.keys())
            )

            values[col] = options[selected]

        # Input untuk atribut numerik
        else:

            step = 0.1 if col == "serum_creatinine" else 1.0

            values[col] = st.number_input(
                labels[col],
                min_value=float(low),
                max_value=float(high),
                value=float((low + high) / 2),
                step=step,
                format="%g"
            )

    submitted = st.form_submit_button("Klasifikasikan")


# Proses klasifikasi
if submitted:

    # Mengubah input menjadi array
    x = np.array([values[c] for c in features], dtype=float)

    # Normalisasi Min-Max
    x_norm = (x - mins) / spans

    # Melakukan klasifikasi KNN
    pred, neighbors = predict_knn(
        x_norm,
        X_train,
        y_train,
        k
    )

    st.subheader("Hasil Klasifikasi")

    if pred == 1:
        st.warning("Kelas hasil model: DEATH_EVENT = 1")
    else:
        st.success("Kelas hasil model: DEATH_EVENT = 0")

    st.write(f"Nilai K: {k}")


    # Menampilkan tetangga terdekat
    with st.expander("Lihat Tetangga Terdekat"):

        neighbor_data = [
            {
                "Urutan": i + 1,
                "Jarak Euclidean": d,
                "Kelas": label
            }
            for i, (d, label, idx) in enumerate(neighbors)
        ]

        st.dataframe(
            neighbor_data,
            hide_index=True,
            column_config={
                "Jarak Euclidean": st.column_config.NumberColumn(
                    "Jarak Euclidean",
                    format="%.2f"
                )
            }
        )
