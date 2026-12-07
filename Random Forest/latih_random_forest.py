from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


FOLDER = Path(__file__).resolve().parent
CSV = FOLDER.parent / "oulad_fitur_120hari.csv"
SEED = 42
LIPATAN = 5
ULANGAN = 3
JUMLAH_POHON = 120
FITUR_KATEGORIKAL = ("code_module", "code_presentation", "gender", "disabilitas")
TOLERANSI_BALANCED_ACCURACY = 0.005


def buat_model(fitur, minimum_daun):
    kategorikal = [nama for nama in fitur if nama in FITUR_KATEGORIKAL]
    numerik = [nama for nama in fitur if nama not in FITUR_KATEGORIKAL]
    persiapan = ColumnTransformer([
        ("kategori", OneHotEncoder(handle_unknown="ignore"), kategorikal),
        ("angka", SimpleImputer(strategy="median", keep_empty_features=True), numerik),
    ])
    forest = RandomForestClassifier(
        n_estimators=JUMLAH_POHON,
        max_features="sqrt",
        min_samples_leaf=minimum_daun,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=4,
    )
    return Pipeline([("persiapan", persiapan), ("random_forest", forest)])


def urutkan_fitur(model):
    persiapan = model.named_steps["persiapan"]
    forest = model.named_steps["random_forest"]
    bobot = forest.feature_importances_
    kategori = persiapan.named_transformers_["kategori"].categories_
    nama_kategori = persiapan.transformers_[0][2]
    nama_angka = persiapan.transformers_[1][2]

    hasil = {}
    awal = persiapan.output_indices_["kategori"].start
    for nama, nilai_kategori in zip(nama_kategori, kategori, strict=True):
        akhir = awal + len(nilai_kategori)
        hasil[nama] = float(bobot[awal:akhir].sum())
        awal = akhir
    for nama, nilai in zip(nama_angka, bobot[persiapan.output_indices_["angka"]], strict=True):
        hasil[nama] = float(nilai)
    return sorted(hasil, key=lambda nama: (-hasil[nama], nama))


def hitung_metrik(y, prediksi, peluang_tidak_lulus):
    hasil = {
        "balanced_accuracy": balanced_accuracy_score(y, prediksi),
        "akurasi": accuracy_score(y, prediksi),
        "precision_risiko": precision_score(y, prediksi, pos_label=0, zero_division=0),
        "recall_risiko": recall_score(y, prediksi, pos_label=0),
        "f1_risiko": f1_score(y, prediksi, pos_label=0),
        "roc_auc": roc_auc_score(y == 0, peluang_tidak_lulus),
    }
    return hasil


def evaluasi_model(model, x, y):
    prediksi = model.predict(x)
    indeks_risiko = list(model.classes_).index(0)
    peluang = model.predict_proba(x)[:, indeks_risiko]
    return hitung_metrik(y, prediksi, peluang), prediksi


def pastikan_grup_terpisah(grup, latih, uji):
    if set(grup.iloc[latih]).intersection(grup.iloc[uji]):
        raise ValueError("ID mahasiswa yang sama ditemukan pada dua bagian data.")


def validasi_silang(x, y, grup):
    ukuran = (12, 20, x.shape[1])
    hasil = {(jumlah, daun): [] for jumlah in ukuran for daun in (2, 6)}

    for ulangan in range(ULANGAN):
        splitter = StratifiedGroupKFold(LIPATAN, shuffle=True, random_state=SEED + 1 + ulangan)
        for lipatan, (latih, validasi) in enumerate(splitter.split(x, y, grup), start=1):
            pastikan_grup_terpisah(grup, latih, validasi)
            x_latih, x_validasi = x.iloc[latih], x.iloc[validasi]
            y_latih, y_validasi = y.iloc[latih], y.iloc[validasi]
            for daun in (2, 6):
                penuh = buat_model(x.columns, daun).fit(x_latih, y_latih)
                ranking = urutkan_fitur(penuh)
                for jumlah in ukuran:
                    if jumlah == x.shape[1]:
                        model, fitur = penuh, x.columns
                    else:
                        fitur = ranking[:jumlah]
                        model = buat_model(fitur, daun).fit(x_latih[fitur], y_latih)
                    metrik, _ = evaluasi_model(model, x_validasi[fitur], y_validasi)
                    hasil[jumlah, daun].append(metrik)
            print(f"Validasi ulangan {ulangan + 1}/{ULANGAN}, fold {lipatan}/{LIPATAN}", flush=True)

    return pd.concat(
        {konfigurasi: pd.DataFrame(metrik) for konfigurasi, metrik in hasil.items()},
        names=["fitur", "min_samples_leaf", "fold"],
    )


def jadikan_laporan(cv, model, metrik, baseline, confusion, y, grup, latih, uji):
    ringkas = cv.groupby(level=["fitur", "min_samples_leaf"])
    rata_rata = ringkas.mean()
    deviasi = ringkas["balanced_accuracy"].std(ddof=0)
    fitur = list(model.feature_names_in_)
    daun = model.named_steps["random_forest"].min_samples_leaf
    baris = [
        "Random Forest untuk prediksi kelulusan mata kuliah",
        "",
        f"Data OULAD hari ke-120 · {len(y)} baris · {grup.nunique()} mahasiswa",
        "Target 0 = tidak lulus (Fail/Withdrawn), 1 = lulus (Pass/Distinction).",
        "Kolom final_result dan id_student dikeluarkan dari fitur.",
        f"Pengembangan {len(latih)} baris, {grup.iloc[latih].nunique()} mahasiswa.",
        f"Uji terpisah {len(uji)} baris, {grup.iloc[uji].nunique()} mahasiswa.",
        "Pembagian data memakai kelompok ID mahasiswa dengan stratifikasi kelas.",
        f"Validasi pada data pengembangan memakai {LIPATAN} fold × {ULANGAN} ulangan.",
        "Peringkat fitur dihitung dengan Random Forest pada bagian latih setiap fold.",
        "Bobot kategori hasil one-hot dijumlahkan kembali per fitur asal.",
        "",
        "Rata-rata validasi silang (%)",
        "  Fitur  Min daun  Akurasi  Balanced acc ± SD  Recall risiko  ROC-AUC",
    ]
    for (jumlah, minimum), nilai in rata_rata.iterrows():
        baris.append(
            f"  {jumlah:>5}  {minimum:>8}  {100*nilai.akurasi:>7.2f}  "
            f"{100*nilai.balanced_accuracy:>8.2f} ± {100*deviasi.loc[(jumlah, minimum)]:<5.2f}  "
            f"{100*nilai.recall_risiko:>13.2f}  {100*nilai.roc_auc:>7.2f}"
        )
    baris.extend([
        "",
        f"Model terpilih memakai {len(fitur)} fitur, {JUMLAH_POHON} pohon, dan min_samples_leaf={daun}.",
        "Pemilihan mengutamakan model dengan fitur paling sedikit dalam selisih",
        f"{100*TOLERANSI_BALANCED_ACCURACY:.1f} poin persentase dari balanced accuracy CV tertinggi.",
        "",
        "Hasil pada data uji terpisah (%)",
        "  Metrik               Random Forest  Baseline kelas mayoritas",
    ])
    for nama, nilai in metrik.items():
        baris.append(f"  {nama:<21} {100*nilai:>12.2f} {100*baseline[nama]:>23.2f}")
    baris.extend([
        "",
        "Confusion matrix Random Forest",
        "                      Prediksi tidak lulus   Prediksi lulus",
        f"  Aktual tidak lulus  {confusion[0, 0]:>20}   {confusion[0, 1]:>13}",
        f"  Aktual lulus        {confusion[1, 0]:>20}   {confusion[1, 1]:>13}",
        "",
        "Input model sesuai urutan kolom berikut",
    ])
    baris.extend(f"  {nama}: {'teks' if nama.startswith('code_') else 'angka'}" for nama in fitur)
    baris.extend([
        "",
        "Berkas random_forest.sav berisi pipeline scikit-learn dengan preprocessing terpasang.",
        "Muat dengan joblib.load, lalu berikan DataFrame berisi kolom input di atas.",
        "Kolom probabilitas untuk risiko tidak lulus mengikuti kelas 0 pada model.classes_.",
        "Model dilatih pada data pengembangan dan disimpan setelah dievaluasi pada data uji.",
        "Evaluasi ini mengukur generalisasi ke mahasiswa lain dalam dataset yang sama.",
        "",
        f"Versi scikit-learn {sklearn.__version__}, pandas {pd.__version__}, NumPy {np.__version__}, joblib {joblib.__version__}.",
        "Jalankan ulang dari folder induk dengan python3.14 \"Random Forest/latih_random_forest.py\".",
        "Gunakan versi paket pemodelan di requirements-modeling.txt.",
    ])
    return "\n".join(baris) + "\n"


def main():
    data = pd.read_csv(CSV)
    x = data.drop(columns=["lulus", "final_result", "id_student"])
    y = data["lulus"]
    grup = data["id_student"]
    holdout = StratifiedGroupKFold(LIPATAN, shuffle=True, random_state=SEED)
    latih, uji = next(holdout.split(x, y, grup))
    pastikan_grup_terpisah(grup, latih, uji)
    x_latih, x_uji = x.iloc[latih], x.iloc[uji]
    y_latih, y_uji = y.iloc[latih], y.iloc[uji]

    cv = validasi_silang(x_latih, y_latih, grup.iloc[latih])
    skor = cv.groupby(level=["fitur", "min_samples_leaf"])["balanced_accuracy"].mean()
    kandidat = skor[skor >= skor.max() - TOLERANSI_BALANCED_ACCURACY]
    jumlah, daun = min(kandidat.index, key=lambda key: (key[0], -kandidat.loc[key], key[1]))

    model = buat_model(x.columns, daun).fit(x_latih, y_latih)
    if jumlah < x.shape[1]:
        fitur = urutkan_fitur(model)[:jumlah]
        model = buat_model(fitur, daun).fit(x_latih[fitur], y_latih)
    x_uji_model = x_uji[list(model.feature_names_in_)]
    metrik, prediksi = evaluasi_model(model, x_uji_model, y_uji)

    kelas_mayoritas = int(y_latih.mode().iloc[0])
    prediksi_baseline = np.full(y_uji.size, kelas_mayoritas)
    baseline = hitung_metrik(y_uji, prediksi_baseline, prediksi_baseline == 0)
    confusion = confusion_matrix(y_uji, prediksi, labels=[0, 1])
    laporan = jadikan_laporan(cv, model, metrik, baseline, confusion, y, grup, latih, uji)

    with TemporaryDirectory(dir=FOLDER) as sementara:
        sementara = Path(sementara)
        berkas_model = sementara / "random_forest.sav"
        berkas_laporan = sementara / "hasil_evaluasi.txt"
        joblib.dump(model, berkas_model, compress=3)
        model_dimuat = joblib.load(berkas_model)
        np.testing.assert_array_equal(model_dimuat.predict(x_uji_model), prediksi)
        berkas_laporan.write_text(laporan, encoding="utf-8")
        berkas_model.replace(FOLDER / berkas_model.name)
        berkas_laporan.replace(FOLDER / berkas_laporan.name)
    print(laporan)


if __name__ == "__main__":
    main()
