import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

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


NAMA_CSV = "oulad_fitur_120hari.csv"
HARI_PREDIKSI = 120
SEED = 42
LIPATAN = 5
ULANGAN = 3
POHON_AWAL = 120
DAUN_AWAL = 6
KANDIDAT_POHON = (80, POHON_AWAL, 160)
KANDIDAT_DAUN = (2, DAUN_AWAL)
TOLERANSI_BALANCED_ACCURACY = 0.005
FITUR_KATEGORIKAL = ("code_module", "code_presentation", "gender", "disabilitas")
LABEL = {0: "tidak_lulus", 1: "lulus"}
DESKRIPSI = {
    "code_module": "Kode mata kuliah OULAD.",
    "code_presentation": "Kode periode penyelenggaraan mata kuliah.",
    "gender": "Kode jenis kelamin, 0 perempuan dan 1 laki-laki.",
    "pendidikan_terakhir": "Kode tingkat pendidikan terakhir dari 0 hingga 4.",
    "imd_band": "Kelompok indeks deprivasi wilayah dari 0 hingga 9.",
    "kelompok_usia": "Kode kelompok usia, 0 di bawah 35, 1 antara 35 dan 55, 2 di atas 55.",
    "disabilitas": "Status disabilitas, 0 tidak dan 1 ya.",
    "jumlah_percobaan_sebelumnya": "Jumlah pengambilan mata kuliah yang sama sebelumnya.",
    "sks_diambil": "Jumlah kredit yang diambil pada periode tersebut.",
    "hari_registrasi": "Hari pendaftaran relatif terhadap awal kuliah, negatif untuk pendaftaran lebih awal.",
    "total_klik": "Jumlah klik pada LMS hingga hari ke-120.",
    "hari_aktif": "Banyaknya hari dengan aktivitas LMS hingga hari ke-120.",
    "jumlah_materi_diakses": "Banyaknya materi LMS berbeda yang diakses hingga hari ke-120.",
    "klik_per_hari_aktif": "Jumlah klik dibagi jumlah hari dengan aktivitas LMS.",
    "klik_sebelum_kuliah": "Jumlah klik LMS sebelum hari ke-0.",
    "klik_hari_0_30": "Jumlah klik LMS dari hari ke-0 hingga ke-30.",
    "klik_hari_31_60": "Jumlah klik LMS dari hari ke-31 hingga ke-60.",
    "klik_hari_61_90": "Jumlah klik LMS dari hari ke-61 hingga ke-90.",
    "klik_hari_91_120": "Jumlah klik LMS dari hari ke-91 hingga ke-120.",
    "hari_terakhir_aktif": "Hari terakhir dengan aktivitas di LMS, dihitung dari awal kuliah.",
    "jumlah_tugas_jatuh_tempo": "Jumlah tugas yang tenggatnya sudah tiba hingga hari ke-120.",
    "jumlah_tugas_dikumpulkan": "Jumlah tugas yang dikumpulkan hingga hari ke-120.",
    "rasio_pengumpulan_tugas": "Proporsi tugas yang dikumpulkan terhadap tugas jatuh tempo, pada skala 0–1.",
    "rata_rata_nilai_tugas": "Rerata nilai tugas yang dikumpulkan, pada skala 0–100.",
    "nilai_tugas_terbobot": "Rerata nilai tugas yang memperhitungkan bobot penilaian, pada skala 0–100.",
    "rata_rata_keterlambatan": "Rerata selisih hari pengumpulan terhadap tenggat, negatif jika lebih awal.",
}


def deskripsi_fitur(nama):
    if nama in DESKRIPSI:
        return DESKRIPSI[nama]
    return f"Jumlah klik pada jenis aktivitas LMS {nama.removeprefix('klik_')} hingga hari ke-120."


def buat_model(fitur, jumlah_pohon, minimum_daun):
    kategorikal = [nama for nama in fitur if nama in FITUR_KATEGORIKAL]
    numerik = [nama for nama in fitur if nama not in FITUR_KATEGORIKAL]
    persiapan = ColumnTransformer([
        ("kategori", OneHotEncoder(handle_unknown="ignore"), kategorikal),
        ("angka", SimpleImputer(strategy="median", keep_empty_features=True), numerik),
    ])
    forest = RandomForestClassifier(
        n_estimators=jumlah_pohon,
        max_features="sqrt",
        min_samples_leaf=minimum_daun,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=4,
    )
    return Pipeline([("persiapan", persiapan), ("random_forest", forest)])


def kepentingan_fitur(model):
    persiapan = model.named_steps["persiapan"]
    bobot = model.named_steps["random_forest"].feature_importances_
    encoder = persiapan.named_transformers_["kategori"]
    kolom_kategori = persiapan.transformers_[0][2]
    kolom_angka = persiapan.transformers_[1][2]
    hasil = {}

    awal = persiapan.output_indices_["kategori"].start
    for nama, nilai_kategori in zip(kolom_kategori, getattr(encoder, "categories_", []), strict=True):
        akhir = awal + len(nilai_kategori)
        hasil[nama] = float(bobot[awal:akhir].sum())
        awal = akhir
    hasil.update(zip(kolom_angka, bobot[persiapan.output_indices_["angka"]], strict=True))
    urutan = sorted(hasil, key=lambda nama: (-hasil[nama], nama))
    return pd.Series(hasil, dtype=float).reindex(urutan)


def hitung_metrik(y, prediksi, peluang_tidak_lulus):
    return {
        "balanced_accuracy": balanced_accuracy_score(y, prediksi),
        "accuracy": accuracy_score(y, prediksi),
        "precision_risiko": precision_score(y, prediksi, pos_label=0, zero_division=0),
        "recall_risiko": recall_score(y, prediksi, pos_label=0, zero_division=0),
        "f1_risiko": f1_score(y, prediksi, pos_label=0, zero_division=0),
        "f1_lulus": f1_score(y, prediksi, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y == 0, peluang_tidak_lulus),
    }


def evaluasi_model(model, x, y):
    prediksi = model.predict(x)
    probabilitas = model.predict_proba(x)
    indeks_risiko = list(model.classes_).index(0)
    return hitung_metrik(y, prediksi, probabilitas[:, indeks_risiko]), prediksi, probabilitas


def buat_split(x, y, grup, seed):
    splitter = StratifiedGroupKFold(LIPATAN, shuffle=True, random_state=seed)
    for latih, uji in splitter.split(x, y, grup):
        if set(grup.iloc[latih]).intersection(grup.iloc[uji]):
            raise ValueError("ID mahasiswa yang sama ditemukan pada dua bagian data.")
        yield latih, uji


def siapkan_data(data):
    wajib = {"id_student", "lulus", "final_result", *FITUR_KATEGORIKAL}
    kurang = sorted(wajib.difference(data.columns))
    if kurang:
        raise ValueError(f"Kolom yang belum ada dalam CSV: {', '.join(kurang)}")
    x = data.drop(columns=["lulus", "final_result", "id_student"])
    y = data["lulus"]
    grup = data["id_student"]
    if grup.isna().any() or y.isna().any() or set(y) != {0, 1}:
        raise ValueError("ID mahasiswa harus lengkap dan target lulus harus berisi kelas 0 dan 1.")
    latih, uji = next(buat_split(x, y, grup, SEED))
    return x, y, grup, latih, uji


def ukur_fit(x, y, latih, validasi, fitur, pohon, daun):
    x_latih, x_validasi = x.iloc[latih][fitur], x.iloc[validasi][fitur]
    model = buat_model(fitur, pohon, daun)
    awal = perf_counter()
    model.fit(x_latih, y.iloc[latih])
    waktu = perf_counter() - awal
    metrik, _, _ = evaluasi_model(model, x_validasi, y.iloc[validasi])
    return model, dict(metrik, waktu_fit_detik=waktu)


def validasi_jumlah_fitur(x, y, lipatan):
    ukuran = sorted({8, 10, 12, 20, x.shape[1]}.intersection(range(1, x.shape[1] + 1)))
    hasil, peringkat = [], []
    for fold, (latih, validasi) in enumerate(lipatan, start=1):
        model, semua = ukur_fit(x, y, latih, validasi, list(x.columns), POHON_AWAL, DAUN_AWAL)
        urutan = list(kepentingan_fitur(model).index)
        peringkat.append(urutan)
        for jumlah in ukuran:
            if jumlah == x.shape[1]:
                metrik = semua
            else:
                _, metrik = ukur_fit(x, y, latih, validasi, urutan[:jumlah], POHON_AWAL, DAUN_AWAL)
            hasil.append(dict(metrik, fitur=jumlah, fold=fold))
        print(f"Seleksi jumlah fitur · fold {fold}/{len(lipatan)}", flush=True)
    return pd.DataFrame(hasil), peringkat


def validasi_parameter(x, y, lipatan, peringkat, jumlah, cv_fitur):
    hasil = cv_fitur.loc[cv_fitur["fitur"] == jumlah].assign(
        n_estimators=POHON_AWAL, min_samples_leaf=DAUN_AWAL,
    ).to_dict("records")
    kombinasi = [
        (pohon, daun) for pohon in KANDIDAT_POHON for daun in KANDIDAT_DAUN
        if (pohon, daun) != (POHON_AWAL, DAUN_AWAL)
    ]
    for fold, ((latih, validasi), urutan) in enumerate(zip(lipatan, peringkat, strict=True), start=1):
        fitur = list(x.columns) if jumlah == x.shape[1] else urutan[:jumlah]
        for pohon, daun in kombinasi:
            _, metrik = ukur_fit(x, y, latih, validasi, fitur, pohon, daun)
            hasil.append(dict(metrik, fitur=jumlah, fold=fold, n_estimators=pohon, min_samples_leaf=daun))
        print(f"Tuning parameter · fold {fold}/{len(lipatan)}", flush=True)
    return pd.DataFrame(hasil)


def ringkas_cv(cv, indeks):
    grup = cv.groupby(indeks)
    metrik = ["balanced_accuracy", "accuracy", "recall_risiko", "roc_auc", "waktu_fit_detik"]
    ringkasan = grup[metrik].mean()
    ringkasan["std_balanced_accuracy"] = grup["balanced_accuracy"].std(ddof=0)
    return ringkasan


def bandingkan_konfigurasi(x, y, grup):
    lipatan = [
        bagian for ulangan in range(ULANGAN)
        for bagian in buat_split(x, y, grup, SEED + 1 + ulangan)
    ]
    cv_fitur, peringkat = validasi_jumlah_fitur(x, y, lipatan)
    ringkasan_fitur = ringkas_cv(cv_fitur, "fitur")
    skor = ringkasan_fitur["balanced_accuracy"]
    jumlah = int(skor[skor >= skor.max() - TOLERANSI_BALANCED_ACCURACY].index.min())
    cv_parameter = validasi_parameter(x, y, lipatan, peringkat, jumlah, cv_fitur)
    ringkasan_parameter = ringkas_cv(cv_parameter, ["n_estimators", "min_samples_leaf"])
    pohon, daun = max(
        ringkasan_parameter.index,
        key=lambda k: (ringkasan_parameter.loc[k, "balanced_accuracy"], -k[0], k[1]),
    )
    return ringkasan_fitur, ringkasan_parameter, jumlah, int(pohon), int(daun)


def latih_model_akhir(x_latih, y_latih, jumlah, pohon, daun):
    fitur = list(x_latih.columns)
    if jumlah < len(fitur):
        pemeringkat = buat_model(fitur, POHON_AWAL, DAUN_AWAL).fit(x_latih, y_latih)
        fitur = list(kepentingan_fitur(pemeringkat).index[:jumlah])
    return buat_model(fitur, pohon, daun).fit(x_latih[fitur], y_latih)


def contoh_input(model, x_latih, y_latih):
    fitur = list(model.feature_names_in_)
    kandidat = x_latih[fitur].dropna()
    prediksi = model.predict(kandidat)
    probabilitas = model.predict_proba(kandidat)
    hasil = {}
    for kelas, label in LABEL.items():
        posisi = np.flatnonzero((y_latih.loc[kandidat.index].to_numpy() == kelas) & (prediksi == kelas))
        if not posisi.size:
            raise ValueError(f"Contoh lengkap dengan prediksi benar untuk kelas {label} tidak ditemukan.")
        peluang = probabilitas[posisi, list(model.classes_).index(kelas)]
        terpilih = posisi[np.abs(peluang - np.median(peluang)).argmin()]
        hasil[label] = json.loads(kandidat.iloc[[terpilih]].to_json(orient="records", double_precision=15))[0]
    return hasil


def buat_paket(model, x_latih, y_latih, metrik):
    fitur = list(model.feature_names_in_)
    forest = model.named_steps["random_forest"]
    return {
        "model": model,
        "features": fitur,
        "deskripsi_fitur": {nama: deskripsi_fitur(nama) for nama in fitur},
        "contoh_input": contoh_input(model, x_latih, y_latih),
        "metode": "Random Forest",
        "hari_prediksi": HARI_PREDIKSI,
        "parameter": {nama: getattr(forest, nama) for nama in ("n_estimators", "min_samples_leaf", "max_features", "class_weight")},
        "metrik_testing": dict(metrik, f1=metrik["f1_lulus"]),
        "sklearn_version": sklearn.__version__,
    }


def prediksi_contoh(paket):
    input_contoh = pd.DataFrame.from_dict(paket["contoh_input"], orient="index")[paket["features"]]
    model = paket["model"]
    probabilitas = model.predict_proba(input_contoh)
    hasil = pd.DataFrame(probabilitas, index=input_contoh.index, columns=[f"P({LABEL[k]})" for k in model.classes_])
    hasil.insert(0, "prediksi", [LABEL[k] for k in model.predict(input_contoh)])
    np.testing.assert_array_equal(hasil["prediksi"], hasil.index)
    return hasil


def format_cv(ringkasan):
    tabel = pd.DataFrame({
        "Balanced acc ± SD (%)": [
            f"{100*rata:.2f} ± {100*sd:.2f}"
            for rata, sd in zip(ringkasan.balanced_accuracy, ringkasan.std_balanced_accuracy, strict=True)
        ],
        "Akurasi (%)": (100 * ringkasan.accuracy).round(2),
        "Recall risiko (%)": (100 * ringkasan.recall_risiko).round(2),
        "ROC-AUC (%)": (100 * ringkasan.roc_auc).round(2),
        "Fit (detik/fold)": ringkasan.waktu_fit_detik.round(3),
    }, index=ringkasan.index)
    return tabel


def kesimpulan(ringkasan_fitur, paket, confusion):
    jumlah = len(paket["features"])
    skor = ringkasan_fitur["balanced_accuracy"]
    metrik = paket["metrik_testing"]
    return (
        f"{jumlah} dari {skor.index.max()} fitur terpilih "
        f"dengan balanced accuracy CV {100*skor.loc[jumlah]:.2f}%, berselisih "
        f"{100*(skor.max() - skor.loc[jumlah]):.2f} poin persentase dari skor tertinggi. "
        f"Pada uji terpisah, balanced accuracy mencapai {100*metrik['balanced_accuracy']:.2f}%. "
        f"Model mendeteksi {confusion[0, 0]} dari {confusion[0].sum()} kasus tidak lulus "
        f"(recall {100*metrik['recall_risiko']:.2f}%), dengan {confusion[0, 1]} kasus terlewat "
        f"dan {confusion[1, 0]} peringatan keliru."
    )


def jadikan_laporan(ringkasan_fitur, ringkasan_parameter, paket, baseline, confusion, contoh, y, grup, latih, uji):
    param = paket["parameter"]
    metrik = {nama: paket["metrik_testing"][nama] for nama in baseline}
    perbandingan = 100 * pd.DataFrame({"Random Forest (%)": metrik, "Baseline mayoritas (%)": baseline})
    fitur = [f"  {nama}: {paket['deskripsi_fitur'][nama]}" for nama in paket["features"]]
    contoh = contoh.to_string(float_format=lambda nilai: f"{nilai:.4f}")
    baris = [
        "Random Forest untuk prediksi kelulusan mata kuliah",
        "",
        f"OULAD hari ke-{HARI_PREDIKSI} · {len(y)} baris · {grup.nunique()} mahasiswa",
        "Target 0 = tidak lulus (Fail/Withdrawn), 1 = lulus (Pass/Distinction).",
        f"Pengembangan {len(latih)} baris, {grup.iloc[latih].nunique()} mahasiswa.",
        f"Uji terpisah {len(uji)} baris, {grup.iloc[uji].nunique()} mahasiswa.",
        f"Validasi silang {LIPATAN} fold × {ULANGAN} ulangan, dengan stratifikasi dan pengelompokan ID mahasiswa.",
        "Peringkat fitur dan preprocessing dipelajari pada data latih setiap fold.",
        "",
        f"Seleksi jumlah fitur ({POHON_AWAL} pohon, min_samples_leaf={DAUN_AWAL})",
        f"Pilih jumlah fitur terkecil dalam {100*TOLERANSI_BALANCED_ACCURACY:.1f} poin persentase dari skor terbaik.",
        format_cv(ringkasan_fitur).to_string(),
        "Waktu fit adalah rerata per fold untuk pipeline kandidat, di luar tahap pemeringkatan fitur.",
        "",
        f"Tuning parameter pada {len(fitur)} fitur terpilih, dengan ranking dan fold yang sama",
        format_cv(ringkasan_parameter).to_string(),
        f"Model akhir · {param['n_estimators']} pohon · min_samples_leaf={param['min_samples_leaf']}.",
        "",
        "Hasil data uji terpisah",
        perbandingan.to_string(float_format=lambda nilai: f"{nilai:.2f}"),
        "",
        "Confusion matrix (baris aktual, kolom prediksi; urutan tidak lulus, lulus)",
        str(confusion),
        "",
        "Kesimpulan",
        kesimpulan(ringkasan_fitur, paket, confusion),
        "Evaluasi mengukur generalisasi ke mahasiswa lain dalam dataset yang sama.",
        "",
        "Kolom input dan definisi",
        *fitur,
        "",
        "Dua contoh hasil prediksi dari model yang dimuat ulang",
        contoh,
        "Contoh diambil dari data pengembangan tanpa ID mahasiswa. Nilai input tersedia di paket model.",
        "",
        "model_random_forest.sav: paket untuk loader yang membaca loaded['model'] dan loaded['features'].",
        "random_forest.sav: pipeline untuk loader yang memanggil joblib.load(...).predict(...).",
        "Kolom probabilitas mengikuti urutan model.classes_. Metrik f1 pada paket memakai kelas lulus.",
        "",
        f"scikit-learn {sklearn.__version__}, pandas {pd.__version__}, NumPy {np.__version__}, joblib {joblib.__version__}.",
        "Jalankan dengan versi paket di requirements-modeling.txt untuk mereproduksi model.",
        "",
    ]
    return "\n".join(isi.rstrip() for isi in baris)


def simpan_hasil(folder, paket, x_uji, y_uji, ringkasan_fitur, ringkasan_parameter, y, grup, latih, uji):
    folder.mkdir(parents=True, exist_ok=True)
    model = paket["model"]
    x_uji = x_uji[paket["features"]]
    _, prediksi, probabilitas = evaluasi_model(model, x_uji, y_uji)
    prediksi_baseline = np.full(len(uji), int(y.iloc[latih].mode().iloc[0]))
    baseline = hitung_metrik(y_uji, prediksi_baseline, prediksi_baseline == 0)
    confusion = confusion_matrix(y_uji, prediksi, labels=[0, 1])

    with TemporaryDirectory(dir=folder) as sementara:
        sementara = Path(sementara)
        p_pipeline = sementara / "random_forest.sav"
        p_paket = sementara / "model_random_forest.sav"
        p_laporan = sementara / "hasil_evaluasi.txt"
        joblib.dump(model, p_pipeline, compress=3)
        joblib.dump(paket, p_paket, compress=3)
        paket_dimuat = joblib.load(p_paket)
        for dimuat in (joblib.load(p_pipeline), paket_dimuat["model"]):
            np.testing.assert_array_equal(dimuat.predict(x_uji), prediksi)
            np.testing.assert_allclose(dimuat.predict_proba(x_uji), probabilitas)
        contoh = prediksi_contoh(paket_dimuat)
        laporan = jadikan_laporan(
            ringkasan_fitur, ringkasan_parameter, paket, baseline, confusion, contoh, y, grup, latih, uji,
        )
        p_laporan.write_text(laporan, encoding="utf-8")
        for berkas in (p_pipeline, p_paket, p_laporan):
            berkas.replace(folder / berkas.name)
    return laporan, baseline, confusion, contoh


def main():
    folder = Path(__file__).resolve().parent
    data = pd.read_csv(folder.parent / NAMA_CSV)
    x, y, grup, latih, uji = siapkan_data(data)
    x_latih, y_latih = x.iloc[latih], y.iloc[latih]
    cv_fitur, cv_parameter, jumlah, pohon, daun = bandingkan_konfigurasi(x_latih, y_latih, grup.iloc[latih])
    model = latih_model_akhir(x_latih, y_latih, jumlah, pohon, daun)
    metrik, _, _ = evaluasi_model(model, x.iloc[uji][list(model.feature_names_in_)], y.iloc[uji])
    paket = buat_paket(model, x_latih, y_latih, metrik)
    laporan, _, _, _ = simpan_hasil(folder, paket, x.iloc[uji], y.iloc[uji], cv_fitur, cv_parameter, y, grup, latih, uji)
    print(laporan)


if __name__ == "__main__":
    main()
