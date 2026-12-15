"""
Adım 1: Ham veri doğrulama (FDataset)

Ham CSV dosyalarının beklenen yapıda olup olmadığını kontrol eder ve
bir rapor üretir. Hiçbir veriyi DEĞİŞTİRMEZ; düzeltmeler data_preprocessing.py'dedir.

Çalıştırma (proje kökünden):
    python src/data_validation.py

Çıktı:
    - Konsolda [OK] / [BILGI] / [UYARI] / [HATA] satırları
    - data/interim/validation_report.json
    - Kritik hata varsa çıkış kodu 1
"""

import json
import sys

import numpy as np

from common import (
    EXPECTED_N_ASSOC,
    EXPECTED_N_DISEASES,
    EXPECTED_N_DRUGS,
    INTERIM_DIR,
    RAW_DIR,
    RAW_FILES,
    read_matrix,
)


class Report:
    """Kontrol sonuçlarını hem ekrana yazar hem de JSON için biriktirir."""

    def __init__(self):
        self.items = []

    def _add(self, level, message):
        self.items.append({"level": level, "message": message})
        print(f"  [{level}] {message}")

    def ok(self, message):
        self._add("OK", message)

    def info(self, message):
        self._add("BILGI", message)

    def warn(self, message):
        self._add("UYARI", message)

    def error(self, message):
        self._add("HATA", message)

    def count(self, level):
        return sum(1 for item in self.items if item["level"] == level)


def check_similarity(S, name, report):
    """Benzerlik matrisi: kare mi, sonlu mu, simetrik mi, [0,1] aralığında mı?"""
    print(f"\n--- {name} ---")
    n_rows, n_cols = S.shape

    if n_rows != n_cols:
        report.error(f"Matris kare değil: {S.shape}")
        return
    report.ok(f"Kare matris: {n_rows} x {n_cols}")

    if not np.isfinite(S).all():
        report.error("NaN veya sonsuz değer var")
        return
    report.ok("Tüm değerler sonlu (NaN/inf yok)")

    symmetry_error = float(np.abs(S - S.T).max())
    if symmetry_error > 1e-8:
        report.warn(f"Matris simetrik değil (en büyük fark: {symmetry_error:.6f})")
    else:
        report.ok("Matris simetrik")

    diagonal = np.diag(S)
    if np.allclose(diagonal, 1.0):
        report.ok("Köşegen (kendi kendine benzerlik) hep 1")
    else:
        report.warn(f"Köşegen 1 değil: min={diagonal.min():.4f}, max={diagonal.max():.4f}")

    low, high = float(S.min()), float(S.max())
    if low >= 0.0 and high <= 1.0:
        report.ok(f"Değer aralığı [0, 1] içinde (min={low:.4f}, max={high:.4f})")
    else:
        report.warn(f"Değerler [0, 1] dışında (min={low:.4f}, max={high:.4f})")

    # Köşegen hariç değerlere bak: kenar yoğunluğu ve izole düğümler
    off_diagonal = S - np.diag(diagonal)
    mask = ~np.eye(n_rows, dtype=bool)
    zero_ratio = float((S[mask] == 0).mean())
    isolated = int((off_diagonal.sum(axis=1) == 0).sum())
    report.info(f"Köşegen dışı sıfır oranı: {zero_ratio:.3f}")
    report.info(f"Köşegen dışı ortalama benzerlik: {float(S[mask].mean()):.4f}")
    if isolated > 0:
        report.warn(f"{isolated} düğümün başka hiçbir düğümle benzerliği yok (izole)")
    else:
        report.ok("İzole düğüm yok")


def check_association(A, n_drugs, n_diseases, report):
    """İlaç-hastalık ilişki matrisi: ikili mi, yönü doğru mu, ne kadar seyrek?

    Dönüş: ("drug_x_disease" | "disease_x_drug" | "unknown", istatistik sözlüğü)
    """
    print("\n--- Drug-Disease association (DiDrA.csv) ---")
    stats = {}

    if not np.isfinite(A).all():
        report.error("NaN veya sonsuz değer var")
        return "unknown", stats

    unique_values = set(np.unique(A).tolist())
    if unique_values <= {0.0, 1.0}:
        report.ok("Matris ikili (yalnızca 0 ve 1)")
    else:
        report.error(f"Beklenmeyen değerler var: {sorted(unique_values)[:10]}")
        return "unknown", stats

    # Yön kontrolü: benzerlik matrislerinin boyutlarıyla karşılaştırıyoruz.
    if A.shape == (n_drugs, n_diseases):
        orientation = "drug_x_disease"
        report.ok(f"Yön: satır=ilaç, sütun=hastalık {A.shape}")
        M = A
    elif A.shape == (n_diseases, n_drugs):
        orientation = "disease_x_drug"
        report.warn(
            f"Matris {A.shape} boyutunda: satır=HASTALIK, sütun=İLAÇ. "
            f"FDataset README'si {n_drugs}x{n_diseases} (ilaç x hastalık) diyor. "
            "data_preprocessing.py bunu otomatik transpoze eder."
        )
        M = A.T
    else:
        report.error(
            f"Boyut {A.shape}, benzerlik matrisleriyle uyuşmuyor "
            f"(ilaç={n_drugs}, hastalık={n_diseases})"
        )
        return "unknown", stats

    n_pos = int(M.sum())
    density = float(M.mean())
    if n_pos == EXPECTED_N_ASSOC:
        report.ok(f"Bilinen ilişki sayısı README ile aynı: {n_pos}")
    else:
        report.warn(f"Bilinen ilişki sayısı {n_pos}, README'de {EXPECTED_N_ASSOC}")
    report.info(f"Yoğunluk: {density:.4%} (yani %{(1 - density) * 100:.2f} seyrek)")

    drug_degree = M.sum(axis=1)
    disease_degree = M.sum(axis=0)
    report.info(
        f"İlaç başına ilişki   -> min={int(drug_degree.min())}, "
        f"medyan={float(np.median(drug_degree)):.0f}, max={int(drug_degree.max())}"
    )
    report.info(
        f"Hastalık başına ilişki -> min={int(disease_degree.min())}, "
        f"medyan={float(np.median(disease_degree)):.0f}, max={int(disease_degree.max())}"
    )

    for label, degree in (("ilaç", drug_degree), ("hastalık", disease_degree)):
        n_zero = int((degree == 0).sum())
        if n_zero:
            report.warn(f"Hiç ilişkisi olmayan {label} sayısı: {n_zero}")
        else:
            report.ok(f"Hiç ilişkisi olmayan {label} yok")

    # RQ2 (seyrek ilişkiler) için faydalı: kaç ilacın yalnızca 1-2 ilişkisi var?
    report.info(f"Yalnızca 1 ilişkisi olan ilaç sayısı: {int((drug_degree == 1).sum())}")
    report.info(f"Yalnızca 1-2 ilişkisi olan ilaç sayısı: {int((drug_degree <= 2).sum())}")

    stats = {
        "n_positive": n_pos,
        "density": density,
        "drug_degree_min": int(drug_degree.min()),
        "drug_degree_median": float(np.median(drug_degree)),
        "drug_degree_max": int(drug_degree.max()),
        "disease_degree_min": int(disease_degree.min()),
        "disease_degree_median": float(np.median(disease_degree)),
        "disease_degree_max": int(disease_degree.max()),
    }
    return orientation, stats


def main():
    print("Veri klasörü:", RAW_DIR)
    if not RAW_DIR.exists():
        print(f"[HATA] Veri klasörü bulunamadı: {RAW_DIR}")
        sys.exit(1)

    report = Report()
    matrices = {}

    # 1) Dosyaları oku
    print("\n=== Dosyalar okunuyor ===")
    for key, filename in RAW_FILES.items():
        path = RAW_DIR / filename
        try:
            matrices[key] = read_matrix(path)
            report.ok(f"{filename} okundu, boyut: {matrices[key].shape}")
        except (FileNotFoundError, ValueError) as exc:
            report.error(f"{filename} okunamadı: {exc}")

    if len(matrices) < len(RAW_FILES):
        print("\nEksik/bozuk dosya var, ileri kontroller yapılamıyor.")
        sys.exit(1)

    drug_sim = matrices["drug_sim"]
    disease_sim = matrices["disease_sim"]
    assoc = matrices["assoc"]

    # 2) Benzerlik matrisleri
    check_similarity(drug_sim, "Drug similarity (DrugSim.csv)", report)
    check_similarity(disease_sim, "Disease similarity (DiseaseSim.csv)", report)

    # 3) Beklenen boyutlar (README ile)
    print("\n--- README ile boyut karşılaştırması ---")
    n_drugs, n_diseases = drug_sim.shape[0], disease_sim.shape[0]
    if (n_drugs, n_diseases) == (EXPECTED_N_DRUGS, EXPECTED_N_DISEASES):
        report.ok(f"İlaç={n_drugs}, hastalık={n_diseases} (README ile aynı)")
    else:
        report.warn(
            f"İlaç={n_drugs}, hastalık={n_diseases}; README'de "
            f"{EXPECTED_N_DRUGS} ve {EXPECTED_N_DISEASES}"
        )

    # 4) İlişki matrisi
    orientation, assoc_stats = check_association(assoc, n_drugs, n_diseases, report)

    # 5) Özet ve JSON rapor
    n_ok, n_warn, n_err = report.count("OK"), report.count("UYARI"), report.count("HATA")
    print("\n=== ÖZET ===")
    print(f"OK: {n_ok} | UYARI: {n_warn} | HATA: {n_err}")

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    report_path = INTERIM_DIR / "validation_report.json"
    payload = {
        "shapes": {key: list(value.shape) for key, value in matrices.items()},
        "association_orientation": orientation,
        "association_stats": assoc_stats,
        "counts": {"ok": n_ok, "warning": n_warn, "error": n_err},
        "items": report.items,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("Rapor kaydedildi:", report_path)

    if n_err:
        print("Kritik hatalar var; düzeltmeden sonraki adıma geçmeyin.")
        sys.exit(1)
    if n_warn:
        print("Uyarılar var; yukarıdaki [UYARI] satırlarını okuyun.")


if __name__ == "__main__":
    main()