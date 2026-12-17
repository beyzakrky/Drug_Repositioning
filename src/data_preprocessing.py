"""
Adım 2: Veri hazırlama

Ham FDataset'i temiz, tek tip formata çevirir ve deneylerde kullanılacak
10-fold çapraz doğrulama bölmelerini bir kez üretip kaydeder.

Çalıştırma (proje kökünden):
    python src/data_preprocessing.py

Çıktılar (data/processed/):
    drug_sim.npy, disease_sim.npy   593x593 ve 313x313 benzerlik matrisleri
    assoc.npy                       593x313 (ilaç x hastalık) ikili matris, uint8
    drug_index.csv, disease_index.csv   satır no <-> kimlik tablosu (MoA adımında doldurulacak)
    splits_10fold.npz               tüm pozitif/negatif çiftlerin fold atamaları
    preprocessing_summary.json      özet istatistikler

Sonraki adımlarda (build_graphs.py, train_*.py) şu fonksiyon kullanılmalı:
    from data_preprocessing import load_fold
    fold = load_fold(0)
"""

import json

import numpy as np
import pandas as pd

from common import (
    N_FOLDS,
    PROCESSED_DIR,
    RAW_DIR,
    RAW_FILES,
    SEED,
    read_matrix,
)


# ---------------------------------------------------------------------------
# 1) Okuma ve temizleme
# ---------------------------------------------------------------------------
def load_oriented_raw():
    """Ham dosyaları okur ve ilişki matrisini (ilaç x hastalık) yönüne getirir."""
    drug_sim = read_matrix(RAW_DIR / RAW_FILES["drug_sim"])
    disease_sim = read_matrix(RAW_DIR / RAW_FILES["disease_sim"])
    assoc = read_matrix(RAW_DIR / RAW_FILES["assoc"])

    n_drugs, n_diseases = drug_sim.shape[0], disease_sim.shape[0]

    if assoc.shape == (n_drugs, n_diseases):
        transposed = False
    elif assoc.shape == (n_diseases, n_drugs):
        # Bu veri setinde DiDrA.csv (hastalık x ilaç) geliyor; transpoze ediyoruz.
        assoc = assoc.T
        transposed = True
    else:
        raise ValueError(
            f"DiDrA.csv boyutu {assoc.shape}, benzerlik matrisleriyle uyuşmuyor "
            f"(ilaç={n_drugs}, hastalık={n_diseases})"
        )

    assoc = assoc.astype(np.uint8)
    assert set(np.unique(assoc).tolist()) <= {0, 1}, "İlişki matrisi ikili değil"
    return drug_sim, disease_sim, assoc, transposed


def clean_similarity(S):
    """Benzerlik matrisini garantiye alır: simetrik, [0,1] aralığında, köşegen = 1.

    Mevcut veri zaten temiz; bu adım yalnızca savunma amaçlı ve ne kadar
    değişiklik yaptığını döndürür (0 ise veri olduğu gibi kalmıştır).
    """
    cleaned = (S + S.T) / 2.0
    cleaned = np.clip(cleaned, 0.0, 1.0)
    np.fill_diagonal(cleaned, 1.0)
    return cleaned, float(np.abs(cleaned - S).max())


def keep_existing_ids(new_table, path, columns):
    """Daha önce doldurulmuş kimlik sütunlarını (örn. drugbank_id) korur.

    Bu betik yeniden çalıştırıldığında attach_ids.py'nin yazdığı kimlikler silinmesin diye.
    """
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        if len(old) == len(new_table):
            for column in columns:
                if column in old.columns:
                    new_table[column] = old[column].values
    return new_table


# ---------------------------------------------------------------------------
# 2) Çapraz doğrulama bölmeleri
# ---------------------------------------------------------------------------
def make_splits(assoc, n_folds=N_FOLDS, seed=SEED):
    """Tüm (ilaç, hastalık) çiftlerini n_folds parçaya böler.

    Protokol (DDA literatüründe yaygın 10-fold CV):
      - Her bilinen ilişki (pozitif) tam bir fold'a atanır.
      - Her bilinmeyen çift (negatif/etiketsiz) tam bir fold'a atanır.
      - Fold k test iken: test = fold k'nin pozitifleri + negatifleri,
        eğitim = diğer fold'ların pozitifleri + negatifleri.
    Atamaları kaydetmek, tüm modellerin (baseline, SSL, ...) AYNI bölmelerle
    karşılaştırılmasını sağlar.
    """
    rng = np.random.default_rng(seed)
    pos_pairs = np.argwhere(assoc == 1)  # her satır: [ilaç_idx, hastalık_idx]
    neg_pairs = np.argwhere(assoc == 0)

    def balanced_assignment(n_items):
        # Fold boyutları en fazla 1 fark eder, sonra karıştırılır.
        folds = np.arange(n_items) % n_folds
        rng.shuffle(folds)
        return folds

    pos_fold = balanced_assignment(len(pos_pairs))
    neg_fold = balanced_assignment(len(neg_pairs))

    # Tutarlılık kontrolleri
    assert len(pos_pairs) + len(neg_pairs) == assoc.size
    assert set(pos_fold.tolist()) == set(range(n_folds))

    return {
        "pos_pairs": pos_pairs.astype(np.int32),
        "pos_fold": pos_fold.astype(np.int8),
        "neg_pairs": neg_pairs.astype(np.int32),
        "neg_fold": neg_fold.astype(np.int8),
    }


def load_fold(fold, processed_dir=PROCESSED_DIR):
    """Belirli bir fold için eğitim/test verisini döndürür.

    ÖNEMLİ (veri sızıntısı önleme): train_assoc içinde test pozitifleri 0'a
    çekilmiştir. Grafı (build_graphs.py) MUTLAKA train_assoc'tan kurun;
    orijinal assoc'tan kurarsanız model test ilişkilerini "görmüş" olur
    ve sonuçlar gerçekçi olmaz.
    """
    splits = np.load(processed_dir / "splits_10fold.npz")
    assoc = np.load(processed_dir / "assoc.npy")

    is_test_pos = splits["pos_fold"] == fold
    is_test_neg = splits["neg_fold"] == fold
    test_pos = splits["pos_pairs"][is_test_pos]

    train_assoc = assoc.copy()
    train_assoc[test_pos[:, 0], test_pos[:, 1]] = 0

    return {
        "drug_sim": np.load(processed_dir / "drug_sim.npy"),
        "disease_sim": np.load(processed_dir / "disease_sim.npy"),
        "train_assoc": train_assoc,
        "train_pos": splits["pos_pairs"][~is_test_pos],
        "train_neg": splits["neg_pairs"][~is_test_neg],
        "test_pos": test_pos,
        "test_neg": splits["neg_pairs"][is_test_neg],
    }


# ---------------------------------------------------------------------------
# 3) Ana akış
# ---------------------------------------------------------------------------
def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Ham veri okunuyor ===")
    drug_sim, disease_sim, assoc, transposed = load_oriented_raw()
    n_drugs, n_diseases = assoc.shape
    print(f"İlaç sayısı: {n_drugs} | Hastalık sayısı: {n_diseases}")
    if transposed:
        print("DiDrA.csv hastalık x ilaç geldiği için transpoze edildi -> ilaç x hastalık")

    drug_sim, drug_change = clean_similarity(drug_sim)
    disease_sim, disease_change = clean_similarity(disease_sim)
    print(f"Benzerlik temizleme: en büyük değişiklik ilaç={drug_change:.2e}, "
          f"hastalık={disease_change:.2e}")

    # Kimlik tabloları: şimdilik yer tutucu. DrugBank ID / ilaç adı bulunduğunda
    # ilgili sütunlar doldurulacak (extract_moa_embeddings.py bunlara ihtiyaç duyar).
    drug_index = pd.DataFrame({
        "idx": np.arange(n_drugs),
        "placeholder_id": [f"drug_{i:03d}" for i in range(n_drugs)],
        "drugbank_id": "",
        "name": "",
        "degree": assoc.sum(axis=1),
    })
    disease_index = pd.DataFrame({
        "idx": np.arange(n_diseases),
        "placeholder_id": [f"disease_{i:03d}" for i in range(n_diseases)],
        "omim_id": "",
        "name": "",
        "degree": assoc.sum(axis=0),
    })

    drug_index = keep_existing_ids(drug_index, PROCESSED_DIR / "drug_index.csv", ["drugbank_id", "name"])
    disease_index = keep_existing_ids(disease_index, PROCESSED_DIR / "disease_index.csv", ["omim_id", "name"])

    print("\n=== 10-fold bölmeler üretiliyor ===")
    splits = make_splits(assoc)

    fold_rows = []
    for k in range(N_FOLDS):
        test_pos = splits["pos_pairs"][splits["pos_fold"] == k]
        train_assoc = assoc.copy()
        train_assoc[test_pos[:, 0], test_pos[:, 1]] = 0
        fold_rows.append({
            "fold": k,
            "test_pos": int(len(test_pos)),
            "test_neg": int((splits["neg_fold"] == k).sum()),
            # Eğitimde hiç ilişkisi kalmayan düğümler (bu fold'da "soğuk başlangıç")
            "drugs_without_train_assoc": int((train_assoc.sum(axis=1) == 0).sum()),
            "diseases_without_train_assoc": int((train_assoc.sum(axis=0) == 0).sum()),
        })
    fold_table = pd.DataFrame(fold_rows)
    print(fold_table.to_string(index=False))

    # Kaydet
    np.save(PROCESSED_DIR / "drug_sim.npy", drug_sim)
    np.save(PROCESSED_DIR / "disease_sim.npy", disease_sim)
    np.save(PROCESSED_DIR / "assoc.npy", assoc)
    np.savez_compressed(PROCESSED_DIR / "splits_10fold.npz", **splits)
    drug_index.to_csv(PROCESSED_DIR / "drug_index.csv", index=False, encoding="utf-8")
    disease_index.to_csv(PROCESSED_DIR / "disease_index.csv", index=False, encoding="utf-8")

    summary = {
        "seed": SEED,
        "n_folds": N_FOLDS,
        "n_drugs": int(n_drugs),
        "n_diseases": int(n_diseases),
        "n_positive": int(assoc.sum()),
        "n_negative_unlabeled": int(assoc.size - assoc.sum()),
        "assoc_was_transposed": bool(transposed),
        "folds": fold_rows,
    }
    with open(PROCESSED_DIR / "preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nKaydedilen dosyalar:")
    for path in sorted(PROCESSED_DIR.iterdir()):
        print(f"  {path.name:30s} {path.stat().st_size / 1024:10.1f} KB")


if __name__ == "__main__":
    main()
