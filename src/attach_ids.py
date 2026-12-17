"""
Adım 4a: İlaç ve hastalık kimliklerini (DrugBank ID vb.) veriye bağlama

Bizim CSV'lerde yalnızca satır sırası var. stanscofi'nin "Gottlieb" veri seti aynı
veriyi kimliklerle birlikte sunuyor. Bu betik, kimlikleri bağlamadan ÖNCE iki
veri setinin gerçekten aynı olduğunu doğrular:
  - ilişki matrisi birebir aynı mı?
  - ilaç ve hastalık benzerlik matrisleri aynı mı?
Sıra farklıysa benzerlik matrislerinden doğru eşleşmeyi bulur ve ilişki matrisiyle
tekrar doğrular. Doğrulama geçmezse HİÇBİR dosyaya yazmaz.

ADIM 1 - stanscofi ortamında (ayrı sanal ortamınızda) şu kodu çalıştırıp dosyaları
         data/raw/stanscofi_export/ klasörüne koyun:

    import stanscofi.utils
    args = stanscofi.utils.load_dataset("Gottlieb", save_folder="datasets/")
    args["ratings"].to_csv("ratings.csv")   # satır = ilaç ID, sütun = hastalık ID
    args["items"].to_csv("items.csv")
    args["users"].to_csv("users.csv")

ADIM 2 - proje ortamında (proje kökünden):
    python src/attach_ids.py

Çıktı: data/processed/drug_index.csv (drugbank_id) ve disease_index.csv (omim_id) dolar,
       data/processed/id_mapping_report.json yazılır.
"""

import json
import sys

import numpy as np
import pandas as pd

from common import PROCESSED_DIR, RAW_DIR

EXPORT_DIR = RAW_DIR.parent / "stanscofi_export"
DECIMALS = 4  # eşleştirmede benzerlik değerleri bu hassasiyette karşılaştırılır


def read_export(name):
    path = EXPORT_DIR / name
    if not path.exists():
        raise SystemExit(f"[HATA] {path} bulunamadı. Dosyanın başındaki ADIM 1'i yapın.")
    return pd.read_csv(path, index_col=0)


def fingerprints(S):
    """Her satırın sıralı değerleri: satır/sütun sırasından bağımsız bir 'parmak izi'."""
    return [tuple(np.round(np.sort(row), DECIMALS)) for row in S]


def match_by_similarity(ours, theirs):
    """ours[i] satırına karşılık gelen theirs[j] satırının indeksi j'yi bulur. Belirsizse None."""
    lookup = {}
    for j, fp in enumerate(fingerprints(theirs)):
        lookup.setdefault(fp, []).append(j)
    perm = []
    for fp in fingerprints(ours):
        candidates = lookup.get(fp, [])
        if len(candidates) != 1:        # 0 = eşleşme yok, >1 = belirsiz
            return None
        perm.append(candidates[0])
    return perm if len(set(perm)) == len(perm) else None


def match_drugs(S_ours, S_theirs, A, R, q):
    """İlaç eşleşmesi: (permütasyon, hata_mesajı). Başarısızsa permütasyon None.

    Bazı ilaçların benzerlik satırları birbirinin aynı olabilir (gerçek veride 57 ilaç).
    Bu yüzden anahtar = (sıralı benzerlik satırı, ilişki satırı). Hâlâ belirsiz kalanlar,
    zaten eşleşmiş ilaçlara göre benzerlik KONUMLARIYLA ayrıştırılır.
    Tamamen ayırt edilemeyen ilaçlar varsa tahmin yürütmez, hata verir.
    """
    n = S_ours.shape[0]
    fp_o, fp_t = fingerprints(S_ours), fingerprints(S_theirs)
    groups_o, groups_t = {}, {}
    for i in range(n):
        groups_o.setdefault((fp_o[i], tuple(A[i])), []).append(i)
    for j in range(n):
        groups_t.setdefault((fp_t[j], tuple(R[j, q])), []).append(j)

    mapping, pending = {}, []
    for key, ours in groups_o.items():
        theirs = groups_t.get(key, [])
        if len(theirs) != len(ours):
            return None, "bazı ilaçların benzerlik/ilişki profili stanscofi'de bulunamadı"
        if len(ours) == 1:
            mapping[ours[0]] = theirs[0]
        else:
            pending.append((ours, theirs))

    progress = True
    while pending and progress:
        progress = False
        anchors_o = np.array(sorted(mapping))
        anchors_t = np.array([mapping[i] for i in anchors_o])
        still = []
        for ours, theirs in pending:
            sig_o, sig_t = {}, {}
            for i in ours:
                sig_o.setdefault(tuple(np.round(S_ours[i, anchors_o], DECIMALS)), []).append(i)
            for j in theirs:
                sig_t.setdefault(tuple(np.round(S_theirs[j, anchors_t], DECIMALS)), []).append(j)
            for sig, group_o in sig_o.items():
                group_t = sig_t.get(sig, [])
                if len(group_t) != len(group_o):
                    return None, "ilaç konumları eşleşmiyor"
                if len(group_o) == 1:
                    mapping[group_o[0]] = group_t[0]
                    progress = True
                else:
                    still.append((group_o, group_t))
        pending = still

    if pending:
        twins = sorted(i for group, _ in pending for i in group)
        return None, (f"{len(twins)} ilaç hiçbir şekilde ayırt edilemiyor (satır indeksleri: {twins[:10]}...). "
                      "Bunların kimlikleri tahmin edilemez")
    return [mapping[i] for i in range(n)], ""


def square_or_none(df, n, label):
    values = df.values.astype(float)
    if values.shape != (n, n):
        print(f"  [UYARI] {label} boyutu {values.shape}, ({n}, {n}) bekleniyordu; benzerlik kontrolü atlanıyor.")
        return None
    return values


def main():
    A = np.load(PROCESSED_DIR / "assoc.npy").astype(int)          # ilaç x hastalık
    drug_sim = np.load(PROCESSED_DIR / "drug_sim.npy")
    disease_sim = np.load(PROCESSED_DIR / "disease_sim.npy")
    n_drugs, n_diseases = A.shape

    ratings = read_export("ratings.csv")
    if ratings.shape == (n_diseases, n_drugs):
        print("ratings.csv hastalık x ilaç gelmiş, transpoze ediliyor.")
        ratings = ratings.T
    if ratings.shape != A.shape:
        raise SystemExit(f"[HATA] ratings boyutu {ratings.shape}, bizim ilişki matrisimiz {A.shape}.")

    R = np.rint(ratings.values.astype(float)).astype(int)
    drug_ids = [str(x) for x in ratings.index]
    disease_ids = [str(x) for x in ratings.columns]
    if len(set(drug_ids)) != n_drugs or len(set(disease_ids)) != n_diseases:
        raise SystemExit("[HATA] Kimlikler benzersiz değil.")

    items = square_or_none(read_export("items.csv"), n_drugs, "items.csv")
    users = square_or_none(read_export("users.csv"), n_diseases, "users.csv")
    print(f"\nİlişki sayısı: bizde {int(A.sum())}, stanscofi'de {int(R.sum())}")

    # --- 1) Önce "sıra aynı mı" ---
    def same(a, b):
        return b is not None and a.shape == b.shape and np.allclose(a, b, atol=1e-6)

    identity = (np.array_equal(R, A)
                and (items is None or same(drug_sim, items) or same(drug_sim, items.T))
                and (users is None or same(disease_sim, users) or same(disease_sim, users.T)))

    if identity:
        mode = "identity"
        p, q = list(range(n_drugs)), list(range(n_diseases))
        print("[OK] Sıra ve içerik birebir aynı (ilişki + benzerlik matrisleri).")
    else:
        # --- 2) Sıra farklı olabilir: benzerlik matrislerinden eşleştir, ilişkiyle doğrula ---
        print("Sıra birebir aynı değil; benzerlik matrislerinden eşleştirme deneniyor...")
        if items is None or users is None:
            raise SystemExit("[HATA] Benzerlik matrisleri olmadan eşleştirme yapılamaz.")
        q = match_by_similarity(disease_sim, users)
        if q is None:
            raise SystemExit("[HATA] Hastalık benzerlik matrisleri eşleşmiyor veya belirsiz. "
                             "Kimlikler BAĞLANMADI.")
        p, reason = match_drugs(drug_sim, items, A, R, q)
        if p is None:
            raise SystemExit(f"[HATA] İlaç eşleştirmesi yapılamadı: {reason}. Kimlikler BAĞLANMADI.")
        if not np.array_equal(R[np.ix_(p, q)], A):
            diff = int((R[np.ix_(p, q)] != A).sum())
            raise SystemExit(f"[HATA] Eşleştirme sonrası ilişki matrisi {diff} hücrede farklı. "
                             "Kimlikler BAĞLANMADI.")
        mode = "permuted"
        print("[OK] Sıra farklıydı ama eşleştirme bulundu ve ilişki matrisiyle birebir doğrulandı.")

    # --- Yaz ---
    drug_index = pd.read_csv(PROCESSED_DIR / "drug_index.csv", dtype=str, keep_default_na=False)
    disease_index = pd.read_csv(PROCESSED_DIR / "disease_index.csv", dtype=str, keep_default_na=False)
    drug_index["drugbank_id"] = [drug_ids[j] for j in p]
    disease_index["omim_id"] = [disease_ids[j] for j in q]
    drug_index.to_csv(PROCESSED_DIR / "drug_index.csv", index=False, encoding="utf-8")
    disease_index.to_csv(PROCESSED_DIR / "disease_index.csv", index=False, encoding="utf-8")

    report = {"mode": mode, "n_drugs": n_drugs, "n_diseases": n_diseases,
              "n_associations": int(A.sum()),
              "first_drugs": drug_index["drugbank_id"].head(5).tolist(),
              "first_diseases": disease_index["omim_id"].head(5).tolist()}
    with open(PROCESSED_DIR / "id_mapping_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nYazıldı: drug_index.csv ({n_drugs} DrugBank ID), disease_index.csv ({n_diseases} ID)")
    print("İlk ilaçlar:", report["first_drugs"])


if __name__ == "__main__":
    try:
        main()
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(exc.code)
            sys.exit(1)
        raise
