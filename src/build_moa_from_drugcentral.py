"""
Adım 4b-1: DrugCentral'dan MoA metni üretme (DrugBank indirmeleri kapalıyken)

Zincir:  DrugBank ID (drug_index.csv)  ->  ilaç adı (açık DrugBank tablosu)
         ->  DrugCentral'daki mekanizma (MoA) satırları  ->  kısa metin

Metin örneği:  "Inhibitor of Dihydrofolate reductase. Agonist of Beta-1 adrenergic receptor."

Girdiler:
  data/raw/moa/drug.target.interaction.tsv   DrugCentral'dan indirdiğiniz dosya
  data/processed/drug_index.csv              attach_ids.py ile DrugBank ID'leri doldurulmuş olmalı
  data/raw/moa/drugbank-slim.tsv             yoksa GitHub'dan (dhimmel/drugbank) otomatik indirilir
  data/raw/moa/name_overrides.csv            (isteğe bağlı) elle düzeltme: drugbank_id,drugcentral_name

Çıktılar:
  data/raw/moa/drug_moa.csv          extract_moa_embeddings.py'nin okuduğu dosya
  data/raw/moa/unmatched_drugs.csv   eşleşmeyen ilaçlar ve nedenleri (inceleyip override ekleyebilirsiniz)

Çalıştırma (proje kökünden):
    python src/build_moa_from_drugcentral.py

Önemli: Yalnızca MOA sütunu işaretli (1) satırlar kullanılır. Diğer satırlar bağlanma ölçümleridir,
mekanizma değildir. Metinlerde hastalık adı geçmez, bu yüzden ilaç-hastalık bilgisi sızmaz.
"""

import re
import unicodedata
import urllib.request

import pandas as pd

from common import MOA_DIR, PROCESSED_DIR

DTI_PATH = MOA_DIR / "drug.target.interaction.tsv"
NAMES_PATH = MOA_DIR / "drugbank-slim.tsv"
NAMES_URL = "https://raw.githubusercontent.com/dhimmel/drugbank/gh-pages/data/drugbank-slim.tsv"
OVERRIDES_PATH = MOA_DIR / "name_overrides.csv"

MAX_TARGETS_PER_ACTION = 8
STEREO_PREFIX = re.compile(r"^\((?:\+|-|\+/-|±|r|s|rs|e|z)\)-\s*", re.IGNORECASE)


def norm(name):
    """Karşılaştırma için ad normalizasyonu: küçük harf, boşluk düzeni."""
    text = unicodedata.normalize("NFKC", str(name)).lower().strip()
    return re.sub(r"\s+", " ", text)


def strip_stereo(name):
    """'(S)-nicardipine' -> 'nicardipine' (yalnızca parantezli stereo ön ekleri)."""
    return STEREO_PREFIX.sub("", name)


def load_drugbank_names():
    if not NAMES_PATH.exists():
        print(f"DrugBank ID-ad tablosu indiriliyor: {NAMES_URL}")
        MOA_DIR.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(NAMES_URL, NAMES_PATH)
        except Exception as exc:                       # internet yok / adres değişmiş
            raise SystemExit(
                f"[HATA] İndirilemedi ({exc}).\n"
                f"Bu adresi tarayıcıda açıp dosyayı şu yola kaydedin: {NAMES_PATH}\n{NAMES_URL}"
            )
    table = pd.read_csv(NAMES_PATH, sep="\t", usecols=["drugbank_id", "name"], dtype=str)
    return dict(zip(table["drugbank_id"], table["name"]))


def build_mechanism_table(dti):
    """DrugCentral MoA satırlarından: normalize ad -> {eylem: [hedefler]} (iki sözlük: tam ad / stereosuz ad)."""
    moa = dti[dti["MOA"] == 1].copy()
    moa["ACTION_TYPE"] = moa["ACTION_TYPE"].fillna("").astype(str).str.strip()
    exact, loose = {}, {}
    for row in moa.itertuples(index=False):
        key = norm(row.DRUG_NAME)
        for table, k in ((exact, key), (loose, strip_stereo(key))):
            actions = table.setdefault(k, {})
            targets = actions.setdefault(row.ACTION_TYPE, [])
            if row.TARGET_NAME not in targets:
                targets.append(row.TARGET_NAME)
    return exact, loose


def to_text(actions):
    """{eylem: [hedefler]} -> kısa cümleler."""
    sentences = []
    for action, targets in actions.items():
        shown = targets[:MAX_TARGETS_PER_ACTION]
        targets_text = ", ".join(shown)
        if action:
            sentences.append(f"{action.lower().capitalize()} of {targets_text}.")
        else:
            sentences.append(f"Targets {targets_text}.")
    return " ".join(sentences)


def main():
    if not DTI_PATH.exists():
        raise SystemExit(f"[HATA] {DTI_PATH} bulunamadı. DrugCentral dosyasını oraya koyun.")
    index = pd.read_csv(PROCESSED_DIR / "drug_index.csv", dtype=str, keep_default_na=False)
    if (index["drugbank_id"] == "").all():
        raise SystemExit("[HATA] drug_index.csv'de DrugBank ID yok. Önce 'python src/attach_ids.py' çalıştırın.")

    names = load_drugbank_names()
    overrides = {}
    if OVERRIDES_PATH.exists():
        ov = pd.read_csv(OVERRIDES_PATH, dtype=str).dropna()
        overrides = dict(zip(ov["drugbank_id"], ov["drugcentral_name"]))
        print(f"{len(overrides)} elle düzeltme (name_overrides.csv) kullanılıyor.")

    dti = pd.read_csv(DTI_PATH, sep="\t")
    exact, loose = build_mechanism_table(dti)
    print(f"DrugCentral: MoA'sı olan {len(exact)} ilaç adı.")

    rows, unmatched = [], []
    for i, drugbank_id in enumerate(index["drugbank_id"]):
        name = overrides.get(drugbank_id) or names.get(drugbank_id)
        if not name:
            unmatched.append({"idx": i, "drugbank_id": drugbank_id, "drugbank_name": "",
                              "reason": "DrugBank tablosunda ad yok"})
            continue
        key = norm(name)
        actions = exact.get(key) or loose.get(strip_stereo(key))
        if not actions:
            unmatched.append({"idx": i, "drugbank_id": drugbank_id, "drugbank_name": name,
                              "reason": "DrugCentral'da bu adla MoA yok"})
            continue
        rows.append({"idx": i, "drugbank_id": drugbank_id, "name": name, "moa_text": to_text(actions)})

    pd.DataFrame(rows).to_csv(MOA_DIR / "drug_moa.csv", index=False, encoding="utf-8")
    pd.DataFrame(unmatched).to_csv(MOA_DIR / "unmatched_drugs.csv", index=False, encoding="utf-8")

    n = len(index)
    print(f"\n=== KAPSAMA ===")
    print(f"MoA metni üretilen ilaç: {len(rows)}/{n}  (%{100 * len(rows) / n:.1f})")
    no_name = sum(1 for u in unmatched if u["reason"].startswith("DrugBank"))
    print(f"Eşleşmeyen: {len(unmatched)}  (DrugBank'te ad yok: {no_name}, DrugCentral'da MoA yok: {len(unmatched) - no_name})")
    print("\nÖrnek metinler:")
    for r in rows[:5]:
        print(f"  {r['drugbank_id']} {r['name']}: {r['moa_text'][:110]}")
    print("\nYazıldı: data/raw/moa/drug_moa.csv, unmatched_drugs.csv")


if __name__ == "__main__":
    main()
