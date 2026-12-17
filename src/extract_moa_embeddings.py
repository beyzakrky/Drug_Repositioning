"""
Adım 4: MoA (Mechanism of Action) metin embedding'leri ve MoA benzerlik ağı

Akış:  MoA metni -> önceden eğitilmiş biyomedikal BERT -> sabit boyutlu vektör
       -> ilaçlar arası kosinüs benzerliği -> ek ilaç benzerlik ağı (RQ1)

BERT sıfırdan eğitilmez; yalnızca metni sayıya çeviren hazır model kullanılır.

ÖN KOŞUL: MoA metinleri bu projede YOK. DrugCentral'dan üretmek için:
  python src/build_moa_from_drugcentral.py     (drug_moa.csv'yi otomatik oluşturur)
DrugBank kullanacaksanız elle hazırlama adımları:
  1) Şablon üret:   python src/extract_moa_embeddings.py --make-template
  2) data/raw/moa/drug_moa_template.csv içindeki drugbank_id / name / moa_text
     sütunlarını doldurup data/raw/moa/drug_moa.csv olarak kaydedin.
     (ilaç kimlikleri için data/processed/drug_index.csv ile eşleşme gerekir;
      bkz. README "Veri notları" madde 2)
  3) Çalıştır:      python src/extract_moa_embeddings.py --encoder hf

Çıktılar:
  data/embeddings/moa_<tag>.npy       ilaç x boyut vektörler (metni olmayanlar 0)
  data/embeddings/moa_mask.npy        hangi ilaçların metni var
  data/processed/drug_moa_sim.npy     593x593 MoA benzerlik matrisi
"""

import argparse

import numpy as np
import pandas as pd

from common import EMBED_DIR, MOA_DIR, PROCESSED_DIR

MOA_CSV = MOA_DIR / "drug_moa.csv"
DEFAULT_MODEL = "dmis-lab/biobert-base-cased-v1.1"   # BioBERT (proje belgesindeki ilk okuma)


# ---------------------------------------------------------------------------
# Şablon ve metin yükleme
# ---------------------------------------------------------------------------
def make_template():
    index = pd.read_csv(PROCESSED_DIR / "drug_index.csv")
    MOA_DIR.mkdir(parents=True, exist_ok=True)
    template = index[["idx", "placeholder_id", "drugbank_id", "name"]].copy()
    template["moa_text"] = ""
    path = MOA_DIR / "drug_moa_template.csv"
    template.to_csv(path, index=False, encoding="utf-8")
    print("Şablon yazıldı:", path)
    print("moa_text sütununu doldurup drug_moa.csv adıyla kaydedin.")


def load_moa_texts(n_drugs):
    """drug_moa.csv'yi ilaç sırasına (idx 0..n-1) hizalar. Metni olmayan = None."""
    if not MOA_CSV.exists():
        raise FileNotFoundError(f"{MOA_CSV} bulunamadı. Önce --make-template ile şablon üretin.")
    moa = pd.read_csv(MOA_CSV, encoding="utf-8")
    index = pd.read_csv(PROCESSED_DIR / "drug_index.csv")

    # Eşleştirme: önce drugbank_id, olmazsa idx
    if "drugbank_id" in moa.columns and index["drugbank_id"].notna().any():
        key = moa.dropna(subset=["drugbank_id"]).set_index("drugbank_id")["moa_text"]
        texts = [key.get(d) if isinstance(d, str) and d else None for d in index["drugbank_id"]]
    elif "idx" in moa.columns:
        key = moa.set_index("idx")["moa_text"]
        texts = [key.get(i) for i in range(n_drugs)]
    else:
        raise ValueError("drug_moa.csv'de 'drugbank_id' veya 'idx' sütunu olmalı.")

    cleaned = []
    for t in texts:
        t = t.strip() if isinstance(t, str) else ""
        cleaned.append(t if t else None)
    return cleaned


# ---------------------------------------------------------------------------
# Kodlayıcılar
# ---------------------------------------------------------------------------
def encode_hf(texts, model_name, batch_size=16, max_length=256):
    """Önceden eğitilmiş BERT ile ortalama-havuzlama (mean pooling) embedding."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    vectors = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start:start + batch_size], padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            ).to(device)
            hidden = model(**batch).last_hidden_state                # (B, T, H)
            mask = batch["attention_mask"].unsqueeze(-1).float()
            vectors.append(((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy())
            print(f"  kodlandı: {min(start + batch_size, len(texts))}/{len(texts)}")
    return np.vstack(vectors)


def encode_tfidf(texts):
    """İnternetsiz/hızlı alternatif: TF-IDF. Boru hattını denemek için; BERT'in yerini tutmaz."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    return vectorizer.fit_transform(texts).toarray()


# ---------------------------------------------------------------------------
# Benzerlik
# ---------------------------------------------------------------------------
def cosine_similarity_matrix(emb, has_text, center):
    """Metni olan ilaçlar arasında kosinüs benzerliği; olmayanlar izole (yalnızca köşegen=1).

    center=True: ham BERT vektörleri hep birbirine çok benzer (anizotropi, kosinüs ~0.9).
    Ortalama vektörü çıkarmak benzerliği anlamlı hale getirir.
    """
    n = emb.shape[0]
    E = emb.copy()
    if center:
        E[has_text] -= E[has_text].mean(axis=0, keepdims=True)
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    E = np.divide(E, norms, out=np.zeros_like(E), where=norms > 0)
    S = np.clip(E @ E.T, 0.0, 1.0)                    # negatif benzerlik = kenar yok
    S[~has_text, :] = 0.0
    S[:, ~has_text] = 0.0
    np.fill_diagonal(S, 1.0)
    return S


def sanity_report(S_moa):
    """MoA benzerliği gerçekten ilişki bilgisi taşıyor mu? (yapı benzerliğiyle kıyas)"""
    assoc = np.load(PROCESSED_DIR / "assoc.npy").astype(float)
    shared = (assoc @ assoc.T) > 0
    iu = np.triu_indices(assoc.shape[0], 1)
    base_rate = shared[iu].mean()
    print(f"\nKontrol: rastgele ilaç çiftinin ortak hastalığa sahip olma oranı = {base_rate:.3f}")
    for name, S in (("MoA", S_moa), ("yapı", np.load(PROCESSED_DIR / "drug_sim.npy"))):
        values = S[iu]
        top = values >= np.quantile(values[values > 0], 0.99) if (values > 0).any() else values > 1
        if top.any():
            print(f"  en benzer %1 {name:5s} çiftinde ortak hastalık oranı = {shared[iu][top].mean():.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--make-template", action="store_true")
    parser.add_argument("--encoder", choices=["hf", "tfidf"], default="hf")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace model adı")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--no-center", action="store_true", help="embedding ortalamasını çıkarma")
    args = parser.parse_args()

    if args.make_template:
        make_template()
        return

    n_drugs = len(pd.read_csv(PROCESSED_DIR / "drug_index.csv"))
    texts = load_moa_texts(n_drugs)
    has_text = np.array([t is not None for t in texts])
    print(f"MoA metni olan ilaç: {has_text.sum()}/{n_drugs}")
    if has_text.sum() < 2:
        raise SystemExit("En az 2 ilacın MoA metni olmalı.")

    present = [t for t in texts if t is not None]
    if args.encoder == "hf":
        encoded = encode_hf(present, args.model, max_length=args.max_length)
        tag = args.model.split("/")[-1]
    else:
        encoded = encode_tfidf(present)
        tag = "tfidf"

    emb = np.zeros((n_drugs, encoded.shape[1]), dtype=np.float32)
    emb[has_text] = encoded
    center = (args.encoder == "hf") and not args.no_center
    S = cosine_similarity_matrix(emb, has_text, center)

    EMBED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBED_DIR / f"moa_{tag}.npy", emb)
    np.save(EMBED_DIR / "moa_mask.npy", has_text)
    np.save(PROCESSED_DIR / "drug_moa_sim.npy", S)
    print(f"Kaydedildi: moa_{tag}.npy {emb.shape}, drug_moa_sim.npy {S.shape}")
    sanity_report(S)


if __name__ == "__main__":
    main()
