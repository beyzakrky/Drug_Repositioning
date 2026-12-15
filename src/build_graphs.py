"""
Adım 3: Graf kurulumu

DRHGCN'deki üç ağdan etiketten BAĞIMSIZ olanları kurar:
  - ilaç-ilaç benzerlik ağı(ları): yapı benzerliği (+ varsa MoA benzerliği)
  - hastalık-hastalık benzerlik ağı

Yoğun benzerlik matrisi (örn. DrugSim'de sıfır yok) doğrudan graf olarak
kullanılırsa her ilaç her ilaca bağlanır ve GCN her şeyi aynı vektöre
ortalar. Bu yüzden her düğümün en benzer k komşusu tutulur (kNN).

Üçüncü ağ (ilaç-hastalık ilişki ağı) etiket içerdiği için burada KURULMAZ;
her fold'da yalnızca load_fold(k)["train_assoc"]'tan oluşturulur (sızıntı önleme).

Çalıştırma (istatistik görmek için):
    python src/build_graphs.py --k 10
"""

import argparse

import numpy as np

from common import PROCESSED_DIR


def knn_graph(S, k):
    """Benzerlik matrisinden simetrik, ağırlıklı kNN grafı (köşegen = 0)."""
    n = S.shape[0]
    k = min(k, n - 1)
    W = S.copy()
    np.fill_diagonal(W, -np.inf)                       # kendini komşu seçme
    neighbors = np.argpartition(-W, kth=k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    cols = neighbors.ravel()

    A = np.zeros_like(S)
    A[rows, cols] = np.maximum(S[rows, cols], 0.0)     # benzerliği kenar ağırlığı yap
    A = np.maximum(A, A.T)                             # i->j varsa j->i de olsun
    np.fill_diagonal(A, 0.0)
    return A                                           # benzerliği 0 olan komşu kenar oluşturmaz


def graph_stats(A):
    degree = (A > 0).sum(axis=1)
    return {
        "edges": int((A > 0).sum() // 2),
        "mean_degree": float(degree.mean()),
        "isolated_nodes": int((degree == 0).sum()),
    }


def load_similarity_graphs(k=10, use_moa=False):
    """Eğitimde kullanılacak etiketten bağımsız graflar.

    Dönüş: {"drug_views": [A_yapı, (A_moa)], "disease": A_hastalık,
            "drug_view_names": [...]}
    """
    drug_sim = np.load(PROCESSED_DIR / "drug_sim.npy")
    disease_sim = np.load(PROCESSED_DIR / "disease_sim.npy")

    views = [knn_graph(drug_sim, k)]
    names = ["structure"]
    if use_moa:
        moa_path = PROCESSED_DIR / "drug_moa_sim.npy"
        if not moa_path.exists():
            raise FileNotFoundError(
                f"{moa_path} yok. Önce 'python src/extract_moa_embeddings.py' çalıştırın."
            )
        views.append(knn_graph(np.load(moa_path), k))
        names.append("moa")

    return {
        "drug_views": views,
        "drug_view_names": names,
        "disease": knn_graph(disease_sim, k),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=10, help="kNN komşu sayısı")
    parser.add_argument("--moa", action="store_true", help="MoA ağını da kur")
    args = parser.parse_args()

    graphs = load_similarity_graphs(args.k, use_moa=args.moa)
    print(f"kNN grafları (k={args.k})")
    for name, A in zip(graphs["drug_view_names"], graphs["drug_views"]):
        print(f"  ilaç ağı [{name:9s}]", graph_stats(A))
    print("  hastalık ağı          ", graph_stats(graphs["disease"]))

    out = PROCESSED_DIR / f"graphs_knn{args.k}.npz"
    np.savez_compressed(
        out,
        disease=graphs["disease"],
        **{f"drug_{n}": A for n, A in zip(graphs["drug_view_names"], graphs["drug_views"])},
    )
    print("Kaydedildi:", out)


if __name__ == "__main__":
    main()