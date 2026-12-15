"""
Model: DRHGCN benzeri heterojen GCN + layer attention + graf contrastive loss.

Düğümler: ilaçlar (593) ve hastalıklar (313). Matrisler küçük olduğu için
yoğun (dense) matris çarpımı kullanıyoruz; torch_geometric gerekmez
(Windows + Python 3.13'te kurulum derdi olmaz).

Her katman iki tür bilgiyi birleştirir (DRHGCN'deki intra/inter-domain fikri):
  - intra-domain: aynı türden komşular (ilaç-ilaç, hastalık-hastalık benzerlik ağı)
  - inter-domain: karşı türden komşular (bilinen ilaç-hastalık ilişkileri)
Birden fazla ilaç ağı (yapı, MoA) ayrı kanallar olarak işlenir ve ortalanır.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Graf normalizasyonu (her ileri geçişte yapılır; bozulmuş graflar için de geçerli)
# ---------------------------------------------------------------------------
def norm_adj(A):
    """D^-1/2 (A + I) D^-1/2  (benzerlik grafları için, öz-bağlantılı)."""
    A = A + torch.eye(A.shape[0], device=A.device)
    d = A.sum(dim=1).clamp(min=1e-12).pow(-0.5)
    return d[:, None] * A * d[None, :]


def norm_bip(R):
    """D_ilaç^-1/2 R D_hastalık^-1/2  (ilişki grafı). Derecesi 0 olan düğüm -> 0 mesaj."""
    d_drug = R.sum(dim=1).clamp(min=1.0).pow(-0.5)
    d_dis = R.sum(dim=0).clamp(min=1.0).pow(-0.5)
    return d_drug[:, None] * R * d_dis[None, :]


# ---------------------------------------------------------------------------
# Graf bozma (augmentation) - self-supervised görünümler için
# ---------------------------------------------------------------------------
def drop_edges_sym(A, p):
    """Simetrik benzerlik grafında kenarların p oranını kaldırır."""
    if p <= 0:
        return A
    keep = torch.triu((torch.rand_like(A) > p).float(), diagonal=1)
    return A * (keep + keep.T)


def drop_edges_bip(R, p):
    """İlişki grafında bilinen ilişkilerin p oranını kaldırır."""
    if p <= 0:
        return R
    return R * (torch.rand_like(R) > p).float()


def mask_features(X, p):
    """Özellik boyutlarının p oranını (tüm düğümler için aynı) sıfırlar."""
    if p <= 0:
        return X
    return X * (torch.rand(1, X.shape[1], device=X.device) > p).float()


def info_nce(z1, z2, tau):
    """Aynı düğümün iki görünümü pozitif çift, görünümler arası diğer düğümler negatif."""
    z1, z2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    logits = z1 @ z2.T / tau
    labels = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class HeteroLayer(nn.Module):
    def __init__(self, dim, n_drug_views):
        super().__init__()
        self.w_drug_intra = nn.ModuleList(
            [nn.Linear(dim, dim, bias=False) for _ in range(n_drug_views)]
        )
        self.w_dis_intra = nn.Linear(dim, dim, bias=False)
        self.w_dis_to_drug = nn.Linear(dim, dim, bias=False)   # inter-domain
        self.w_drug_to_dis = nn.Linear(dim, dim, bias=False)   # inter-domain
        self.b_drug = nn.Parameter(torch.zeros(dim))
        self.b_dis = nn.Parameter(torch.zeros(dim))

    def forward(self, h_drug, h_dis, A_drugs, A_dis, R):
        intra_drug = sum(A @ w(h_drug) for A, w in zip(A_drugs, self.w_drug_intra)) / len(A_drugs)
        inter_drug = R @ self.w_dis_to_drug(h_dis)
        intra_dis = A_dis @ self.w_dis_intra(h_dis)
        inter_dis = R.T @ self.w_drug_to_dis(h_drug)
        return (F.relu(intra_drug + inter_drug + self.b_drug),
                F.relu(intra_dis + inter_dis + self.b_dis))


class DRModel(nn.Module):
    """layer_agg: 'attention' (öğrenilen softmax ağırlıkları), 'mean' (sabit eşit), 'last' (son katman)."""

    def __init__(self, in_drug, in_dis, hidden=128, n_layers=2, n_drug_views=1,
                 layer_agg="attention", dropout=0.2):
        super().__init__()
        if layer_agg not in ("attention", "mean", "last"):
            raise ValueError(f"Bilinmeyen layer_agg: {layer_agg}")
        self.layer_agg = layer_agg
        self.n_layers = n_layers
        self.dropout = nn.Dropout(dropout)

        self.in_drug = nn.Linear(in_drug, hidden)
        self.in_dis = nn.Linear(in_dis, hidden)
        self.layers = nn.ModuleList([HeteroLayer(hidden, n_drug_views) for _ in range(n_layers)])

        # Katman dikkati: katman 0 (girdi izdüşümü) + her GCN katmanı için bir skaler
        self.att_drug = nn.Parameter(torch.zeros(n_layers + 1))
        self.att_dis = nn.Parameter(torch.zeros(n_layers + 1))

        self.bilinear = nn.Parameter(torch.eye(hidden))          # skor = z_ilaç W z_hastalık^T
        self.proj_drug = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.proj_dis = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))

    def layer_weights(self, logits):
        n = self.n_layers + 1
        if self.layer_agg == "attention":
            return torch.softmax(logits, dim=0)
        if self.layer_agg == "mean":
            return torch.full((n,), 1.0 / n, device=logits.device)
        weights = torch.zeros(n, device=logits.device)
        weights[-1] = 1.0
        return weights

    def encode(self, x_drug, x_dis, A_drugs, A_dis, R):
        """A_drugs: normalize edilmiş ilaç ağları listesi, A_dis: hastalık ağı, R: normalize ilişki ağı."""
        h_drug = self.dropout(F.relu(self.in_drug(x_drug)))
        h_dis = self.dropout(F.relu(self.in_dis(x_dis)))
        outs_drug, outs_dis = [h_drug], [h_dis]
        for layer in self.layers:
            h_drug, h_dis = layer(h_drug, h_dis, A_drugs, A_dis, R)
            h_drug, h_dis = self.dropout(h_drug), self.dropout(h_dis)
            outs_drug.append(h_drug)
            outs_dis.append(h_dis)

        w_drug = self.layer_weights(self.att_drug)
        w_dis = self.layer_weights(self.att_dis)
        z_drug = sum(w * h for w, h in zip(w_drug, outs_drug))
        z_dis = sum(w * h for w, h in zip(w_dis, outs_dis))
        return z_drug, z_dis

    def decode(self, z_drug, z_dis):
        """Tüm (ilaç, hastalık) çiftleri için logit matrisi: (n_ilaç, n_hastalık)."""
        return z_drug @ self.bilinear @ z_dis.T

    def project(self, z_drug, z_dis):
        return self.proj_drug(z_drug), self.proj_dis(z_dis)
    