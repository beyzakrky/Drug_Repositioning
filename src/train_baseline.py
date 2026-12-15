"""
Adım 5: Taban model (self-supervised kayıp YOK)

DRHGCN benzeri heterojen GCN. Variant'lar:
  baseline    yalnızca yapı benzerlik ağı + layer attention
  moa         baseline + MoA benzerlik ağı            -> RQ1 (baseline ile kıyasla)
  layer_mean  katmanları sabit ağırlıkla ortala        -> RQ3 (baseline ile kıyasla)
  layer_last  yalnızca son katman                      -> RQ3

Çalıştırma (proje kökünden):
    python src/train_baseline.py --variant baseline --folds 0 --set epochs=100   # hızlı deneme
    python src/train_baseline.py                                                 # tüm variant'lar, 10 fold
Not: 'moa' için önce extract_moa_embeddings.py çalışmış olmalı.
"""

from trainer import cli

if __name__ == "__main__":
    cli(["baseline", "moa", "layer_mean", "layer_last"], __doc__)