"""
Adım 6: Self-supervised (graf contrastive learning) modeller

Aynı grafın iki bozulmuş görünümünden (kenar silme + özellik maskeleme) ilaç ve
hastalık embedding'leri üretilir; aynı düğümün iki görünümü benzer, farklı
düğümler ayrık olacak şekilde InfoNCE kaybı ana tahmin kaybına eklenir.

Variant'lar:
  ssl       baseline + contrastive loss                 -> RQ2 (baseline ile kıyasla)
  moa_ssl   moa + contrastive loss (önerilen tam model) -> ana soru
  ssl_ctrl  KONTROL: aynı bozma denetimli kayıpta, contrastive loss YOK.
            ssl'nin kazancı yalnızca "kenar silme regülarizasyonu" değil
            contrastive öğrenmeden geliyor mu? sorusunu ayırt eder (ssl ile kıyasla).

Çalıştırma (proje kökünden):
    python src/train_ssl.py --variant ssl --folds 0 --set epochs=100   # hızlı deneme
    python src/train_ssl.py
"""

from trainer import cli

if __name__ == "__main__":
    cli(["ssl", "ssl_ctrl", "moa_ssl"], __doc__)