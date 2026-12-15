# Drug Repositioning: MoA Text Embeddings + Self-Supervised Multi-View Graph Learning

**Ana soru:** MoA metinlerinden elde edilen biyomedikal dil modeli temsillerinin çoklu ağ tabanlı
ilaç yeniden konumlandırma modeline eklenmesi ve graf contrastive learning ile desteklenmesi,
bilinmeyen ilaç-hastalık ilişkilerinin tahmin performansını arttırır mı?

- **RQ1:** MoA metinlerinden üretilen benzerlik ağı, yalnızca mevcut ağlarla eğitilen modele katkı sağlıyor mu?
- **RQ2:** Graph contrastive learning, özellikle seyrek ilaç-hastalık ilişkilerinde performansı iyileştiriyor mu?
- **RQ3:** Layer attention, sabit katman birleştirme yöntemlerine göre daha iyi sonuç veriyor mu?

## Klasör yapısı

```
data/raw/FDataset/     ham veri (DrugSim.csv, DiseaseSim.csv, DiDrA.csv) - DEĞİŞTİRMEYİN
data/interim/          doğrulama raporu vb. ara çıktılar
data/processed/        temizlenmiş matrisler ve CV bölmeleri (data_preprocessing.py üretir)
data/embeddings/       MoA metin vektörleri
src/                   kaynak kodlar
experiments/           configs / checkpoints / results
```

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Çalıştırma sırası (proje kökünden)

| # | Betik | Ne yapar | Durum |
|---|-------|----------|-------|
| 1 | `python src/data_validation.py` | Ham veriyi doğrular, rapor yazar | hazır |
| 2 | `python src/data_preprocessing.py` | Temiz matrisler + 10-fold bölmeler üretir | hazır |
| 3 | `src/build_graphs.py` | İlaç / hastalık / ilişki ağlarını kurar | sırada |
| 4 | `src/extract_moa_embeddings.py` | MoA metin embedding'leri, MoA benzerlik ağı | bekliyor |
| 5 | `src/train_baseline.py` | DRHGCN benzeri taban model | bekliyor |
| 6 | `src/train_ssl.py` | Contrastive loss'lu model | bekliyor |
| 7 | `src/evaluate.py` | Karşılaştırma ve ablation | bekliyor |

## Veri notları (FDataset: 593 ilaç, 313 hastalık, 1933 bilinen ilişki)

1. **`DiDrA.csv` yönü:** Dosya 313 x 593 (hastalık x ilaç) geliyor; FDataset README'si 593 x 313 diyor.
   `data_preprocessing.py` bunu otomatik transpoze eder. Sonraki adımlarda ham dosyayı değil
   `data/processed/assoc.npy` (ilaç x hastalık) kullanın.
2. **Kimlik yok:** CSV'lerde ilaç/hastalık adı veya DrugBank/OMIM ID'si bulunmuyor, yalnızca satır sırası var.
   MoA metinlerini ilaçlarla eşleştirebilmek için `data/processed/drug_index.csv` içindeki
   `drugbank_id` ve `name` sütunları doldurulmalı (adım 4'ten önce).
3. **Veri sızıntısı kuralı:** Graf her zaman `load_fold(k)["train_assoc"]` üzerinden kurulmalı.
   Test ilişkileri bu matriste gizlenmiştir; orijinal `assoc.npy`'dan graf kurmak sonuçları şişirir.
4. **Değerlendirme protokolü:** 10-fold CV, tohum = 42. Her bilinen ilişki ve her bilinmeyen çift tam bir
   fold'a atanır (`splits_10fold.npz`). Tüm modeller aynı bölmelerle karşılaştırılmalıdır.