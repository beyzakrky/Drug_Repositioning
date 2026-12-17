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
 
| # | Betik | Ne yapar | RQ |
|---|-------|----------|----|
| 1 | `python src/data_validation.py` | Ham veriyi doğrular, rapor yazar | - |
| 2 | `python src/data_preprocessing.py` | Temiz matrisler + 10-fold bölmeler | - |
| 3 | `python src/build_graphs.py --k 10` | kNN benzerlik graflarını kurar, istatistik basar | - |
| 4a | `python src/attach_ids.py` | DrugBank ID'lerini doğrulayıp `drug_index.csv`'ye bağlar (stanscofi export gerekir) | RQ1 |
| 4b | `python src/build_moa_from_drugcentral.py` | DrugCentral MoA satırlarından `drug_moa.csv` üretir, kapsamayı raporlar | RQ1 |
| 4c | `python src/extract_moa_embeddings.py --encoder hf` | MoA metni -> BERT -> MoA benzerlik ağı | RQ1 |
| 5 | `python src/train_baseline.py` | baseline, moa, layer_mean, layer_last | RQ1, RQ3 |
| 6 | `python src/train_ssl.py` | ssl, ssl_ctrl, moa_ssl | RQ2, ana soru |
| 7 | `python src/evaluate.py` | Tablolar, eşleştirilmiş testler, seyreklik analizi | hepsi |
 
Hızlı deneme: `python src/train_baseline.py --variant baseline --folds 0 --set epochs=100`
(Tek fold, 100 epoch, CPU'da birkaç saniye.) Sonuçlar `experiments/results/<variant>/` altına yazılır;
var olan fold'lar atlanır, yeniden çalıştırmak için `--force`. Deneme sonuçlarını ana sonuçlardan
ayırmak için `--tag deneme` kullanın.
 
## Variant'lar
 
| Variant | Ne içerir | Karşılaştırma |
|---------|-----------|---------------|
| `baseline` | yapı benzerlik ağı + layer attention | referans |
| `moa` | + MoA benzerlik ağı | RQ1: moa - baseline |
| `ssl` | baseline + contrastive loss | RQ2: ssl - baseline |
| `ssl_ctrl` | aynı bozma, contrastive loss YOK | RQ2: ssl - ssl_ctrl (kazanç contrastive'den mi, yoksa kenar silme regülarizasyonundan mı?) |
| `moa_ssl` | moa + contrastive loss | ana soru: moa_ssl - baseline |
| `layer_mean`, `layer_last` | sabit katman birleştirme | RQ3: baseline - layer_* |
 
## Veri notları (FDataset: 593 ilaç, 313 hastalık, 1933 bilinen ilişki)
 
1. **`DiDrA.csv` yönü:** Dosya 313 x 593 (hastalık x ilaç) geliyor; FDataset README'si 593 x 313 diyor.
   `data_preprocessing.py` bunu otomatik transpoze eder. Sonraki adımlarda ham dosyayı değil
   `data/processed/assoc.npy` (ilaç x hastalık) kullanın.
2. **Kimlik yok:** CSV'lerde ilaç/hastalık adı veya DrugBank/OMIM ID'si bulunmuyor, yalnızca satır sırası var.
   Kimlikler stanscofi'nin "Gottlieb" veri setinden alınır; `src/attach_ids.py` iki veri setinin aynı olduğunu
   doğrulayıp `drug_index.csv` / `disease_index.csv` dosyalarına yazar (adım 4b'den önce).
3. **Veri sızıntısı kuralı:** Graf her zaman `load_fold(k)["train_assoc"]` üzerinden kurulmalı.
   Test ilişkileri bu matriste gizlenmiştir; orijinal `assoc.npy`'dan graf kurmak sonuçları şişirir.
4. **Değerlendirme protokolü:** 10-fold CV, tohum = 42. Her bilinen ilişki ve her bilinmeyen çift tam bir
   fold'a atanır (`splits_10fold.npz`). Tüm modeller aynı bölmelerle karşılaştırılmalıdır.
5. **Hiperparametre seçimi:** Test fold'ları model seçimi için kullanılmaz (sabit epoch). Hiperparametreleri
   ayarlayacaksanız eğitim verisinden ayrı bir doğrulama kümesi ayırın; aksi halde sonuçlar iyimser olur.
6. **Metrikler:** `AUPR` tüm negatiflerle (~1:95) hesaplanır ve zordur. Literatürle kıyas için `AUPR(1:1)` kullanın.
 