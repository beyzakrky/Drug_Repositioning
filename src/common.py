"""
Ortak yollar ve sabitler.

src/ altındaki tüm betikler bu dosyadan import eder:
    from common import RAW_DIR, PROCESSED_DIR, read_matrix
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Proje kökü = bu dosyanın (src/common.py) bir üst klasörü.
# Path.cwd() yerine bunu kullanıyoruz; böylece betik hangi klasörden
# çalıştırılırsa çalıştırılsın yollar doğru kalır.
PROJECT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_DIR / "data" / "raw" / "FDataset"
INTERIM_DIR = PROJECT_DIR / "data" / "interim"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
EMBED_DIR = PROJECT_DIR / "data" / "embeddings"
MOA_DIR = PROJECT_DIR / "data" / "raw" / "moa"          # drug_moa.csv buraya konur
RESULTS_DIR = PROJECT_DIR / "experiments" / "results"

RAW_FILES = {
    "drug_sim": "DrugSim.csv",
    "disease_sim": "DiseaseSim.csv",
    "assoc": "DiDrA.csv",
}

# FDataset README'sinde belirtilen beklenen değerler
EXPECTED_N_DRUGS = 593
EXPECTED_N_DISEASES = 313
EXPECTED_N_ASSOC = 1933

# Deneylerin tekrarlanabilirliği için sabit tohum ve fold sayısı
SEED = 42
N_FOLDS = 10


def read_matrix(path: Path) -> np.ndarray:
    """Başlıksız CSV dosyasını float numpy matrisi olarak okur."""
    if not path.exists():
        raise FileNotFoundError(f"Dosya bulunamadı: {path}")
    # Dosyaların başlık satırı yok (ilk satır doğrudan veri), bu yüzden header=None.
    return pd.read_csv(path, header=None).to_numpy(dtype=float)