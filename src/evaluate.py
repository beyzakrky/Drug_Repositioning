"""
Adım 7: Değerlendirme ve karşılaştırma

experiments/results/ altındaki tüm koşuları okur ve şunları üretir:
  1) Ana tablo: AUROC, AUPR (tüm negatifler), AUPR (1:1 negatif)  - ortalama +- std (fold'lar üzerinden)
  2) Araştırma sorularına göre ikili karşılaştırmalar (fark + eşleştirilmiş Wilcoxon p-değeri)
  3) RQ2 için seyreklik analizi: ilacın EĞİTİMDEKİ ilişki sayısına göre gruplanmış performans
  4) RQ3 için öğrenilen layer-attention ağırlıkları

Çalıştırma (proje kökünden):
    python src/evaluate.py

Çıktılar: experiments/results/summary.csv, summary_groups.csv

Yorumlama notları:
  - "AUPR (tüm negatifler)" zor ve gerçekçi ölçüdür (~1:95 dengesizlik). Literatürde sık görülen
    yüksek AUPR değerleri çoğunlukla 1:1 negatif örnekleme kullanır; onlarla kıyas için
    "AUPR (1:1)" sütununu kullanın (negatifler sabit tohumla alt-örneklenir).
  - 10 fold birbirinden bağımsız değildir (eğitim kümeleri büyük oranda ortak); Wilcoxon
    p-değerleri bu yüzden iyimser olabilir. p-değerinden çok farkın fold'lar boyunca tutarlılığına bakın.
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

from common import RESULTS_DIR, SEED

# İlacın eğitimdeki ilişki sayısına göre gruplar (ad, alt, ust)
GROUPS = [("deg0", 0, 0), ("deg1-2", 1, 2), ("deg3+", 3, 10**9)]

# (etiket, A, B): "A - B" farkı hesaplanır
COMPARISONS = [
    ("RQ1  MoA ağı katkısı        ", "moa", "baseline"),
    ("RQ2  contrastive katkısı    ", "ssl", "baseline"),
    ("RQ2  ... kontrole göre      ", "ssl", "ssl_ctrl"),
    ("RQ2  ... MoA varken         ", "moa_ssl", "moa"),
    ("ANA  MoA + SSL / baseline   ", "moa_ssl", "baseline"),
    ("RQ3  attention - mean       ", "baseline", "layer_mean"),
    ("RQ3  attention - last       ", "baseline", "layer_last"),
]


def load_runs(only=None):
    runs = {}
    for run_dir in sorted(RESULTS_DIR.iterdir()) if RESULTS_DIR.exists() else []:
        if not run_dir.is_dir() or (only and run_dir.name not in only):
            continue
        folds = {}
        for path in run_dir.glob("fold*.json"):
            with open(path, encoding="utf-8") as f:
                result = json.load(f)
            scores = run_dir / f"fold{result['fold']}_scores.npz"
            result["_scores"] = np.load(scores) if scores.exists() else None
            folds[result["fold"]] = result
        if folds:
            runs[run_dir.name] = folds
    return runs


def balanced_aupr(s_pos, s_neg, seed):
    """1:1 oran için negatifleri sabit tohumla alt-örnekle."""
    rng = np.random.default_rng(seed)
    neg = rng.choice(s_neg, size=len(s_pos), replace=False)
    y = np.r_[np.ones(len(s_pos)), np.zeros(len(neg))]
    return float(average_precision_score(y, np.r_[s_pos, neg]))


def group_scores(scores):
    """Her derece grubu için (AUROC, AUPR, n_pozitif). İki sınıf da yoksa None."""
    degree = scores["drug_train_degree"]
    out = {}
    for name, low, high in GROUPS:
        in_pos = (degree[scores["test_pos"][:, 0]] >= low) & (degree[scores["test_pos"][:, 0]] <= high)
        in_neg = (degree[scores["test_neg"][:, 0]] >= low) & (degree[scores["test_neg"][:, 0]] <= high)
        n_pos = int(in_pos.sum())
        if n_pos == 0 or in_neg.sum() == 0:
            out[name] = (np.nan, np.nan, n_pos)
            continue
        y = np.r_[np.ones(n_pos), np.zeros(int(in_neg.sum()))]
        s = np.r_[scores["s_pos"][in_pos], scores["s_neg"][in_neg]]
        out[name] = (float(roc_auc_score(y, s)), float(average_precision_score(y, s)), n_pos)
    return out


def fmt(values):
    values = [v for v in values if not np.isnan(v)]
    return f"{np.mean(values):.4f} +- {np.std(values):.4f}" if values else "-"


def main():
    runs = load_runs()
    if not runs:
        raise SystemExit(f"{RESULTS_DIR} altında sonuç yok. Önce train_baseline.py / train_ssl.py çalıştırın.")

    # ---------------- 1) ana tablo ----------------
    rows, per_fold = [], {}
    for name, folds in runs.items():
        auroc = {k: r["auroc"] for k, r in folds.items()}
        aupr = {k: r["aupr"] for k, r in folds.items()}
        aupr11 = {k: balanced_aupr(r["_scores"]["s_pos"], r["_scores"]["s_neg"], SEED + k)
                  for k, r in folds.items() if r["_scores"] is not None}
        per_fold[name] = {"auroc": auroc, "aupr": aupr}
        rows.append({
            "run": name, "folds": len(folds),
            "AUROC": fmt(list(auroc.values())),
            "AUPR": fmt(list(aupr.values())),
            "AUPR(1:1)": fmt(list(aupr11.values())),
        })
    summary = pd.DataFrame(rows)
    print("\n=== ANA TABLO (ortalama +- std, fold'lar üzerinden) ===")
    print(summary.to_string(index=False))

    # ---------------- 2) araştırma soruları ----------------
    print("\n=== KARŞILAŞTIRMALAR (A - B, eşleştirilmiş fold'lar) ===")
    comp_rows = []
    for label, a, b in COMPARISONS:
        if a not in per_fold or b not in per_fold:
            continue
        common = sorted(set(per_fold[a]["auroc"]) & set(per_fold[b]["auroc"]))
        if len(common) < 2:
            continue
        line = {"karşılaştırma": label, "A": a, "B": b, "n_fold": len(common)}
        for metric in ("auroc", "aupr"):
            diff = np.array([per_fold[a][metric][k] - per_fold[b][metric][k] for k in common])
            try:
                p = wilcoxon(diff).pvalue
            except ValueError:                      # tüm farklar 0
                p = float("nan")
            line[f"d{metric.upper()}"] = f"{diff.mean():+.4f}"
            line[f"p_{metric}"] = f"{p:.3f}"
            line[f"A>B_{metric}"] = f"{int((diff > 0).sum())}/{len(diff)}"
        comp_rows.append(line)
    if comp_rows:
        print(pd.DataFrame(comp_rows).to_string(index=False))
    else:
        print("(karşılaştırma için gerekli variant çiftleri henüz çalıştırılmamış)")

    # ---------------- 3) seyreklik grupları (RQ2) ----------------
    print("\n=== İLACIN EĞİTİMDEKİ İLİŞKİ SAYISINA GÖRE (RQ2, fold ortalaması) ===")
    group_rows = []
    for name, folds in runs.items():
        per_group = {g[0]: [] for g in GROUPS}
        n_pos = {g[0]: 0 for g in GROUPS}
        for r in folds.values():
            if r["_scores"] is None:
                continue
            for g, (roc, pr, n) in group_scores(r["_scores"]).items():
                per_group[g].append((roc, pr))
                n_pos[g] += n
        row = {"run": name}
        for g in per_group:
            vals = np.array(per_group[g], dtype=float).reshape(-1, 2)
            row[f"{g} AUROC"] = fmt(list(vals[:, 0]))
            row[f"{g} AUPR"] = fmt(list(vals[:, 1]))
            row[f"{g} n+"] = n_pos[g]
        group_rows.append(row)
    groups_df = pd.DataFrame(group_rows)
    print(groups_df.to_string(index=False))
    print("(deg0 = ilacın eğitimde hiç ilişkisi yok; n+ = tüm fold'lardaki test pozitifi sayısı)")

    # ---------------- 4) layer attention ağırlıkları (RQ3) ----------------
    print("\n=== ÖĞRENİLEN LAYER ATTENTION AĞIRLIKLARI (katman0=girdi, 1..L=GCN; fold ortalaması) ===")
    for name, folds in runs.items():
        with open(RESULTS_DIR / name / "config.json", encoding="utf-8") as f:
            if json.load(f).get("layer_agg") != "attention":
                continue
        wd = np.mean([r["layer_weights_drug"] for r in folds.values()], axis=0)
        ws = np.mean([r["layer_weights_disease"] for r in folds.values()], axis=0)
        print(f"  {name:12s} ilaç: {np.round(wd, 3).tolist()}  hastalık: {np.round(ws, 3).tolist()}")

    summary.to_csv(RESULTS_DIR / "summary.csv", index=False, encoding="utf-8")
    groups_df.to_csv(RESULTS_DIR / "summary_groups.csv", index=False, encoding="utf-8")
    print("\nKaydedildi: summary.csv, summary_groups.csv ->", RESULTS_DIR)


if __name__ == "__main__":
    main()
    