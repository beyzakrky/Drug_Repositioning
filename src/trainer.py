"""
Eğitim ve değerlendirme çekirdeği (train_baseline.py ve train_ssl.py bunu kullanır).

Bir "variant" = hiperparametre seti. Tüm variant'lar AYNI 10-fold bölmelerde
çalışır ve sonuçlar experiments/results/<variant>/ altına yazılır:
    config.json            kullanılan ayarlar
    fold<k>.json           AUROC, AUPR, katman ağırlıkları, kayıp geçmişi
    fold<k>_scores.npz     test çiftleri + skorlar (evaluate.py grup analizi için)

Değerlendirme: fold k'nın TÜM test pozitifleri ve TÜM test negatifleri (bilinmeyen
çiftler) üzerinde AUROC ve AUPR. Eğitim sabit epoch sayısıyla biter; test fold'u
model seçimi (early stopping, hiperparametre) için KULLANILMAZ.
"""

import argparse
import ast
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from build_graphs import load_similarity_graphs
from common import N_FOLDS, RESULTS_DIR, SEED
from data_preprocessing import load_fold
from model import (DRModel, drop_edges_bip, drop_edges_sym, info_nce,
                   mask_features, norm_adj, norm_bip)

DEFAULTS = {
    "k": 10,                 # kNN komşu sayısı
    "hidden": 128,
    "layers": 2,
    "dropout": 0.2,
    "lr": 5e-3,
    "weight_decay": 1e-5,
    "epochs": 300,
    "neg_ratio": 5,          # her pozitife kaç negatif (her epoch yeniden örneklenir)
    "layer_agg": "attention",  # attention | mean | last   (RQ3)
    "use_moa": False,        # MoA benzerlik ağını ekle      (RQ1)
    "ssl": False,            # contrastive loss ekle          (RQ2)
    "ssl_weight": 0.1,       # toplam kayıp = BCE + ssl_weight * InfoNCE
    "tau": 0.5,              # contrastive sıcaklık
    "edge_drop": 0.2,        # bozma: kenar silme oranı
    "feat_mask": 0.2,        # bozma: özellik maskeleme oranı
    "sup_aug": False,        # denetimli ileri geçişte de bozulmuş görünüm kullan (kontrol deneyi)
}

VARIANTS = {
    # --- taban model ailesi (train_baseline.py) ---
    "baseline":   {},
    "moa":        {"use_moa": True},                 # RQ1: baseline vs moa
    "layer_mean": {"layer_agg": "mean"},             # RQ3: attention vs sabit birleştirme
    "layer_last": {"layer_agg": "last"},
    # --- self-supervised ailesi (train_ssl.py) ---
    "ssl":        {"ssl": True},                     # RQ2: baseline vs ssl
    "moa_ssl":    {"use_moa": True, "ssl": True},    # önerilen tam model
    "ssl_ctrl":   {"sup_aug": True},                 # KONTROL: aynı bozma, contrastive loss YOK
}


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def _t(array):
    return torch.as_tensor(np.asarray(array), dtype=torch.float32)


def corrupt(view, cfg):
    """Bir görünümden (graf + özellik) bozulmuş bir kopya üretir."""
    return {
        "x_drug": mask_features(view["x_drug"], cfg["feat_mask"]),
        "x_dis": mask_features(view["x_dis"], cfg["feat_mask"]),
        "A_drugs": [drop_edges_sym(A, cfg["edge_drop"]) for A in view["A_drugs"]],
        "A_dis": drop_edges_sym(view["A_dis"], cfg["edge_drop"]),
        "R": drop_edges_bip(view["R"], cfg["edge_drop"]),
    }


def encode_view(model, view):
    return model.encode(
        view["x_drug"], view["x_dis"],
        [norm_adj(A) for A in view["A_drugs"]], norm_adj(view["A_dis"]), norm_bip(view["R"]),
    )


@torch.no_grad()
def evaluate_fold(model, clean_view, fold_data):
    model.eval()
    logits = model.decode(*encode_view(model, clean_view)).numpy()
    tp, tn = fold_data["test_pos"], fold_data["test_neg"]
    s_pos, s_neg = logits[tp[:, 0], tp[:, 1]], logits[tn[:, 0], tn[:, 1]]
    y = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))])
    s = np.concatenate([s_pos, s_neg])
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s)), s_pos, s_neg


# ---------------------------------------------------------------------------
# Tek fold
# ---------------------------------------------------------------------------
def run_fold(fold, cfg, graphs):
    torch.manual_seed(SEED + fold)
    data = load_fold(fold)

    # Graf ilişkileri YALNIZCA eğitim ilişkilerinden kurulur (sızıntı yok)
    clean = {
        "x_drug": _t(data["drug_sim"]),               # özellik = benzerlik satırları
        "x_dis": _t(data["disease_sim"]),
        "A_drugs": [_t(A) for A in graphs["drug_views"]],
        "A_dis": _t(graphs["disease"]),
        "R": _t(data["train_assoc"]),
    }

    model = DRModel(
        in_drug=clean["x_drug"].shape[1], in_dis=clean["x_dis"].shape[1],
        hidden=cfg["hidden"], n_layers=cfg["layers"], n_drug_views=len(graphs["drug_views"]),
        layer_agg=cfg["layer_agg"], dropout=cfg["dropout"],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    train_pos = torch.as_tensor(data["train_pos"], dtype=torch.long)
    train_neg = torch.as_tensor(data["train_neg"], dtype=torch.long)
    n_neg = cfg["neg_ratio"] * len(train_pos)

    history = []
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad()

        # Denetimli kayıp (ilaç-hastalık tahmini)
        sup_view = corrupt(clean, cfg) if cfg["sup_aug"] else clean
        logits = model.decode(*encode_view(model, sup_view))
        neg = train_neg[torch.randint(len(train_neg), (n_neg,))]
        pos_logit = logits[train_pos[:, 0], train_pos[:, 1]]
        neg_logit = logits[neg[:, 0], neg[:, 1]]
        loss_sup = F.binary_cross_entropy_with_logits(
            torch.cat([pos_logit, neg_logit]),
            torch.cat([torch.ones_like(pos_logit), torch.zeros_like(neg_logit)]),
        )

        # Self-supervised kayıp: aynı düğümün iki bozulmuş görünümü benzer olsun
        loss_cl = torch.zeros(())
        if cfg["ssl"]:
            z1 = model.project(*encode_view(model, corrupt(clean, cfg)))
            z2 = model.project(*encode_view(model, corrupt(clean, cfg)))
            loss_cl = info_nce(z1[0], z2[0], cfg["tau"]) + info_nce(z1[1], z2[1], cfg["tau"])

        loss = loss_sup + cfg["ssl_weight"] * loss_cl
        loss.backward()
        optimizer.step()

        if epoch % 50 == 0 or epoch == cfg["epochs"]:
            history.append({"epoch": epoch, "loss_sup": loss_sup.item(), "loss_cl": loss_cl.item()})

    auroc, aupr, s_pos, s_neg = evaluate_fold(model, clean, data)
    result = {
        "fold": fold, "auroc": auroc, "aupr": aupr,
        "seconds": round(time.time() - start, 1),
        "layer_weights_drug": model.layer_weights(model.att_drug).tolist(),
        "layer_weights_disease": model.layer_weights(model.att_dis).tolist(),
        "history": history,
    }
    scores = {
        "test_pos": data["test_pos"], "test_neg": data["test_neg"],
        "s_pos": s_pos, "s_neg": s_neg,
        "drug_train_degree": data["train_assoc"].sum(axis=1),
    }
    return result, scores


# ---------------------------------------------------------------------------
# Variant çalıştırma ve komut satırı
# ---------------------------------------------------------------------------
def run_variant(name, overrides, folds, force=False, run_name=None):
    cfg = {**DEFAULTS, **VARIANTS[name], **overrides}
    run_dir = RESULTS_DIR / (run_name or name)
    run_dir.mkdir(parents=True, exist_ok=True)
    graphs = load_similarity_graphs(cfg["k"], use_moa=cfg["use_moa"])   # yoksa hata verir

    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({"variant": name, **cfg}, f, indent=2)

    print(f"\n=== {run_dir.name} === {VARIANTS[name]} {overrides or ''}")
    for fold in folds:
        out = run_dir / f"fold{fold}.json"
        if out.exists() and not force:
            print(f"  fold {fold}: zaten var, atlandı (--force ile yeniden çalıştır)")
            continue
        result, scores = run_fold(fold, cfg, graphs)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        np.savez_compressed(run_dir / f"fold{fold}_scores.npz", **scores)
        print(f"  fold {fold}: AUROC={result['auroc']:.4f}  AUPR={result['aupr']:.4f}  "
              f"({result['seconds']} sn)")


def _parse_overrides(pairs):
    overrides = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if key not in DEFAULTS:
            raise SystemExit(f"Bilinmeyen ayar '{key}'. Geçerli: {sorted(DEFAULTS)}")
        overrides[key] = ast.literal_eval(value)
    return overrides


def cli(allowed, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--variant", choices=allowed + ["all"], default="all")
    parser.add_argument("--folds", type=int, nargs="*", default=None,
                        help="çalıştırılacak fold'lar (varsayılan: hepsi)")
    parser.add_argument("--set", nargs="*", default=[], metavar="AYAR=DEĞER",
                        help="hiperparametre değiştir, örn: --set epochs=100 hidden=64")
    parser.add_argument("--tag", default="", help="sonuç klasörüne ek (örn. deneme)")
    parser.add_argument("--force", action="store_true", help="var olan sonuçların üstüne yaz")
    args = parser.parse_args()

    folds = args.folds if args.folds else list(range(N_FOLDS))
    overrides = _parse_overrides(args.set)
    names = allowed if args.variant == "all" else [args.variant]

    for name in names:
        run_name = f"{name}_{args.tag}" if args.tag else name
        try:
            run_variant(name, overrides, folds, args.force, run_name)
        except FileNotFoundError as exc:
            if args.variant != "all":
                raise
            print(f"\n[ATLANDI] {name}: {exc}")