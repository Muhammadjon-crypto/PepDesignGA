import numpy as np
import pandas as pd
import xgboost as xgb
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

DATA_DIR = "/sessions/sharp-brave-babbage/mnt/PCSK9_Project/binding_model_data"
OUT_DIR = "/sessions/sharp-brave-babbage/mnt/outputs/tool_project"

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
def clean_seq(s):
    return "".join(c if c in VALID_AA else "A" for c in s.upper())

def physchem_features(seq):
    seq_c = clean_seq(seq)
    if len(seq_c) == 0:
        seq_c = "A"
    pa = ProteinAnalysis(seq_c)
    feats = {}
    feats["length"] = len(seq)
    feats["mw"] = pa.molecular_weight()
    feats["aromaticity"] = pa.aromaticity()
    feats["instability"] = pa.instability_index()
    feats["gravy"] = pa.gravy()
    feats["charge_ph7"] = pa.charge_at_pH(7.4)
    feats["isoelectric"] = pa.isoelectric_point()
    aa_percent = pa.amino_acids_percent
    feats["frac_charged"] = sum(aa_percent.get(a, 0) for a in "DEKR")
    feats["frac_aromatic"] = sum(aa_percent.get(a, 0) for a in "FWY")
    feats["frac_hydrophobic"] = sum(aa_percent.get(a, 0) for a in "AVLIMFWY")
    feats["frac_polar"] = sum(aa_percent.get(a, 0) for a in "STNQ")
    feats["frac_positive"] = sum(aa_percent.get(a, 0) for a in "KR")
    feats["frac_negative"] = sum(aa_percent.get(a, 0) for a in "DE")
    feats["frac_cys"] = aa_percent.get("C", 0)
    feats["frac_pro"] = aa_percent.get("P", 0)
    feats["frac_gly"] = aa_percent.get("G", 0)
    return feats

def load_lines(path):
    with open(path) as f:
        lines = [l.strip() for l in f]
    assert lines[0] == "feature"
    return lines[1:]

def build_and_train(name, fasta_file, label_file):
    print(f"\n{'='*20} {name} {'='*20}")
    seqs = load_lines(f"{DATA_DIR}/{fasta_file}")
    labels = [int(x) for x in load_lines(f"{DATA_DIR}/{label_file}")]
    print(f"n={len(seqs)}  positive_rate={np.mean(labels):.3f}")

    rows = []
    for s in seqs:
        rows.append(physchem_features(s))
    X = pd.DataFrame(rows)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )

    model = xgb.XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=42, eval_metric="logloss", early_stopping_rounds=30,
    )
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)

    pred_proba = model.predict_proba(X_test)[:, 1]
    pred = (pred_proba > 0.5).astype(int)
    auc = roc_auc_score(y_test, pred_proba)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    print(f"Test AUC={auc:.3f}  Accuracy={acc:.3f}  F1={f1:.3f}  (n_test={len(y_test)})")

    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("Top 5 features:", list(importances.index[:5]))

    # retrain final model on ALL data for deployment
    final_model = xgb.XGBClassifier(
        n_estimators=model.best_iteration + 1 if hasattr(model, "best_iteration") else 200,
        max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=42,
    )
    final_model.fit(X, y)
    final_model.save_model(f"{OUT_DIR}/xgb_{name}_final.json")

    return dict(name=name, n=len(seqs), auc=auc, acc=acc, f1=f1)

results = []
results.append(build_and_train("toxicity", "PepBenchData-50_toxicity_fasta.txt", "PepBenchData-50_toxicity_label.txt"))
results.append(build_and_train("hemolytic", "PepBenchData-50_hemolytic_fasta.txt", "PepBenchData-50_hemolytic_label.txt"))

print("\n\n=== SUMMARY ===")
print(pd.DataFrame(results).to_string(index=False))
