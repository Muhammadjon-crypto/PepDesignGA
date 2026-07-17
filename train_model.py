import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_DIR = "/sessions/sharp-brave-babbage/mnt/PCSK9_Project/binding_model_data"
df = pd.read_csv("/sessions/sharp-brave-babbage/mnt/outputs/tool_project/features.csv")

with open(f"{DATA_DIR}/PepBenchData-50_PpI_ba_protein_random_cold_split.txt") as f:
    splits = json.load(f)

feature_cols = [c for c in df.columns if c not in ("idx", "peptide", "label", "protein_len_raw")]
print("n features:", len(feature_cols))
print(feature_cols)

results = []
for seed_key in ["seed_0", "seed_1", "seed_2", "seed_3", "seed_4"]:
    sp = splits[seed_key]
    train_idx, valid_idx, test_idx = sp["train"], sp["valid"], sp["test"]

    X_train = df.loc[train_idx, feature_cols]
    y_train = df.loc[train_idx, "label"]
    X_valid = df.loc[valid_idx, feature_cols]
    y_valid = df.loc[valid_idx, "label"]
    X_test = df.loc[test_idx, feature_cols]
    y_test = df.loc[test_idx, "label"]

    model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        early_stopping_rounds=30,
        eval_metric="mae",
    )
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)

    pred_test = model.predict(X_test)
    pear = pearsonr(y_test, pred_test)[0]
    spear = spearmanr(y_test, pred_test)[0]
    mae = mean_absolute_error(y_test, pred_test)
    rmse = mean_squared_error(y_test, pred_test) ** 0.5

    # naive baseline: predict train-set mean
    baseline_pred = np.full_like(y_test, y_train.mean(), dtype=float)
    base_mae = mean_absolute_error(y_test, baseline_pred)
    base_rmse = mean_squared_error(y_test, baseline_pred) ** 0.5

    # length-only baseline (simplest sequence-derived feature)
    from sklearn.linear_model import LinearRegression
    lr = LinearRegression().fit(df.loc[train_idx, ["pep_length"]], y_train)
    len_pred = lr.predict(df.loc[test_idx, ["pep_length"]])
    len_pear = pearsonr(y_test, len_pred)[0]
    len_mae = mean_absolute_error(y_test, len_pred)

    results.append(dict(seed=seed_key, n_train=len(train_idx), n_test=len(test_idx),
                         pearson=pear, spearman=spear, mae=mae, rmse=rmse,
                         baseline_mae=base_mae, baseline_rmse=base_rmse,
                         length_only_pearson=len_pear, length_only_mae=len_mae,
                         best_iteration=model.best_iteration))
    print(f"{seed_key}: n_train={len(train_idx)} n_test={len(test_idx)} "
          f"Pearson={pear:.3f} Spearman={spear:.3f} MAE={mae:.3f} RMSE={rmse:.3f} "
          f"| baseline_MAE={base_mae:.3f} | length_only_Pearson={len_pear:.3f} length_only_MAE={len_mae:.3f}")

res_df = pd.DataFrame(results)
res_df.to_csv("/sessions/sharp-brave-babbage/mnt/outputs/tool_project/cv_results.csv", index=False)
print()
print("=== Summary across 5 cold-split seeds ===")
print(res_df[["pearson", "spearman", "mae", "rmse", "baseline_mae", "length_only_pearson"]].agg(["mean", "std"]))

# Feature importance from the last-trained model (seed_4)
importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print()
print("=== Feature importances (seed_4 model) ===")
print(importances)
importances.to_csv("/sessions/sharp-brave-babbage/mnt/outputs/tool_project/feature_importances.csv")

model.save_model("/sessions/sharp-brave-babbage/mnt/outputs/tool_project/xgb_model_seed4.json")
