"""Trained property predictors used as fitness terms for peptide design.

Three models, all XGBoost, all trained on real public benchmark data:
  - affinity:   predicted -log10(Kd) of a peptide against a target protein
                (trained on PepBenchmark PpI_ba, n=1433, cross-validated Pearson r=0.44)
  - toxicity:   predicted probability a peptide is toxic
                (trained on PepBenchmark toxicity, n=4056, held-out AUC=0.83)
  - hemolytic:  predicted probability a peptide is hemolytic
                (trained on PepBenchmark hemolytic, n=4306, held-out AUC=0.88)
"""
import os
import xgboost as xgb
import pandas as pd
from pepdesign_features import (
    physchem_features, physchem_features_extended,
    hotspot_compatibility_score, heavy_atom_count, aggregation_penalty, length_efficiency,
)

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

AFFINITY_FEATURE_COLS = [
    "pep_length", "pep_mw", "pep_aromaticity", "pep_instability", "pep_gravy",
    "pep_charge_ph7", "pep_isoelectric", "pep_frac_charged", "pep_frac_aromatic",
    "pep_frac_hydrophobic", "pep_frac_polar",
    "prot_length", "prot_mw", "prot_aromaticity", "prot_instability", "prot_gravy",
    "prot_charge_ph7", "prot_isoelectric", "prot_frac_charged", "prot_frac_aromatic",
    "prot_frac_hydrophobic", "prot_frac_polar",
    "len_ratio", "gravy_diff", "charge_product", "aromaticity_diff",
]

PROP_FEATURE_COLS = [
    "length", "mw", "aromaticity", "instability", "gravy", "charge_ph7", "isoelectric",
    "frac_charged", "frac_aromatic", "frac_hydrophobic", "frac_polar",
    "frac_positive", "frac_negative", "frac_cys", "frac_pro", "frac_gly",
]


class PeptideDesignPredictors:
    def __init__(self, target_protein_seq):
        self.affinity_model = xgb.XGBRegressor()
        self.affinity_model.load_model(f"{MODEL_DIR}/xgb_model_final_alldata.json")

        self.toxicity_model = xgb.XGBClassifier()
        self.toxicity_model.load_model(f"{MODEL_DIR}/xgb_toxicity_final.json")

        self.hemolytic_model = xgb.XGBClassifier()
        self.hemolytic_model.load_model(f"{MODEL_DIR}/xgb_hemolytic_final.json")

        self.target_seq = target_protein_seq
        self._target_feats = physchem_features(target_protein_seq, "prot")

    def _affinity_row(self, pep_seq):
        row = {}
        row.update(physchem_features(pep_seq, "pep"))
        row.update(self._target_feats)
        row["len_ratio"] = row["pep_length"] / row["prot_length"]
        row["gravy_diff"] = row["pep_gravy"] - row["prot_gravy"]
        row["charge_product"] = row["pep_charge_ph7"] * row["prot_charge_ph7"]
        row["aromaticity_diff"] = row["pep_aromaticity"] - row["prot_aromaticity"]
        return pd.DataFrame([row])[AFFINITY_FEATURE_COLS]

    def _prop_row(self, pep_seq):
        row = physchem_features_extended(pep_seq)
        return pd.DataFrame([row])[PROP_FEATURE_COLS]

    def predict_affinity_pKd(self, pep_seq):
        return float(self.affinity_model.predict(self._affinity_row(pep_seq))[0])

    def predict_toxic_prob(self, pep_seq):
        return float(self.toxicity_model.predict_proba(self._prop_row(pep_seq))[0, 1])

    def predict_hemolytic_prob(self, pep_seq):
        return float(self.hemolytic_model.predict_proba(self._prop_row(pep_seq))[0, 1])

    def predict_all(self, pep_seq):
        pkd = self.predict_affinity_pKd(pep_seq)
        agg_pen, longest_run, patch_ratio = aggregation_penalty(pep_seq)
        return {
            "peptide": pep_seq,
            "predicted_pKd": pkd,
            "predicted_dG_kcal_mol": -1.364 * pkd,
            "toxic_prob": self.predict_toxic_prob(pep_seq),
            "hemolytic_prob": self.predict_hemolytic_prob(pep_seq),
            "hotspot_compat": hotspot_compatibility_score(pep_seq),
            "heavy_atom_count": heavy_atom_count(pep_seq),
            "length_efficiency": length_efficiency(pkd, pep_seq),
            "aggregation_penalty": agg_pen,
            "longest_hydrophobic_run": longest_run,
            "hydrophobic_charge_patch_ratio": patch_ratio,
        }
