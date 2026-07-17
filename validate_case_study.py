import numpy as np
import pandas as pd
import xgboost as xgb
from Bio.SeqUtils.ProtParam import ProteinAnalysis

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
def clean_seq(s):
    return "".join(c if c in VALID_AA else "A" for c in s.upper())

def physchem_features(seq, prefix):
    seq_c = clean_seq(seq)
    if len(seq_c) == 0:
        seq_c = "A"
    pa = ProteinAnalysis(seq_c)
    feats = {}
    feats[f"{prefix}_length"] = len(seq)
    feats[f"{prefix}_mw"] = pa.molecular_weight()
    feats[f"{prefix}_aromaticity"] = pa.aromaticity()
    feats[f"{prefix}_instability"] = pa.instability_index()
    feats[f"{prefix}_gravy"] = pa.gravy()
    feats[f"{prefix}_charge_ph7"] = pa.charge_at_pH(7.4)
    feats[f"{prefix}_isoelectric"] = pa.isoelectric_point()
    aa_percent = pa.amino_acids_percent
    feats[f"{prefix}_frac_charged"] = sum(aa_percent.get(a, 0) for a in "DEKR")
    feats[f"{prefix}_frac_aromatic"] = sum(aa_percent.get(a, 0) for a in "FWY")
    feats[f"{prefix}_frac_hydrophobic"] = sum(aa_percent.get(a, 0) for a in "AVLIMFWY")
    feats[f"{prefix}_frac_polar"] = sum(aa_percent.get(a, 0) for a in "STNQ")
    return feats

PCSK9_FULL = (
"MGTVSSRRSWWPLPLLLLLLLLLGPAGARAQEDEDGDYEELVLALRSEEDGLAEAPEHGT"
"TATFHRCAKDPWRLPGTYVVVLKEETHLSQSERTARRLQAQAARRGYLTKILHVFHGLLP"
"GFLVKMSGDLLELALKLPHVDYIEEDSSVFAQSIPWNLERITPPRYRADEYQPPDGGSLV"
"EVYLLDTSIQSDHREIEGRVMVTDFENVPEEDGTRFHRQASKCDSHGTHLAGVVSGRDAG"
"VAKGASMRSLRVLNCQGKGTVSGTLIGLEFIRKSQLVQPVGPLVVLLPLAGGYSRVLNAA"
"CQRLARAGVVLVTAAGNFRDDACLYSPASAPEVITVGATNAQDQPVTLGTLGTNFGRCVD"
"LFAPGEDIIGASSDCSTCFVSQSGTSQAAAHVAGIAAMMLSAEPELTLAELRQRLIHFSA"
"KDVINEAWFPEDQRVLTPNLVAALPPSTHGAGWQLFCRTVWSAHSGPTRMATAVARCAPD"
"EELLSCSSFSRSGKRRGERMEAQGGKLVCRAHNAFGGEGVYAIARCCLLPQANCSVHTAP"
"PAEASMGTRVHCHQQGHVLTGCSSHWEVEDLGTHKPPVLRPRGQPNQCVGHREASIHASC"
"CHAPGLECKVKEHGIPAPQEQVTVACEEGWTLTGCSALPGTSHVLGAYAVDNTCVVRSRD"
"VSTTGSTSEGAVTAVAICCRSRHLAQASQELQ"
)
# Approximate the receptor mask :1-578 used in the project's own gmx_MMPBSA protocol
# (prodomain + catalytic domain region, excluding the C-terminal CHRD domain)
PCSK9_RECEPTOR = PCSK9_FULL[:578]
print("PCSK9 construct length used for features:", len(PCSK9_RECEPTOR))

peptides = {"DTYCVWF (WT)": "DTYCVWF", "DTYCVWA (F7A mutant)": "DTYCVWA"}

rows = []
for name, pep in peptides.items():
    row = {"peptide": name, "seq": pep}
    row.update(physchem_features(pep, "pep"))
    row.update(physchem_features(PCSK9_RECEPTOR, "prot"))
    rows.append(row)

case_df = pd.DataFrame(rows)
case_df["len_ratio"] = case_df["pep_length"] / case_df["prot_length"]
case_df["gravy_diff"] = case_df["pep_gravy"] - case_df["prot_gravy"]
case_df["charge_product"] = case_df["pep_charge_ph7"] * case_df["prot_charge_ph7"]
case_df["aromaticity_diff"] = case_df["pep_aromaticity"] - case_df["prot_aromaticity"]

feature_cols = [c for c in case_df.columns if c not in ("peptide", "seq")]

# Train final model on ALL 1433 examples (deployment model, separate from the 5 CV models used for reporting generalization)
full_df = pd.read_csv("/sessions/sharp-brave-babbage/mnt/outputs/tool_project/features.csv")
X_all = full_df[feature_cols]
y_all = full_df["label"]

final_model = xgb.XGBRegressor(
    n_estimators=300, max_depth=4, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=42,
)
final_model.fit(X_all, y_all)

X_case = case_df[feature_cols]
pred_pkd = final_model.predict(X_case)
case_df["predicted_pKd"] = pred_pkd
case_df["predicted_Kd_M"] = 10.0 ** (-pred_pkd)
RT_ln10 = 1.364  # kcal/mol per pKd unit at 298.15 K
case_df["predicted_dG_kcal_mol"] = -RT_ln10 * pred_pkd

print()
print(case_df[["peptide", "predicted_pKd", "predicted_Kd_M", "predicted_dG_kcal_mol"]].to_string(index=False))

print()
print("=== Comparison against this project's own rigorous, autocorrelation-corrected 100ns MD-MMGBSA ground truth ===")
print("WT (DTYCVWF)   80-100ns MM-GBSA dG: -25.14 kcal/mol  (robust, p=1.1e-7 vs DTYCVWA)")
print("DTYCVWA        80-100ns MM-GBSA dG:  -3.44 kcal/mol")
print(f"Model predicts WT dG:      {case_df.loc[case_df.peptide=='DTYCVWF (WT)','predicted_dG_kcal_mol'].values[0]:.2f} kcal/mol")
print(f"Model predicts DTYCVWA dG: {case_df.loc[case_df.peptide=='DTYCVWA (F7A mutant)','predicted_dG_kcal_mol'].values[0]:.2f} kcal/mol")

case_df.to_csv("/sessions/sharp-brave-babbage/mnt/outputs/tool_project/case_study_predictions.csv", index=False)
final_model.save_model("/sessions/sharp-brave-babbage/mnt/outputs/tool_project/xgb_model_final_alldata.json")
