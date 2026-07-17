import json
import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

DATA_DIR = "/sessions/sharp-brave-babbage/mnt/PCSK9_Project/binding_model_data"

def load_lines(path):
    with open(path) as f:
        lines = [l.strip() for l in f]
    assert lines[0] == "feature"
    return lines[1:]

peps = load_lines(f"{DATA_DIR}/PepBenchData-50_PpI_ba_pep_fasta.txt")
prots = load_lines(f"{DATA_DIR}/PepBenchData-50_PpI_ba_prot_fasta.txt")
labels = [float(x) for x in load_lines(f"{DATA_DIR}/PepBenchData-50_PpI_ba_label.txt")]

print(f"peptides: {len(peps)}  proteins: {len(prots)}  labels: {len(labels)}")
assert len(peps) == len(prots) == len(labels)

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

def clean_seq(s):
    # Replace any non-standard residues (X, B, Z, U, O, etc.) - Biopython chokes on these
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

rows = []
for i, (pep, prot, y) in enumerate(zip(peps, prots, labels)):
    row = {"idx": i, "peptide": pep, "protein_len_raw": len(prot), "label": y}
    row.update(physchem_features(pep, "pep"))
    row.update(physchem_features(prot, "prot"))
    rows.append(row)
    if i % 200 == 0:
        print(f"  processed {i}/{len(peps)}")

df = pd.DataFrame(rows)

# cross features
df["len_ratio"] = df["pep_length"] / df["prot_length"]
df["gravy_diff"] = df["pep_gravy"] - df["prot_gravy"]
df["charge_product"] = df["pep_charge_ph7"] * df["prot_charge_ph7"]
df["aromaticity_diff"] = df["pep_aromaticity"] - df["prot_aromaticity"]

out_path = "/sessions/sharp-brave-babbage/mnt/outputs/tool_project/features.csv"
df.to_csv(out_path, index=False)
print("saved:", out_path, df.shape)
print(df.describe().T)
