"""Shared physicochemical feature extraction for peptide/protein sequences.

Also implements the "hybrid" target-aware descriptors added in the v2
architecture (see README): a PCSK9-hotspot compatibility score built on the
real, published Miyazawa-Jernigan (1996) residue-residue contact potential,
an aggregation-risk penalty, and a heavy-atom-count-based length-efficiency
normalizer. These exist specifically to stop the genetic algorithm from
"gaming" the global XGBoost models by simply growing longer, more aromatic
sequences (see Section 2.11/5.7 of the paper for the full rationale).
"""
from Bio.SeqUtils.ProtParam import ProteinAnalysis

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def clean_seq(s):
    return "".join(c if c in VALID_AA else "A" for c in s.upper())


def physchem_features(seq, prefix=""):
    seq_c = clean_seq(seq)
    if len(seq_c) == 0:
        seq_c = "A"
    pa = ProteinAnalysis(seq_c)
    p = f"{prefix}_" if prefix else ""
    feats = {}
    feats[f"{p}length"] = len(seq)
    feats[f"{p}mw"] = pa.molecular_weight()
    feats[f"{p}aromaticity"] = pa.aromaticity()
    feats[f"{p}instability"] = pa.instability_index()
    feats[f"{p}gravy"] = pa.gravy()
    feats[f"{p}charge_ph7"] = pa.charge_at_pH(7.4)
    feats[f"{p}isoelectric"] = pa.isoelectric_point()
    aa_percent = pa.amino_acids_percent
    feats[f"{p}frac_charged"] = sum(aa_percent.get(a, 0) for a in "DEKR")
    feats[f"{p}frac_aromatic"] = sum(aa_percent.get(a, 0) for a in "FWY")
    feats[f"{p}frac_hydrophobic"] = sum(aa_percent.get(a, 0) for a in "AVLIMFWY")
    feats[f"{p}frac_polar"] = sum(aa_percent.get(a, 0) for a in "STNQ")
    return feats


def physchem_features_extended(seq):
    """Includes the extra fields used by the toxicity/hemolytic classifiers."""
    feats = physchem_features(seq)
    seq_c = clean_seq(seq)
    if len(seq_c) == 0:
        seq_c = "A"
    pa = ProteinAnalysis(seq_c)
    aa_percent = pa.amino_acids_percent
    feats["frac_positive"] = sum(aa_percent.get(a, 0) for a in "KR")
    feats["frac_negative"] = sum(aa_percent.get(a, 0) for a in "DE")
    feats["frac_cys"] = aa_percent.get("C", 0)
    feats["frac_pro"] = aa_percent.get("P", 0)
    feats["frac_gly"] = aa_percent.get("G", 0)
    return feats


# ---------------------------------------------------------------------------
# Target-specific / structure-aware descriptors (v2 hybrid architecture)
# ---------------------------------------------------------------------------

# Miyazawa, S. and Jernigan, R.L. "Residue-residue potentials with a
# favorable contact pair term and an unfavorable high packing density term,
# for simulation and threading." J. Mol. Biol. 256, 623-644 (1996).
# Full published 20x20 quasichemical contact potential matrix, retrieved via
# the AAindex database record MIYS960101. More negative = more energetically
# favorable contact.
MJ_MATRIX = {
    'A': {'A': -2.72, 'C': -3.57, 'D': -1.7, 'E': -1.51, 'F': -4.81, 'G': -2.31, 'H': -2.41, 'I': -4.58, 'K': -1.31, 'L': -4.91, 'M': -3.94, 'N': -1.84, 'P': -2.03, 'Q': -1.89, 'R': -1.83, 'S': -2.01, 'T': -2.32, 'V': -4.04, 'W': -3.82, 'Y': -3.36},
    'C': {'A': -3.57, 'C': -5.44, 'D': -2.41, 'E': -2.27, 'F': -5.8, 'G': -3.16, 'H': -3.6, 'I': -5.5, 'K': -1.95, 'L': -5.83, 'M': -4.99, 'N': -2.59, 'P': -3.07, 'Q': -2.85, 'R': -2.57, 'S': -2.86, 'T': -3.11, 'V': -4.96, 'W': -4.95, 'Y': -4.16},
    'D': {'A': -1.7, 'C': -2.41, 'D': -1.21, 'E': -1.02, 'F': -3.48, 'G': -1.59, 'H': -2.32, 'I': -3.17, 'K': -1.68, 'L': -3.4, 'M': -2.57, 'N': -1.68, 'P': -1.33, 'Q': -1.46, 'R': -2.29, 'S': -1.63, 'T': -1.8, 'V': -2.48, 'W': -2.84, 'Y': -2.76},
    'E': {'A': -1.51, 'C': -2.27, 'D': -1.02, 'E': -0.91, 'F': -3.56, 'G': -1.22, 'H': -2.15, 'I': -3.27, 'K': -1.8, 'L': -3.59, 'M': -2.89, 'N': -1.51, 'P': -1.26, 'Q': -1.42, 'R': -2.27, 'S': -1.48, 'T': -1.74, 'V': -2.67, 'W': -2.99, 'Y': -2.79},
    'F': {'A': -4.81, 'C': -5.8, 'D': -3.48, 'E': -3.56, 'F': -7.26, 'G': -4.13, 'H': -4.77, 'I': -6.84, 'K': -3.36, 'L': -7.28, 'M': -6.56, 'N': -3.75, 'P': -4.25, 'Q': -4.1, 'R': -3.98, 'S': -4.02, 'T': -4.28, 'V': -6.29, 'W': -6.16, 'Y': -5.66},
    'G': {'A': -2.31, 'C': -3.16, 'D': -1.59, 'E': -1.22, 'F': -4.13, 'G': -2.24, 'H': -2.15, 'I': -3.78, 'K': -1.15, 'L': -4.16, 'M': -3.39, 'N': -1.74, 'P': -1.87, 'Q': -1.66, 'R': -1.72, 'S': -1.82, 'T': -2.08, 'V': -3.38, 'W': -3.42, 'Y': -3.01},
    'H': {'A': -2.41, 'C': -3.6, 'D': -2.32, 'E': -2.15, 'F': -4.77, 'G': -2.15, 'H': -3.05, 'I': -4.14, 'K': -1.35, 'L': -4.54, 'M': -3.98, 'N': -2.08, 'P': -2.25, 'Q': -1.98, 'R': -2.16, 'S': -2.11, 'T': -2.42, 'V': -3.58, 'W': -3.98, 'Y': -3.52},
    'I': {'A': -4.58, 'C': -5.5, 'D': -3.17, 'E': -3.27, 'F': -6.84, 'G': -3.78, 'H': -4.14, 'I': -6.54, 'K': -3.01, 'L': -7.04, 'M': -6.02, 'N': -3.24, 'P': -3.76, 'Q': -3.67, 'R': -3.63, 'S': -3.52, 'T': -4.03, 'V': -6.05, 'W': -5.78, 'Y': -5.25},
    'K': {'A': -1.31, 'C': -1.95, 'D': -1.68, 'E': -1.8, 'F': -3.36, 'G': -1.15, 'H': -1.35, 'I': -3.01, 'K': -0.12, 'L': -3.37, 'M': -2.48, 'N': -1.21, 'P': -0.97, 'Q': -1.29, 'R': -0.59, 'S': -1.05, 'T': -1.31, 'V': -2.49, 'W': -2.69, 'Y': -2.6},
    'L': {'A': -4.91, 'C': -5.83, 'D': -3.4, 'E': -3.59, 'F': -7.28, 'G': -4.16, 'H': -4.54, 'I': -7.04, 'K': -3.37, 'L': -7.37, 'M': -6.41, 'N': -3.74, 'P': -4.2, 'Q': -4.04, 'R': -4.03, 'S': -3.92, 'T': -4.34, 'V': -6.48, 'W': -6.14, 'Y': -5.67},
    'M': {'A': -3.94, 'C': -4.99, 'D': -2.57, 'E': -2.89, 'F': -6.56, 'G': -3.39, 'H': -3.98, 'I': -6.02, 'K': -2.48, 'L': -6.41, 'M': -5.46, 'N': -2.95, 'P': -3.45, 'Q': -3.3, 'R': -3.12, 'S': -3.03, 'T': -3.51, 'V': -5.32, 'W': -5.55, 'Y': -4.91},
    'N': {'A': -1.84, 'C': -2.59, 'D': -1.68, 'E': -1.51, 'F': -3.75, 'G': -1.74, 'H': -2.08, 'I': -3.24, 'K': -1.21, 'L': -3.74, 'M': -2.95, 'N': -1.68, 'P': -1.53, 'Q': -1.71, 'R': -1.64, 'S': -1.58, 'T': -1.88, 'V': -2.83, 'W': -3.07, 'Y': -2.76},
    'P': {'A': -2.03, 'C': -3.07, 'D': -1.33, 'E': -1.26, 'F': -4.25, 'G': -1.87, 'H': -2.25, 'I': -3.76, 'K': -0.97, 'L': -4.2, 'M': -3.45, 'N': -1.53, 'P': -1.75, 'Q': -1.73, 'R': -1.7, 'S': -1.57, 'T': -1.9, 'V': -3.32, 'W': -3.73, 'Y': -3.19},
    'Q': {'A': -1.89, 'C': -2.85, 'D': -1.46, 'E': -1.42, 'F': -4.1, 'G': -1.66, 'H': -1.98, 'I': -3.67, 'K': -1.29, 'L': -4.04, 'M': -3.3, 'N': -1.71, 'P': -1.73, 'Q': -1.54, 'R': -1.8, 'S': -1.49, 'T': -1.9, 'V': -3.07, 'W': -3.11, 'Y': -2.97},
    'R': {'A': -1.83, 'C': -2.57, 'D': -2.29, 'E': -2.27, 'F': -3.98, 'G': -1.72, 'H': -2.16, 'I': -3.63, 'K': -0.59, 'L': -4.03, 'M': -3.12, 'N': -1.64, 'P': -1.7, 'Q': -1.8, 'R': -1.55, 'S': -1.62, 'T': -1.9, 'V': -3.07, 'W': -3.41, 'Y': -3.16},
    'S': {'A': -2.01, 'C': -2.86, 'D': -1.63, 'E': -1.48, 'F': -4.02, 'G': -1.82, 'H': -2.11, 'I': -3.52, 'K': -1.05, 'L': -3.92, 'M': -3.03, 'N': -1.58, 'P': -1.57, 'Q': -1.49, 'R': -1.62, 'S': -1.67, 'T': -1.96, 'V': -3.05, 'W': -2.99, 'Y': -2.78},
    'T': {'A': -2.32, 'C': -3.11, 'D': -1.8, 'E': -1.74, 'F': -4.28, 'G': -2.08, 'H': -2.42, 'I': -4.03, 'K': -1.31, 'L': -4.34, 'M': -3.51, 'N': -1.88, 'P': -1.9, 'Q': -1.9, 'R': -1.9, 'S': -1.96, 'T': -2.12, 'V': -3.46, 'W': -3.22, 'Y': -3.01},
    'V': {'A': -4.04, 'C': -4.96, 'D': -2.48, 'E': -2.67, 'F': -6.29, 'G': -3.38, 'H': -3.58, 'I': -6.05, 'K': -2.49, 'L': -6.48, 'M': -5.32, 'N': -2.83, 'P': -3.32, 'Q': -3.07, 'R': -3.07, 'S': -3.05, 'T': -3.46, 'V': -5.52, 'W': -5.18, 'Y': -4.62},
    'W': {'A': -3.82, 'C': -4.95, 'D': -2.84, 'E': -2.99, 'F': -6.16, 'G': -3.42, 'H': -3.98, 'I': -5.78, 'K': -2.69, 'L': -6.14, 'M': -5.55, 'N': -3.07, 'P': -3.73, 'Q': -3.11, 'R': -3.41, 'S': -2.99, 'T': -3.22, 'V': -5.18, 'W': -5.06, 'Y': -4.66},
    'Y': {'A': -3.36, 'C': -4.16, 'D': -2.76, 'E': -2.79, 'F': -5.66, 'G': -3.01, 'H': -3.52, 'I': -5.25, 'K': -2.6, 'L': -5.67, 'M': -4.91, 'N': -2.76, 'P': -3.19, 'Q': -2.97, 'R': -3.16, 'S': -2.78, 'T': -3.01, 'V': -4.62, 'W': -4.66, 'Y': -4.17},
}

# PCSK9 primary interface hotspot cluster (Section 2.1 of the paper),
# identified by ChimeraX contact-mapping against the 3M0C co-crystal
# structure: Ser372, Tyr374, Cys375, Thr377, Cys378, Phe379, Val380, Ser381.
PCSK9_HOTSPOT_RESIDUES = ["S", "Y", "C", "T", "C", "F", "V", "S"]

# Standard heavy-atom (non-hydrogen) count per amino acid residue as
# incorporated into a peptide chain (backbone N, CA, C, O plus side-chain
# heavy atoms). Used for a ligand-efficiency-style normalizer.
HEAVY_ATOM_COUNTS = {
    "G": 4, "A": 5, "S": 6, "C": 6, "P": 7, "V": 7, "T": 7,
    "D": 8, "N": 8, "I": 8, "L": 8, "M": 8,
    "E": 9, "Q": 9, "K": 9,
    "H": 10, "R": 11, "F": 11,
    "Y": 12, "W": 14,
}

# Residues treated as aromatic/hydrophobic "aggregation-prone" for the
# consecutive-run detector (proxy for beta-aggregation-promoting stretches,
# in the spirit of the Waltz algorithm without requiring its trained model).
AGGREGATION_PRONE = set("AILMFVWYC")


def hotspot_compatibility_score(seq, hotspot=None):
    """Mean Miyazawa-Jernigan contact favorability between every residue of
    the candidate peptide and every residue in the PCSK9 hotspot cluster.
    Returned as a positive "compatibility" score (higher = more favorable),
    i.e. the sign of the raw (negative-favorable) MJ values is flipped.
    This is a sequence-only, pre-docking proxy for spatial/structural
    complementarity with the known binding hotspot, not a substitute for
    actual docking.
    """
    seq_c = clean_seq(seq)
    hotspot = hotspot or PCSK9_HOTSPOT_RESIDUES
    if len(seq_c) == 0:
        return 0.0
    total = 0.0
    n_pairs = 0
    for p in seq_c:
        for h in hotspot:
            total += MJ_MATRIX[p][h]
            n_pairs += 1
    mean_mj = total / n_pairs
    return -mean_mj  # flip sign: higher = more favorable


def heavy_atom_count(seq):
    seq_c = clean_seq(seq)
    return sum(HEAVY_ATOM_COUNTS.get(a, 8) for a in seq_c)


def aggregation_penalty(seq, run_threshold=3):
    """Detects maximal runs of consecutive aggregation-prone (hydrophobic/
    aromatic) residues of length >= run_threshold. Returns a multiplicative
    fitness penalty in (0, 1]: 1.0 if no risky run is found, halved for
    each additional risky run detected (floored at 0.1). Also returns the
    longest run length and a simple charge-vs-hydrophobicity patch ratio
    for diagnostic reporting.
    """
    seq_c = clean_seq(seq)
    n = len(seq_c)
    if n == 0:
        return 1.0, 0, 0.0

    runs = []
    cur = 0
    for ch in seq_c:
        if ch in AGGREGATION_PRONE:
            cur += 1
        else:
            if cur >= run_threshold:
                runs.append(cur)
            cur = 0
    if cur >= run_threshold:
        runs.append(cur)

    n_hydrophobic = sum(1 for c in seq_c if c in AGGREGATION_PRONE)
    n_charged = sum(1 for c in seq_c if c in "DEKR")
    patch_ratio = n_hydrophobic / max(1, n_charged)

    penalty = 1.0
    for _ in runs:
        penalty *= 0.5
    penalty = max(penalty, 0.1)

    longest_run = max(runs) if runs else 0
    return penalty, longest_run, patch_ratio


def length_efficiency(predicted_pKd, seq):
    """Ligand-efficiency-style normalizer: predicted affinity per heavy atom.
    Prevents the GA from exploiting the affinity model's molecular-weight/
    aromaticity feature importance by simply growing longer sequences.
    """
    hac = heavy_atom_count(seq)
    if hac == 0:
        return 0.0
    return predicted_pKd / hac
