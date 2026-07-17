"""Run the GA peptide design pipeline against PCSK9 and validate the output.

Target construct: PCSK9_RECEPTOR (residues 1-578 of the full UniProt Q8NBP7
sequence), matching the receptor-binding-domain mask used in this project's
own gmx_MMPBSA protocol (validate_case_study.py).

Benchmarks for comparison: DTYCVWF (WT heptapeptide, this project's real
MD/MM-GBSA gold standard, dG=-25.14 kcal/mol at 80-100ns) and DTYCVWA
(F7A mutant, dG=-3.44 kcal/mol).
"""
import os
import sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pepdesign_predictors import PeptideDesignPredictors
from pepdesign_ga import PeptideGA

OUT_DIR = HERE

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
PCSK9_RECEPTOR = PCSK9_FULL[:578]

BENCHMARKS = {
    "DTYCVWF (WT, real MD dG=-25.14)": "DTYCVWF",
    "DTYCVWA (F7A mutant, real MD dG=-3.44)": "DTYCVWA",
}

if __name__ == "__main__":
    print(f"Target construct length: {len(PCSK9_RECEPTOR)} residues")
    predictors = PeptideDesignPredictors(PCSK9_RECEPTOR)

    print("\n=== Benchmark predictions (sanity check against real MD ground truth) ===")
    for label, seq in BENCHMARKS.items():
        p = predictors.predict_all(seq)
        print(f"{label}: predicted_pKd={p['predicted_pKd']:.3f}  "
              f"predicted_dG={p['predicted_dG_kcal_mol']:.2f} kcal/mol  "
              f"toxic_prob={p['toxic_prob']:.3f}  hemolytic_prob={p['hemolytic_prob']:.3f}  "
              f"hotspot_compat={p['hotspot_compat']:.3f}  length_eff={p['length_efficiency']:.4f}  "
              f"agg_mult={p['aggregation_penalty']:.3f} (longest_run={p['longest_hydrophobic_run']})")

    print("\n=== Running v2 hybrid-fitness genetic algorithm design (seeded with DTYCVWF/DTYCVWA + random init) ===")
    ga = PeptideGA(
        predictors,
        pop_size=150,
        min_len=5,
        max_len=12,
        n_generations=60,
        mutation_rate=0.15,
        indel_rate=0.03,
        crossover_rate=0.7,
        elite_frac=0.05,
        tournament_size=4,
        w_affinity=0.5,
        w_toxicity=0.25,
        w_hemolytic=0.25,
        w_global=0.4,
        w_target=0.3,
        w_efficiency=0.3,
        seed_sequences=["DTYCVWF", "DTYCVWA"],
        random_seed=42,
    )
    results = ga.run(verbose=True)

    hist_df = pd.DataFrame(ga.history)
    hist_df.to_csv(f"{OUT_DIR}/ga_convergence_history_v2.csv", index=False)

    top_df = pd.DataFrame(results[:25])
    top_df.to_csv(f"{OUT_DIR}/ga_top_candidates_v2.csv", index=False)

    print("\n=== Top 10 designed candidates (v2 hybrid fitness) ===")
    print(top_df.head(10).to_string(index=False))

    print("\n=== Comparison: best designed candidate vs. project benchmarks ===")
    best = results[0]
    wt_pred = predictors.predict_all("DTYCVWF")
    mut_pred = predictors.predict_all("DTYCVWA")
    print(f"Best designed candidate:  {best['peptide']} (length {len(best['peptide'])})")
    print(f"  predicted_pKd={best['predicted_pKd']:.3f}  predicted_dG={best['predicted_dG_kcal_mol']:.2f} kcal/mol  "
          f"toxic_prob={best['toxic_prob']:.3f}  hemolytic_prob={best['hemolytic_prob']:.3f}  "
          f"hotspot_compat={best['hotspot_compat']:.3f}  length_eff={best['length_efficiency']:.4f}  "
          f"agg_mult={best['aggregation_multiplier']:.3f}")
    print(f"WT DTYCVWF:               predicted_pKd={wt_pred['predicted_pKd']:.3f}  predicted_dG={wt_pred['predicted_dG_kcal_mol']:.2f} kcal/mol  "
          f"hotspot_compat={wt_pred['hotspot_compat']:.3f}  length_eff={wt_pred['length_efficiency']:.4f}")
    print(f"F7A DTYCVWA:              predicted_pKd={mut_pred['predicted_pKd']:.3f}  predicted_dG={mut_pred['predicted_dG_kcal_mol']:.2f} kcal/mol  "
          f"hotspot_compat={mut_pred['hotspot_compat']:.3f}  length_eff={mut_pred['length_efficiency']:.4f}")

    improvement_pkd = best["predicted_pKd"] - wt_pred["predicted_pKd"]
    improvement_eff = best["length_efficiency"] - wt_pred["length_efficiency"]
    print(f"\nBest candidate predicted pKd improvement over WT: {improvement_pkd:+.3f}")
    print(f"Best candidate length-efficiency improvement over WT: {improvement_eff:+.4f}")
    print("\nSaved: ga_convergence_history_v2.csv, ga_top_candidates_v2.csv")
