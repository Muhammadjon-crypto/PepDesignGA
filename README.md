# PepDesignGA — Hybrid Genetic-Algorithm Peptide Design Against PCSK9

A generative design tool that evolves novel candidate peptide sequences against a target
protein. Built as a companion tool to a wet-lab-adjacent PCSK9 inhibitor MD/MM-GBSA study;
the project's own DTYCVWF (wild type) / DTYCVWA (F7A mutant) result is used throughout as
a real, independently measured validation touchstone.

## What it does

Unlike a pure scoring model, this tool **searches** peptide sequence space rather than
just ranking a fixed candidate list. Starting from a random (optionally seeded) population
of peptides, a genetic algorithm applies mutation, crossover, tournament selection, and
elitism over many generations, scoring every candidate against a fitness function and
evolving the population toward better candidates.

**This repo documents two architectures, honestly, including the failure of the first one:**

- **v1 (global-only):** fitness = three independently trained XGBoost predictors (binding
  affinity, toxicity risk, hemolytic risk) and nothing else.
- **v2 (hybrid):** v1's global score plus three additional, non-machine-learned terms —
  a real published Miyazawa-Jernigan (1996) contact-potential-based PCSK9 hotspot
  compatibility score, a per-heavy-atom length-efficiency normalizer, and an
  aggregation-risk penalty.

v1 was built first and looked successful (higher predicted affinity than the project's own
wild-type peptide) until diagnostic analysis showed it was gaming its own affinity model's
feature importances (molecular weight and aromaticity) by simply growing longer, more
aromatic sequences. v2 was built specifically to correct this, and does: see Results below.

## Pipeline / files

| File | Role |
|---|---|
| `pepdesign_features.py` | Shared physicochemical features (Biopython) **and** the v2 hybrid descriptors: `hotspot_compatibility_score` (Miyazawa-Jernigan potential), `heavy_atom_count`/`length_efficiency`, `aggregation_penalty` |
| `train_affinity_model.py`, `train_model.py` | Build features + train/cross-validate the XGBoost affinity regressor on PepBenchmark `PPI_ba` (n=1433, leakage-safe protein-cold-split, 5 seeds) |
| `train_property_classifiers.py` | Train XGBoost toxicity and hemolytic-risk classifiers on PepBenchmark toxicity/hemolytic datasets (n≈4000-4300 each) |
| `validate_case_study.py` | Sanity-checks the affinity model against this project's own DTYCVWF/DTYCVWA MD-derived ΔG values |
| `pepdesign_predictors.py` | Loads the 3 trained XGBoost models, exposes `PeptideDesignPredictors.predict_all(seq)` including all v2 fields |
| `pepdesign_ga.py` | The genetic algorithm engine (`PeptideGA`), supports both v1 (`w_target=0, w_efficiency=0, use_aggregation_gate=False`) and v2 (default) weightings |
| `run_design.py` | Runs the full v2 design search against the PCSK9 receptor construct and reports results |

## Model performance (real, held-out metrics)

- Affinity regressor: Pearson r = 0.44 ± 0.09, Spearman ρ = 0.38 ± 0.12 across 5 cold-split seeds (vs. length-only baseline Pearson = 0.25)
- Toxicity classifier: held-out AUC = 0.83, accuracy = 0.75, F1 = 0.74
- Hemolytic classifier: held-out AUC = 0.88, accuracy = 0.80, F1 = 0.80

These are modest-to-good discriminative models, not oracle-accurate ones — see Limitations below.

## Design run results: v1 vs v2

Target: PCSK9 receptor-binding construct (residues 1-578 of UniProt Q8NBP7), matching the
mask used in this project's own gmx_MMPBSA protocol. Both runs: population 150, 60
generations, length range 5-12, seeded with DTYCVWF/DTYCVWA plus random initialization.

| Sequence | Length | Pred. pKd | Hotspot compat. (MJ) | Length efficiency | Aggregation status |
|---|---|---|---|---|---|
| DTYCVWF (WT) | 7 | 6.056 | 3.959 | 0.0932 | 1 run of 5 (penalized) |
| DTYCVWA (F7A) | 7 | 5.415 | 3.648 | 0.0918 | 1 run of 5 (penalized) |
| **WAYYVFYYQEAF (v1 best)** | 12 | **7.012** | 3.885 | 0.0589 | 1 run of 8 (penalized) |
| **FLRLF (v2 best)** | 5 | 6.775 | **4.832** | **0.1383** | **no run ≥3 (clean)** |

v1's best candidate has the highest raw predicted pKd of the four — but the lowest length
efficiency, confirming its "advantage" was mostly about being bigger, not being better per
atom. v2's best candidate (FLRLF, reproducible across 3 independent seeds: 42, 123, 7)
trades a little raw predicted affinity for a length efficiency 48% higher than WT and a
hotspot-compatibility score — derived entirely from 1996 published biophysics, independent
of any trained model — that exceeds even the project's own validated WT peptide.

Note the slightly uncomfortable honest finding in the last column: DTYCVWF and DTYCVWA
themselves trip the aggregation-risk heuristic. Treat this as evidence the proxy is coarse,
not as evidence the project's real, MD-validated peptide has an aggregation problem.

Files: `ga_top_candidates.csv` / `ga_convergence_history.csv` / `ga_convergence_plot.png`
(v1); `ga_top_candidates_v2.csv` / `ga_convergence_history_v2.csv` /
`ga_convergence_plot_v2.png` (v2); `v1_vs_v2_comparison.png` (side-by-side bar chart);
`tsne_sequence_space.png` + `tsne_embedding.csv` (sequence-space visualization of both
populations against the PepBenchmark training set).

## Limitations (important — read before over-claiming in the paper)

1. **The three XGBoost models are not PCSK9-specific**, in either architecture. They are
   trained on general peptide-protein/property benchmarks; PCSK9 was never in any training
   set. Predictions against PCSK9 are generalizations from target-agnostic models.
2. **The v2 hotspot-compatibility score is sequence-only.** It treats the PCSK9 hotspot as
   an unordered bag of 8 residues and sums pairwise Miyazawa-Jernigan contact potentials —
   it has no information about 3D arrangement, solvent accessibility, or geometric fit.
   A real docking calculation encodes all of this; this metric encodes none of it.
3. **The aggregation-risk penalty is a heuristic**, inspired by but not equivalent to a
   validated predictor like Waltz. Its threshold (3+ consecutive hydrophobic/aromatic
   residues) is a judgment call, not an empirically calibrated cutoff — as shown by the
   fact that it flags the project's own real, validated WT peptide.
4. **No physical docking or structural validation of any GA output, from either
   architecture.** The original DTYCVWF/DTYCVWA work was validated by real HPEPDOCK
   docking + 100ns GROMACS MD + MM-GBSA — a much higher bar than any score in this tool.
   Treat every GA-designed candidate as a computational hypothesis to prioritize for
   docking/MD or synthesis, never as a validated binder.
5. **Toxicity/hemolytic models are general peptide-property classifiers**, not specific to
   this design context — they flag peptides similar to known toxic/hemolytic peptides,
   which is a reasonable proxy but not a guarantee of safety.

## Suggested next steps

- Submit the top candidates from both architectures (e.g. `FLRLF`, `WAYYVFYYQEAF`) to
  HPEPDOCK or HDOCK against the same PCSK9 receptor structure used for DTYCVWF, exactly as
  was done for the original panel, to get a real structural/energetic sanity check. This
  cannot be automated from this repository — HPEPDOCK/HDOCK are interactive web servers.
- If any candidate docks well, run a shortened (e.g. 20-50ns) MD/MM-GBSA replicate as a
  cheaper first-pass filter before committing to a full 100ns production run.
- Consider retraining the affinity model with any PCSK9-specific data as it accumulates
  (i.e., feed the project's own MM-GBSA-labeled peptides back in as fine-tuning data) —
  currently the model has never seen a labeled PCSK9 example.
- Consider a real 3D docking-free structural proxy (e.g., PEP-FOLD or a lightweight
  peptide structure predictor) to replace the sequence-only MJ hotspot score with one that
  accounts for backbone geometry.
