"""Genetic algorithm for de novo peptide design against a target protein.

v2 "hybrid" architecture. The v1 version of this tool combined only three
global, target-agnostic XGBoost predictors (affinity, toxicity, hemolytic
risk) into fitness. Reviewer feedback correctly identified that this let the
GA "game" the affinity model's own feature importances (dominated by peptide
molecular weight and aromaticity) by simply growing longer, more aromatic
sequences, rather than actually getting better at binding PCSK9 specifically.

This version combines four terms into a hybrid fitness score:
  1. Global score: the original three-model XGBoost combination.
  2. Target-specific score: a Miyazawa-Jernigan-potential-based sequence
     compatibility score against the known PCSK9 hotspot residues
     (Ser372, Tyr374, Cys375, Thr377, Cys378, Phe379, Val380, Ser381).
  3. Length-efficiency score: predicted affinity per heavy atom (a
     ligand-efficiency-style term), which directly counteracts the
     molecular-weight-exploitation failure mode above.
  4. Aggregation-risk penalty: a multiplicative gate that punishes
     sequences containing long consecutive runs of hydrophobic/aromatic
     residues (a simple developability/aggregation-propensity proxy).

See pepdesign_features.py for the implementation of terms 2-4.
"""
import random
import numpy as np

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")


class PeptideGA:
    def __init__(
        self,
        predictors,
        pop_size=200,
        min_len=5,
        max_len=12,
        n_generations=80,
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
        use_aggregation_gate=True,
        seed_sequences=None,
        random_seed=42,
    ):
        self.predictors = predictors
        self.pop_size = pop_size
        self.min_len = min_len
        self.max_len = max_len
        self.n_generations = n_generations
        self.mutation_rate = mutation_rate
        self.indel_rate = indel_rate
        self.crossover_rate = crossover_rate
        self.n_elite = max(1, int(elite_frac * pop_size))
        self.tournament_size = tournament_size
        # sub-weights within the "global" (target-agnostic ML) component
        self.w_affinity = w_affinity
        self.w_toxicity = w_toxicity
        self.w_hemolytic = w_hemolytic
        # top-level hybrid weights across global / target-specific / efficiency
        self.w_global = w_global
        self.w_target = w_target
        self.w_efficiency = w_efficiency
        self.use_aggregation_gate = use_aggregation_gate
        self.seed_sequences = seed_sequences or []
        self.rng = random.Random(random_seed)
        self.np_rng = np.random.default_rng(random_seed)

        self.history = []  # per-generation summary stats
        self._cache = {}

    # ---------- population init ----------
    def _random_peptide(self):
        length = self.rng.randint(self.min_len, self.max_len)
        return "".join(self.rng.choice(AMINO_ACIDS) for _ in range(length))

    def init_population(self):
        pop = []
        for seq in self.seed_sequences:
            pop.append(seq)
        while len(pop) < self.pop_size:
            pop.append(self._random_peptide())
        return pop[: self.pop_size]

    # ---------- evaluation ----------
    def _predict(self, seq):
        if seq not in self._cache:
            self._cache[seq] = self.predictors.predict_all(seq)
        return self._cache[seq]

    @staticmethod
    def _minmax_norm(arr):
        span = arr.max() - arr.min()
        if span > 1e-9:
            return (arr - arr.min()) / span
        return np.zeros_like(arr)

    def evaluate(self, population):
        preds = [self._predict(seq) for seq in population]
        pkds = np.array([p["predicted_pKd"] for p in preds])
        tox = np.array([p["toxic_prob"] for p in preds])
        hemo = np.array([p["hemolytic_prob"] for p in preds])
        hotspot = np.array([p["hotspot_compat"] for p in preds])
        eff = np.array([p["length_efficiency"] for p in preds])
        agg_mult = np.array([p["aggregation_penalty"] for p in preds])

        aff_norm = self._minmax_norm(pkds)
        global_score = (
            self.w_affinity * aff_norm
            + self.w_toxicity * (1 - tox)
            + self.w_hemolytic * (1 - hemo)
        )
        target_norm = self._minmax_norm(hotspot)
        eff_norm = self._minmax_norm(eff)

        gate = agg_mult if self.use_aggregation_gate else np.ones_like(agg_mult)
        hybrid = (
            self.w_global * global_score
            + self.w_target * target_norm
            + self.w_efficiency * eff_norm
        ) * gate

        diag = {
            "pkds": pkds, "tox": tox, "hemo": hemo,
            "hotspot": hotspot, "eff": eff, "agg_mult": agg_mult,
            "global_score": global_score, "target_norm": target_norm, "eff_norm": eff_norm,
        }
        return hybrid, diag

    # ---------- operators ----------
    def _mutate(self, seq):
        seq = list(seq)
        for i in range(len(seq)):
            if self.rng.random() < self.mutation_rate:
                seq[i] = self.rng.choice(AMINO_ACIDS)
        # occasional insertion / deletion, length-bounded
        if self.rng.random() < self.indel_rate:
            if len(seq) < self.max_len and (len(seq) <= self.min_len or self.rng.random() < 0.5):
                pos = self.rng.randint(0, len(seq))
                seq.insert(pos, self.rng.choice(AMINO_ACIDS))
            elif len(seq) > self.min_len:
                pos = self.rng.randint(0, len(seq) - 1)
                del seq[pos]
        return "".join(seq)

    def _crossover(self, seq_a, seq_b):
        if self.rng.random() > self.crossover_rate:
            return seq_a, seq_b
        cut_a = self.rng.randint(1, len(seq_a) - 1) if len(seq_a) > 1 else 1
        cut_b = self.rng.randint(1, len(seq_b) - 1) if len(seq_b) > 1 else 1
        child1 = seq_a[:cut_a] + seq_b[cut_b:]
        child2 = seq_b[:cut_b] + seq_a[cut_a:]
        child1 = child1[: self.max_len] if len(child1) > self.max_len else child1
        child2 = child2[: self.max_len] if len(child2) > self.max_len else child2
        if len(child1) < self.min_len:
            child1 = child1 + "".join(self.rng.choice(AMINO_ACIDS) for _ in range(self.min_len - len(child1)))
        if len(child2) < self.min_len:
            child2 = child2 + "".join(self.rng.choice(AMINO_ACIDS) for _ in range(self.min_len - len(child2)))
        return child1, child2

    def _tournament_select(self, population, fitness):
        idxs = self.rng.sample(range(len(population)), self.tournament_size)
        best_idx = max(idxs, key=lambda i: fitness[i])
        return population[best_idx]

    # ---------- main loop ----------
    def run(self, verbose=True):
        population = self.init_population()

        for gen in range(self.n_generations):
            fitness, diag = self.evaluate(population)
            order = np.argsort(-fitness)

            self.history.append({
                "generation": gen,
                "best_fitness": float(fitness[order[0]]),
                "mean_fitness": float(fitness.mean()),
                "best_pKd": float(diag["pkds"][order[0]]),
                "mean_pKd": float(diag["pkds"].mean()),
                "best_hotspot_compat": float(diag["hotspot"][order[0]]),
                "best_length_efficiency": float(diag["eff"][order[0]]),
                "mean_length_efficiency": float(diag["eff"].mean()),
                "best_seq": population[order[0]],
                "best_seq_length": len(population[order[0]]),
                "mean_seq_length": float(np.mean([len(s) for s in population])),
            })
            if verbose and (gen % 10 == 0 or gen == self.n_generations - 1):
                print(f"gen {gen:3d}: best_fitness={fitness[order[0]]:.4f} "
                      f"best_pKd={diag['pkds'][order[0]]:.3f} "
                      f"best_len_eff={diag['eff'][order[0]]:.4f} "
                      f"seq={population[order[0]]} (len {len(population[order[0]])})")

            # elitism
            elite = [population[i] for i in order[: self.n_elite]]

            # build next generation
            next_pop = list(elite)
            while len(next_pop) < self.pop_size:
                parent_a = self._tournament_select(population, fitness)
                parent_b = self._tournament_select(population, fitness)
                child_a, child_b = self._crossover(parent_a, parent_b)
                next_pop.append(self._mutate(child_a))
                if len(next_pop) < self.pop_size:
                    next_pop.append(self._mutate(child_b))

            population = next_pop[: self.pop_size]

        # final evaluation + ranking
        fitness, diag = self.evaluate(population)
        order = np.argsort(-fitness)
        results = []
        seen = set()
        for i in order:
            seq = population[i]
            if seq in seen:
                continue
            seen.add(seq)
            results.append({
                "peptide": seq,
                "fitness": float(fitness[i]),
                "predicted_pKd": float(diag["pkds"][i]),
                "predicted_dG_kcal_mol": -1.364 * float(diag["pkds"][i]),
                "toxic_prob": float(diag["tox"][i]),
                "hemolytic_prob": float(diag["hemo"][i]),
                "hotspot_compat": float(diag["hotspot"][i]),
                "length_efficiency": float(diag["eff"][i]),
                "aggregation_multiplier": float(diag["agg_mult"][i]),
            })
        return results
