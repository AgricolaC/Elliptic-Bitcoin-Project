## Diagnostic & Falsification Analysis: The $\tau=43$ Anomaly

> **Why we did this**: To rigorously test our hypothesis that the $\tau=43$ anomaly was caused by a sudden collapse in geometric feature space or graph topology (Broadcast Bias). We needed to know if the features broke, or if the failure was a label-prior collapse, a subpopulation shift, or some combination of the two.

Our intuition of this dataset was that the catastrophic model failure at $\tau=43$ was due to "Representational Collapse" or "Graph Structure Drift". We performed this multi-faceted diagnostic analysis to rigorously test that hypothesis — and, where the evidence pointed elsewhere, to characterize what actually happened instead.

A critical challenge in the Elliptic Bitcoin dataset is the notorious performance degradation around time step $\tau=43$ (widely associated with the darknet market shutdown of AlphaBay). Our initial hypothesis has been that this event caused **"Representational Collapse"** or **"Broadcast Bias"**—the idea that the underlying geometric features or graph structure suddenly shifted, making illicit and licit nodes indistinguishable.

By triangulating `falsification_log.csv`, `label_separability.csv`, `topological_diagnostics.csv`, and `eda_drift.csv`, we test three hypotheses directly: representational collapse (falsified), label-prevalence collapse (supported), and illicit-subpopulation composition shift (partly supported). The result is not a single cause — it is two of the three, holding at once on different clouds.

### 1. Covariate Drift (`eda_drift.csv`): No Anomalous Feature Shift *at* the Shock

We measure covariate drift as the distributional distance between **consecutive** snapshots ($\tau-1 \rightarrow \tau$), on features standardized with a scaler fit only on the training steps. Two metrics are used: **MMD** (Maximum Mean Discrepancy, an RBF-kernel two-sample statistic) on the full feature vector, and the **Wasserstein / optimal-transport distance** on a fixed 3-component PCA projection.

| Time Step ($\tau$) | MMD ($\tau-1\rightarrow\tau$) | Wasserstein ($\tau-1\rightarrow\tau$) |
| :---: | :---: | :---: |
| 42 | 0.0034 | 0.93 |
| **43 (shock)** | 0.0128 | 1.07 |
| **44** | **0.0406** | 1.41 |
| 45 | 0.0150 | 2.51 |
| 46 | 0.0294 | 2.79 |

* **The $\tau=43$ "jump" is a baseline artifact**: Against $\tau=42$ alone, the step to $\tau=43$ looks like a ~4x MMD increase—but $\tau=42$ is a local *minimum* of the drift series. Ranked against all 48 consecutive-step transitions, the $\tau=43$ MMD ($0.0128$) ranks only **16th of 48**, below ordinary pre-shock transitions such as $\tau=7$ ($0.028$), $\tau=41$ ($0.022$), and $\tau=25$ ($0.022$); and the $\tau=43$ Wasserstein ($1.07$) ranks **44th of 48—among the smallest single-step shifts in the entire timeline**. There is no anomalous covariate drift *at* the shock.
* **The real anomaly is one step later**: The $\tau=43\rightarrow44$ transition carries the **largest MMD of the whole series** ($0.0406$). The feature distribution is essentially undisturbed at the moment illicit nodes vanish ($\tau=43$) and shifts most sharply only *afterward* ($\tau=44$). This is the signature of a **label-prior (prevalence) shift**, not a feature-space collapse, and it is consistent with the project's overall finding that covariate drift is stable at the shock itself.

### 2. Label Separability (`label_separability.csv`): The Failure Is at the Classifier Head, Not the Representation

**Broadcast Bias** is a known failure mode of message-passing GNNs: when a minority-class node is surrounded by majority-class neighbors, one round of neighborhood aggregation pulls its embedding toward the majority, erasing the signal. If the $\tau=43$ collapse were caused by Broadcast Bias, propagating features through the graph would make the classes *less* separable than the raw node features. We test this directly, running a two-sample permutation test between the illicit and licit feature clouds (separable = permutation $p<0.05$) at $\tau=43$ across **10 seeds** and **1,000 label permutations per seed** (the $1/1001$ granularity of the committed $p$-values), on (a) **raw** node features and (b) features after **one hop of symmetric graph propagation** (the aggregation a GNN layer performs):

| Representation | Separable seeds (of 10) | $p$-value range |
| --- | :---: | --- |
| Raw node features | 8 / 10 | 0.003 – 0.065 |
| One-hop propagated features | **10 / 10** | 0.002 – 0.046 |

* **Broadcast Bias is falsified at the tested depth**: Propagation does *not* degrade separability at $\tau=43$—it slightly improves it (8→10 seeds). The illicit class is still linearly distinguishable *after* the aggregation that Broadcast Bias would have destroyed. The catastrophic $\tau=43$ failure is therefore **not** a loss of representational information; it is a **classifier-head failure driven by class imbalance**—with only 24 illicit nodes, threshold calibration and the decision boundary become unstable even though the features remain separable.
* **Two honest caveats**: (i) only single-hop propagation was tested, so Broadcast Bias is ruled out *at $K=1$*, not at arbitrary depth; (ii) the $\tau=43$ test rests on only 24 illicit nodes and is flagged low-confidence—the direction (separable, consistent across all 10 seeds) is trustworthy, but the effect size at this single step should not be over-interpreted.

### 3. The MMD Canary (`falsification_log.csv`): A Real, Significant Illicit-Only Shift

Sections 1–2 test the **whole-cloud** feature distribution and find it quiet at $\tau=43$. `falsification_log.csv` runs a third, narrower test — a dual-cloud MMD canary that additionally isolates the **illicit-only** distribution:

| Test | Statistic | Threshold | Legacy verdict | Corrected verdict |
|---|---|---|---|---|
| Cloud A — all nodes (`MMD_canary_Base`) | median Z = 0.054 | 3.0 | SILENT | SILENT |
| Cloud B — illicit only (`ClassCond_Illicit`) | median Z = 6.17 | 3.0 | SILENT | — |
| Cloud B — permutation test | p ≈ 0.0 | 0.05 | — | **SIGNIFICANT** |

Cloud A confirms Sections 1–2: the whole-population distribution is unremarkable at $\tau=43$. Cloud B tells a different story: median Z=6.17 is nearly double the 3.0 threshold, yet the raw CSV's rank-based gate logs it as `SILENT`. **This is a known discrepancy, not a hidden result**: the original gate additionally required the shift to rank 1st of 48 by magnitude — a descriptor borrowed from the topological-exceptionality test, not a significance criterion — which a 24-point illicit-only cloud cannot reliably achieve regardless of how real the shift is. Re-scored under the **corrected, significance-based gate** (permutation $p \le 0.05$), Cloud B **fires**: $p \approx 0$, so the illicit subpopulation shows a real, statistically significant geometric shift that the whole-cloud metrics in Sections 1–2 are structurally blind to (the 24 illicit nodes are under 0.5% of the ~5,000 $\tau=43$ nodes).

This does **not** contradict Sections 1–2 — an unconditional (Cloud A) metric measured over the whole population is, by construction, insensitive to a shift confined to a 0.5%-sized sub-cloud.

**Why the persistent-homology arm was never run**: falsifying representational collapse (H1, below) did not make PH unnecessary — Cloud B's significant result is exactly the kind of signal a topological-exceptionality test would want to characterize further. It was skipped because **N=24 is underpowered** for a clean persistence-diagram signature (this class of test typically wants ~300+ points), not because there was nothing left to check. `topological_diagnostics.csv` logs the H3 shuffle-null as `DEFERRED: needs PH Wasserstein matrix` — stated plainly here rather than left implicit.

### 4. The Three Hypotheses (Three-Arm Falsification: Drift, Separability, Illicit-Conditional Canary)

For each hypothesis we state **what would collapse if it were true** and **what the measurement actually shows**.

**H1 — Representational / broadcast-bias collapse. *Verdict: REJECTED (at $K=1$).*** *Prediction if true:* one hop of propagation reduces separability and covariate drift spikes at the shock. *What the data shows:* separability **holds and slightly improves** under one-hop propagation (raw **8/10**, propagated **10/10** seeds; 1,000 permutations/seed), and shock-step covariate drift is unremarkable (**16th of 48** by MMD). The thing predicted to collapse did not.

**H2 — Label-prior (prevalence) collapse. *Verdict: SUPPORTED — the load-bearing driver of the classifier-head failure.*** *Prediction if true:* the labeled positive base rate drops sharply while the representation and macro topology stay intact. *What the data shows (measured):* labeled illicit count **239 → 24** in one step, macro topology flat (mean degree 2.379→2.350, density ~0.00046); the largest whole-cloud MMD in the entire series lands one step later ($\tau=43\to44$), the temporal signature of a prior-shift event rather than a feature-space event. *Corroborating (documented, external):* Weber et al. (2019) report that a Random Forest **retrained as new data arrives** still fails to recover illicit-class F1 after the shutdown — so retraining, the standard fix for drift, does not rescue the shock step, implicating sample scarcity rather than a learnable boundary shift. **This does not stand alone**: Section 3 shows the 24 survivors are also a real, measured subpopulation shift (H3) — the head is starved of examples that are themselves behaviourally atypical, not just few in number.

**H3 — Subpopulation composition shift. *Verdict: PARTLY SUPPORTED.*** *Prediction if true:* the illicit-only feature distribution shifts even though the whole-cloud distribution (H1) stays quiet. *What the data shows (measured):* Section 3's Cloud B canary fires under the corrected significance gate (median Z=6.17, permutation $p\approx0$); PCA shows the illicit centroid drifting from **−2.69 to −0.59** with standard deviation compressed to **0.08** — the 24 $\tau=43$ nodes form a single tight behavioural archetype, dissolved among licit neighbours in t-SNE rather than clustering into a visible pocket (consistent with only 9 illicit–illicit edges surviving at $\tau=43$; see `eda_homophily_analysis.md`). *What remains unresolved:* whether this reflects **survivorship bias** (a differential-inclusion selection effect on which illicit behaviours get labeled at $\tau=43$) or **genuine concept drift** ($P(Y\mid X)$ itself changing) cannot be distinguished with what we measured — we have covariate shift $P(X\mid Y{=}1)$, not $P(Y\mid X)$, and the persistent-homology arm that would resolve this (Section 3) was never executed because N=24 is underpowered. (Elliptic nodes carry no cross-temporal edges, so nothing literally "survives" structurally across steps — the $\tau=43$ population is differently *composed*, not a thinned residue of $\tau=42$'s.)

### 5. The Two-Event Model (Synthesis)

Triangulating Sections 1–4, the $\tau=43$ shock decomposes into **two orthogonal events on different clouds, at different steps**:

* **Event A — $\tau=42\to43$ — illicit prevalence collapse + illicit-conditional composition shift.** Labelled illicit count **239 → 24** (H2), and that 24-node population genuinely shifts (Cloud B fires; PCA centroid −2.69 → −0.59, std → 0.08) (H3). Both facts live **only in the illicit-only metric** — the whole-cloud geometry stays quiet (MMD rank 16/48, Wasserstein rank 44/48).
* **Event B — $\tau=43\to44$ — network-wide majority reorganisation.** The whole-network feature distribution reorganises (series-max MMD, rank 1/48), driving the recovery-phase graph-overfitting problem documented in `wf_temporal_analysis.md`. This is **invisible in the illicit-only metric** — the labelled illicit count stays at 24 at $\tau=44$ (different transactions).

The two events sit on different clouds (minority vs. majority) and at different steps, which is exactly why a single whole-cloud drift curve looks unremarkable at $\tau=43$, and why treating "$\tau=43$ = one geometric shock" as a single event misses both the real illicit-only shift (Event A / H3) and the later majority reorganisation (Event B) that graph models actually trip over during recovery (see `wf_temporal_analysis.md`'s "Graph Recovery Trap"). Together, Events A and B explain the collapse without invoking representational failure (H1, falsified): the classifier head is starved of minority examples (H2) that are themselves behaviourally atypical (H3), while the majority network reorganizes on a separate, later timescale (Event B) that deep graph models mistake for part of the same shock.

### Conclusion & Modeling Takeaways

Triangulating the five diagnostics, the $\tau=43$ anomaly resolves into a clear picture — **not one cause, but two, on different clouds**:

1. **Label-prior collapse (H2) is the load-bearing driver of the classifier failure, but it does not act alone**: the dominant illicit subpopulation vanishes (239→24 labelled illicit nodes), an order-of-magnitude drop in the positive base rate that starves the classifier head. Section 3's MMD canary shows this is compounded by a real, **measured** subpopulation shift (H3, not merely inferred): the 24 survivors form a significantly-shifted, behaviourally atypical composition (Cloud B fires, $p\approx0$; PCA centroid −2.69→−0.59, std→0.08). Both facts are needed to explain the failure — the count collapse starves the head, and the composition shift means the few remaining positives don't even resemble the historical illicit distribution.
2. **No *unconditional* geometric shift *at* the shock**: Whole-population covariate drift at $\tau=43$ is unremarkable (16th of 48 steps by MMD; near-lowest by Wasserstein). The largest single-step feature shift is the $\tau=43\rightarrow44$ transition (series-maximum MMD)—the network re-organizes *after* the shock, not during it (Event B, Section 5). This unconditional metric is by construction blind to the illicit-only migration Section 3's canary measures directly.
3. **The representation survives; the classifier head does not**: Both raw and one-hop-propagated features remain class-separable at $\tau=43$, so Broadcast Bias (H1) is falsified at the tested depth. The $\tau=43$ failure is head-level, driven by class imbalance *and* the composition of the surviving positives — not representational collapse.

That post-shock re-organization ($\tau\ge44$, Event B) is where deep graph models struggle: having baked the pre-shock neighborhood topology into their features, they generalize poorly once the recovery-phase graph diverges—a form of *topological overfitting* against an illicit landscape that no longer exists. This is a recovery-phase effect, distinct from the $\tau=43$ imbalance-and-composition failure above.

**Actionable Modeling Strategy**: Because the $\tau=43$ failure is head-level (imbalance plus a shifted positive composition, not smeared embeddings), the levers are:
- 1. **Class-imbalance handling** at the head (loss reweighting, calibrated thresholds, resampling) for the shock step, where only ~24 illicit nodes exist.
- 2. **Depth-robustness check**: Broadcast Bias is ruled out only at $K=1$; if deep propagation is used, re-test separability of the deeper embeddings before assuming they survive.
- 3. **Recovery adaptation**: For $\tau\ge44$, prefer mechanisms that down-weight stale topology (exponential decay of multiscale features, walk-forward retraining) over static deep aggregation.
- 4. **Composition-aware evaluation**: because the shock survivors are a distinct behavioural archetype (H3), consider calibrating or evaluating separately for "typical" vs. "atypical" illicit examples rather than assuming post-shock positives are drawn from the same distribution as pre-shock positives.

### Limitations of the Falsification

Stated in the author's voice, so the diagnostics are not over-read:

- The separability test is **within-snapshot**: it evidences representation integrity at a fixed $\tau$ (falsifying representational collapse **at $K=1$**), and does **not** measure or exclude **cross-time concept drift** ($P(Y\mid X)$ boundary shift).
- Broadcast bias is ruled out only at **one hop**; deeper embeddings were not tested.
- The shock step rests on **~24 positives** and is flagged low-confidence.
- The AlphaBay / July-2017 attribution is **inferred from an anonymized timeline** (no published $\tau\to$calendar mapping) and coincides with Operation Bayonet, which also seized the Hansa market — the specific-market attribution is inferential; the mechanism findings do not depend on it.
- The tabular-vs-graph **feature-selection advantage is a hypothesis**; the 94-vs-166 ablation was **not run**.
- The **subpopulation-shift** finding (H3) is measured via the illicit-conditional MMD canary (Cloud B fires, $p\approx0$) and PCA centroid drift — but whether it reflects survivorship bias or genuine concept drift is unresolved, since the persistent-homology arm that would distinguish them was never run (N=24 underpowered; see Section 3).
- Covariate-drift metrics in Sections 1 and 5 are **unconditional** (all nodes) and low-dimensional (3-component PCA for Wasserstein), so they are insensitive to illicit-specific migration — that is precisely why Section 3's illicit-conditional canary is a separate, necessary test.
- **Known documentation discrepancy**: the `SILENT` string on the Cloud-B row of the raw `falsification_log.csv` (Section 3) reflects the legacy rank-based gate, not the corrected significance-based gate — the corrected gate resolves Cloud B to *fires*. This is a superseded label, not a second, contradictory finding.
