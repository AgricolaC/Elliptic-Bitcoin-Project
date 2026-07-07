## Exploratory Data Analysis: PCA & t-SNE Embeddings

The raw dataset contains dozens of abstract, anonymized tabular features. To understand the intrinsic difficulty of the classification task, we generated 2D projections of this feature space. We performed this embedding analysis to visually assess whether the illicit and licit classes are naturally separable, and to observe if the $\tau=43$ shock (the shutdown widely attributed to AlphaBay) fundamentally altered the geometry of the transaction space. 

By compressing the original feature space into 2 dimensions, we can evaluate how linearly separable the classes are (via PCA) and how they cluster locally (via t-SNE). 

> **The Temporal Confound**: Initial explorations often pool data across multiple time steps ($\tau \in \{1, 42, 43, 44, 49\}$). However, running dimensionality reduction on pooled temporal data is a massive confound. Baseline network activity and transaction volumes change significantly over time. If not carefully aligned, the resulting clusters may simply separate *time* rather than *intent*. To properly diagnose structural shocks (like the $\tau=43$ event), PCA and t-SNE spaces must be computed or aligned independently per time step to determine if cluster centroids shift or if the observations merely vanish. (Which we do, in later analysis)

### 1. PCA: Linear Feature Space Characteristics

Principal Component Analysis (PCA) performs a linear transformation, maximizing the variance captured in the first few components. 

| Metric | Class 0 (Licit) | Class 1 (Illicit) |
| --- | --- | --- |
| **Count** | 7,378 | 360 |
| **PCA 1 Mean** | 0.13 | -2.74 |
| **PCA 1 Std Dev** | 8.09 | 1.19 |
| **PCA 1 Range** | [-18.92, 247.40] | [-7.69, 0.64] |
| **PCA 1 Kurtosis**| 241.22 | 1.54 |

#### Analytical Insights & The "Devil's Advocate" Reality Check:
* **Illicit Homogeneity... or Just Volume Limitations?**: Illicit nodes occupy a highly constrained region in PCA 1 (max = $0.64$). While initially interpreted as behavioral homogeneity, it is critical to remember that in financial networks, PCA 1 is overwhelmingly dominated by **scale features** (total amount, fees, log-volume). The "tightness" of illicit transactions likely just means illicit actors rarely execute single, massive multi-million-dollar transactions.
* **Licit Heterogeneity (The "Whales")**: Licit transactions span a massive right tail (max PCA 1 = 247.4, kurtosis = 241), representing institutional exchange cold-wallets or mining pool payouts.
* **The Danger of PCA 1 Fixation**: By focusing on the massive linear variance of PCA 1, we risk being blind to the lower-variance dimensions (PCA 2 through PCA 10+) where the true behavioral divergence, routing mechanics, and topological complexities reside. Linear separability on PCA 1 only identifies whales; it does not identify criminals.

### 2. t-SNE: Non-Linear Local Clustering

t-Distributed Stochastic Neighbor Embedding (t-SNE) is non-linear and prioritizes keeping similar data points close together.

#### Analytical Insights & The Metric Trap:
* **The Perplexity Hyperparameter**: t-SNE is highly dependent on `perplexity`. If perplexity matches the size of smaller illicit sub-clusters, they form tight islands; if set too high or low, they bleed completely into the licit background. Therefore, any visual clustering must be rigorously cross-validated against different perplexity values.
* **The Metric Trap**: t-SNE does **not** preserve global distances, densities, or volumes; it only preserves local neighborhoods. The absolute coordinates (and therefore any "centers of gravity" or spatial variances) are arbitrary artifacts of the random initialization and optimization trajectory. We cannot describe the spatial variance of t-SNE coordinates as a descriptive property of the *underlying feature space*.
* **Manifold Interpretation**: While we cannot trust global positioning, local neighborhood preservation suggests that illicit nodes do not form one single, isolated island. Instead, they appear distributed in multiple small "pockets" scattered within the larger manifold of licit transactions.

### 3. Does $\tau=43$ Actually Move the Geometry? A Direct Answer

The opening question this section set out to answer — whether $\tau=43$ "fundamentally altered the geometry of the transaction space" — needs a direct, per-timestep answer, not just the pooled statistics above. Tracking PC1 separation (= $|$mean illicit PC1 − mean licit PC1$|$) across key timesteps:

| $\tau$ | Regime | Illicit $n$ | PC1 separation | Illicit PC1 std | Reading |
| :---: | --- | ---: | ---: | ---: | --- |
| 1 | pre-shock | 17 | 3.03 | — | Fragile: tiny, behaviourally diverse population |
| 42 | pre-shock | 239 | **3.02** | 0.60 | Clearest geometric signal; clean, stable target |
| 43 | **shock** | 24 | **0.60** | **0.08** | Survivors drift into the licit region; a single tight archetype |
| 44 | recovery | 24 | 1.12 | — | Partial re-separation; the series-max-MMD step |
| 49 | recovery | 56 | 5.11 | — | New illicit population, stronger separation than pre-shock |

At $\tau=43$ the separation collapses from 3.02 to 0.60 and the illicit PC1 std falls to 0.08 — the 24 survivors genuinely occupy a narrower, more homogeneous region of the space than the 239 pre-shock illicit nodes did. This is real movement, but it is **geometric evidence of a subpopulation shift, not a representational collapse**: propagation still preserves separability at $\tau=43$ (see `diagnostic_falsification_report.md`), so the classes remain distinguishable even as the illicit cluster itself relocates.

**Honesty caveat:** two extreme licit outliers at PC1≈247 inflate the raw $\tau=43$ licit standard deviation from ~1.1 to ~9.6. With those two points removed, the licit distribution at $\tau=43$ is actually *narrower* than at $\tau=42$ — don't let the outliers carry the interpretation of "licit spread out while illicit contracted."

### Conclusion & Modeling Implications

1. **Illicit behavior is not randomly distributed**; it occupies a specific, dense sub-region of the feature space (as proven by the incredibly tight PCA variance).
2. **"Normal" is diverse**: Licit nodes show massive variance, reflecting many different typologies of normal economic behavior.
3. **Model Selection**: The overlap in the dense regions of the feature space means that simple linear classifiers will struggle. We will need models capable of learning complex, non-linear decision boundaries—such as **XGBoost, Random Forests, or multi-layer Neural Networks**—to carve out the specific "pockets" of illicit behavior identified by t-SNE.

Since the variance of illicit nodes is so tight, techniques like One-Class SVM or Isolation Forests trained *only* on Licit nodes might actually misclassify illicit nodes as "normal" because they sit in the dense center of the distribution. It's the extreme Licit nodes (the whales) that look like "anomalies" in the linear space! Supervised or semi-supervised methods will be required.
