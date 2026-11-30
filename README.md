# Decoupling Tactical Misalignment from Individual Decline in Elite Football

A quantitative proof-of-concept investigating whether a footballer's sudden output drop is caused by **intrinsic skill decline** or **tactical/spatial misalignment**.

## Mathematical Methodology
1. **2D Spatial Probability Distribution:** On-ball events $(x, y) \in [0, 120] \times [0, 80]$ are modelled using **Gaussian Kernel Density Estimation (KDE)** and discretized into a spatial grid.
2. **Kullback-Leibler (KL) Divergence:** Measures the information-theoretic shift between a player's peak-form spatial distribution $P(x,y)$ and slump-period distribution $Q(x,y)$:
   $$D_{KL}(P \parallel Q) = \sum_{x,y} P(x,y) \ln \left( \frac{P(x,y)}{Q(x,y)} \right)$$
3. **Shot Quality Isolation:** Compares mean Expected Goals per shot ($\text{xG/Shot}$) to distinguish finishing variance from positional deprivation.

## Case Study: Antoine Griezmann (WC 2018 vs. Barcelona 2020/21)
Using **StatsBomb Open Data**, this script compares Griezmann's central shadow-striker role for France (2018) against his displaced tactical role at FC Barcelona (2020/21), demonstrating measurable spatial drift away from central high-threat zones.

## How to Run
```bash
pip install -r requirements.txt
python slump_analysis.py
```
![Griezmann Spatial Shift](griezmann_spatial_shift.png)
