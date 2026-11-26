# Artifacts available on reasonable request

This public repository intentionally **omits** large and manuscript-specific artefacts. The following materials can be provided by the corresponding author **on reasonable request** for academic reuse and verification:

## 1. Trained policy weights (checkpoints)

- Location in the full project tree: `results/path2/checkpoints/`
- Contents: frozen Path-2 policy weights (PyTorch `.pt` files) used for same-trace admissibility, cross-driver transfer evaluation, scaling, and settlement re-runs reported in the paper
- Not redistributed here because of repository size and to keep the default clone lightweight

Place any received checkpoint files under:

```text
results/path2/checkpoints/
```

before running evaluation-only scripts such as `scripts/run_path2_c2_cross_driver.py --eval-only` or same-trace ρ evaluation that load archived policies.

## 2. Figure-generation code and plot assets

- Scripts that render manuscript figures (result plots and methodology diagrams) are **not** included in this release
- Source PNG/PDF figure assets used in the IET / IEEE manuscripts are likewise omitted

If you need these for reproduction of the published figures, contact the corresponding author and describe the intended academic use.

## 3. How to request

Email the corresponding author, Adil Afzal (adil@xeroai.com), with:

1. Your name and affiliation  
2. The artefact class you need (checkpoints and/or figure-generation code)  
3. A short statement of academic purpose  

We aim to respond with a download link or archive for legitimate research requests.
