# Code package (v5)

This folder contains Python scripts to reproduce the detailed-balance calculations and the main figures/tables.

## Requirements
- Python 3.10+
- numpy, scipy, pandas, matplotlib

## Quick start
From the `code/` directory:

```bash
python run_all.py --outdir ..
```

This will write outputs to:
- `../figures/`
- `../data/`

## Notes
- The manuscript and SI describe model assumptions (blackbody spectrum, split-spectrum windows, ERE penalty, reciprocal/no-mirror chain, and nonreciprocal Fan-style chain).
- The "nanophotonic proxy" used in Fig.7/8 is a broadband heuristic; see SI for discussion and how to replace it with a rigorous wavelength-resolved bound if desired.
