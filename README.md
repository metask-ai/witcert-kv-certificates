# witcert-kv-certificates

Artifacts, guards, and machine-checked proofs for the paper
**"WitCert: Sound Runtime Risk Observability and Gating for KV-Cache
Quantization"** (Metask Lab).

Built for lowest-cost verification: **every number in the paper
regenerates from the frozen artifacts shipped here, and a claim guard
fails the build on any mismatch.**

## One-command reproduction

```bash
pip install -r requirements.txt   # matplotlib + mpmath; L0 needs stdlib only
bash reproduce.sh                 # L0 numbers -> L1 figures -> L2 gates, single verdict at the end
```

Tested environment: Python 3.9.6 / matplotlib 3.9.4 on macOS and Linux;
no GPU, no network access, no model weights required. The Lean layer is
pinned by `formal/lean-toolchain` and run separately (see below).

## 30-second verification (no GPU, Python 3.9+ only)

```bash
python3 tools/make_canon.py          # regenerate the frozen-number canon from run artifacts
python3 tests/test_paper_claims.py   # every paper number must appear and match — or FAIL
```

`ALL PAPER CLAIM CHECKS PASSED` means every quantitative claim traces to
a JSON artifact under `experiments/out/` or `experiments/out_siteB/`.

## Layered reproduction

| Layer | What it verifies | Command | Needs | Time |
|---|---|---|---|---|
| L0 | every paper number ↔ artifact | `python3 tools/make_canon.py && python3 tests/test_paper_claims.py` | Python 3.9 | < 1 min |
| L1 | figures regenerate | `python3 tools/make_figs.py` | + matplotlib | < 1 min |
| L2 | certificate mathematics self-checks | `python3 tests/test_certificates.py && python3 tests/test_independent_crosscheck.py` | Python + mpmath | minutes |
| L3 | all Lean theorems, zero `sorry`, standard axioms only | `cd formal && bash check_all.sh` | elan + Mathlib cache | ~30 min first run |
| L4 | serving-stack integration reruns | — | private patches + GPUs | see boundary below |

## What is here / not here

Here: frozen artifacts for every cited number, the canon/claim/figure
generators, the certificate self-check suites, and the complete Lean
development (three standard axioms only).

Not here: the measurement-platform implementation and the serving-stack
patches (they modify a third-party numeric path); their measured outputs
are shipped, and the paper states this boundary explicitly.

## Requirements

- Python ≥ 3.9; L1 needs `matplotlib`; L2 needs `mpmath`
- Lean 4 via `elan` for L3

## License

Apache-2.0 (see `LICENSE`). Please cite the paper (arXiv id to appear).
