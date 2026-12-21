# Contributing to xaglab

Thank you for considering contributing to xaglab! This is a research/engineering
toolkit for the VQCC dfthcsos angle-loader task. It **only measures** and never
submits to the Kaggle competition.

## Ground rules

- **No competition strategy.** This toolkit measures, verifies, and searches
  XAG circuits. It does not run competition strategy and never submits anything
  to Kaggle.
- **Never modify the official verifier.** `/tmp/qcc_comp/verifiers/dfthcsos/verify.py`
  is wrapped read-only.
- **Determinism.** Every run takes a seed; identical seed + inputs must produce
  identical output hash.
- **Clear errors.** Invalid circuits are rejected with the exact reason
  (which check, which address/bit). Never fail silently.

## How to contribute

1. Fork the repo and create a feature branch from `main`.
2. Install dev dependencies: `make install` then `pip install --break-system-packages -e ".[dev]"`.
3. Make your changes.
4. Add or update tests under `tests/`.
5. Run `make test` — it must complete in < 10 minutes on 2 cores.
6. Run `ruff check xaglab tests` and `ruff format --check xaglab tests`.
7. Update docs if your change affects user-facing behavior.
8. Commit with a clear message and open a pull request.

## Areas that need help

- Exact small-block SAT synthesis (`xaglab/synth/exact.py`, `sat_encoder.py`) —
  needs a real Tseitin encoding wired to pysat/CaDiCaL.
- Sign-flip-chain generator (`xaglab/synth/signflip.py`) — needs to reproduce
  public slot0 structure from F alone.
- Multi-thread parallel LNS workers (`xaglab/synth/lns.py`) — currently
  single-threaded MVP with a worker skeleton.
- Phase fixup synthesis (`xaglab/synth/phase.py`, `xaglab/verify/phase.py`) —
  needs a complete stabilizer-free phase-polynomial tracker.
- Emitter X-conjugation and schedule-driven workspace reuse.

## Reporting issues

Please use GitHub issues. Include:
- xaglab version (`python3 -m xaglab --version` or check `__version__`)
- Python and C++ compiler versions
- The circuit file(s) involved (if reproducible)
- The exact error message and steps to reproduce

## License

MIT. By contributing, you agree your contributions are licensed under MIT.
