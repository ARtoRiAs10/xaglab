# Security Policy

## Supported Versions

| Version | Supported          |
|---------|--------------------|
| 0.1.x   | :white_check_mark: |

## Reporting a Vulnerability

Please disclose security vulnerabilities responsibly. Do not file a public
issue for security concerns. Instead, contact the maintainer directly.

xaglab is a measurement toolkit for quantum circuit compilation research. It
does not handle user secrets, credentials, or payment data, and it never
submits anything to external services or the Kaggle competition.

## Supply Chain

- The official verifier (`/tmp/qcc_comp/verifiers/dfthcsos/verify.py`) is wrapped
  read-only and never modified.
- The optional SAT backend (`pysat`/`CaDiCaL`) is feature-flagged and not a
  hard dependency.
- No heavy runtime dependencies beyond `numpy`, `scipy`, `kickmix`, and
  `pybind11`.

## Disclosure Policy

We will acknowledge receipt within 72 hours and provide a status update within
7 days. If a fix is required, we will release a patched version and credit the
reporter (unless they wish to remain anonymous).
