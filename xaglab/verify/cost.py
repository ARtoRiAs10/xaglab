"""Cost model: lambda_eff, T_total, Q_total, score, required-L, sensitivity.

    score = lambda_eff * T_total * Q_total
    T_angles = 2 * L
    T_total = T_angles + T_rest
    lambda_eff = sqrt(E_gap * (2 * Lambda - E_gap))

Go/no-go inequality:

    (1 - 2*dL/T_total) * (1 + dLambda/Lambda) <= 0.969
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class CostModel:
    Q_total: int
    T_rest: float
    lambda_eff: float
    Lambda: float
    L: float = 0.0

    @property
    def T_angles(self) -> float:
        return 2.0 * self.L

    @property
    def T_total(self) -> float:
        return self.T_angles + self.T_rest

    @property
    def score(self) -> float:
        return self.lambda_eff * self.T_total * self.Q_total

    def required_L_for_target(self, target_score: float):
        if self.lambda_eff <= 0 or self.Q_total <= 0:
            return None
        T_needed = target_score / (self.lambda_eff * self.Q_total)
        dL = (T_needed - self.T_rest) / 2.0
        L = self.L + dL
        return L if L >= 0 else None

    def score_sensitivity_per_ccx(self) -> float:
        return 2.0 * self.lambda_eff * self.Q_total

    def score_change_for_delta_L(self, dL: float) -> float:
        m = CostModel(self.Q_total, self.T_rest, self.lambda_eff, self.Lambda, self.L + dL)
        return m.score - self.score


def go_no_go(dL, T_total, dLambda, Lambda, threshold=0.969):
    value = (1.0 - 2.0 * dL / T_total) * (1.0 + dLambda / Lambda)
    return (value <= threshold, value)


def lambda_eff_from(E_gap, Lambda):
    radicand = E_gap * (2.0 * Lambda - E_gap)
    if radicand < 0:
        return float("nan")
    return math.sqrt(radicand)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(prog="xaglab cost")
    ap.add_argument("--Q", type=int, required=True)
    ap.add_argument("--Trest", type=float, required=True)
    ap.add_argument("--L", type=float, required=True)
    ap.add_argument("--lambda", dest="lam", type=float, required=True)
    ap.add_argument("--target-score", type=float, default=None)
    args = ap.parse_args()
    m = CostModel(args.Q, args.Trest, args.lam, Lambda=args.lam, L=args.L)
    print(f"T_angles={m.T_angles}  T_total={m.T_total}  score={m.score:.6f}")
    print(f"sensitivity per CCX={m.score_sensitivity_per_ccx():.6f}")
    if args.target_score is not None:
        print(f"required L for target={m.required_L_for_target(args.target_score)}")


def score_impact(L, dL, Q, T_rest, lambda_eff):
    """Return dict describing the exact score change for a CCX/lambda move."""
    base = CostModel(Q, T_rest, lambda_eff, Lambda=float("nan"), L=L)
    moved = CostModel(Q, T_rest, lambda_eff, Lambda=float("nan"), L=L + dL)
    dscore = moved.score - base.score
    return {
        "L": L,
        "dL": dL,
        "T_angles": moved.T_angles,
        "T_total": moved.T_total,
        "Q_total": moved.Q_total,
        "lambda_eff": lambda_eff,
        "score_before": base.score,
        "score_after": moved.score,
        "delta_score": dscore,
        "sensitivity_per_ccx": base.score_sensitivity_per_ccx(),
        "go_no_go_value": (1.0 - 2.0 * dL / base.T_total) if base.T_total else None,
    }


def cost_from_verify(payload):
    """Parse an official verifier result (dict or JSON path) into a CostModel.

    Accepts both the raw official verifier summary and xaglab's `verify` CLI
    output (which flattens some fields).  Returns a dict with the parsed
    model and exact score reproduction.
    """
    import json

    if isinstance(payload, (str, bytes)):
        if isinstance(payload, bytes):
            payload = payload.decode()
        try:
            payload = json.loads(payload)
        except Exception:
            with open(payload) as f:
                payload = json.load(f)
    elif hasattr(payload, "read"):
        payload = json.load(payload)

    if not isinstance(payload, dict):
        raise ValueError("verification result must be a JSON object")

    resources = payload.get("resources", {}) or {}
    metrics = payload.get("metrics", {}) or {}

    def pick(*keys, default=None):
        for k in keys:
            if k in payload and payload[k] is not None:
                return payload[k]
        return default

    L = pick("angles_toffoli_per_pass", "per_pass_toffoli", default=None)
    if L is None:
        L = resources.get("angles_toffoli_per_pass")
    if L is None:
        L = pick("L", default=0.0)
    Q = pick("Q_total", "qubits", default=None)
    if Q is None:
        Q = resources.get("qubits")
    T_total = pick("T_total", "toffoli", default=None)
    if T_total is None:
        T_total = resources.get("toffoli")
    T_rest = pick("T_rest", default=None)
    if T_rest is None and T_total is not None and L is not None:
        T_rest = float(T_total) - 2.0 * float(L)
    lam = pick("lambda_eff", default=None)
    if lam is None:
        lam = metrics.get("lambda_eff")
    Lambda = pick("Lambda", default=None)
    if Lambda is None:
        Lambda = metrics.get("Lambda", lam)
    E_gap = pick("E_gap", default=None)
    if E_gap is None:
        E_gap = metrics.get("E_gap")
    if lam is None and E_gap is not None and Lambda is not None:
        lam = lambda_eff_from(E_gap, Lambda)
    score = pick("score", default=None)
    model = None
    if Q is not None and T_rest is not None and lam is not None:
        model = CostModel(
            int(Q), float(T_rest), float(lam), Lambda=float(Lambda if Lambda is not None else lam),
            L=float(L or 0.0),
        )
    reproduced = None
    if model is not None and score is not None:
        reproduced = abs(model.score - float(score))
    return {
        "L": float(L) if L is not None else None,
        "dL": 0.0,
        "Q_total": int(Q) if Q is not None else None,
        "T_rest": float(T_rest) if T_rest is not None else None,
        "T_total": float(T_total) if T_total is not None else None,
        "lambda_eff": float(lam) if lam is not None else None,
        "Lambda": float(Lambda) if Lambda is not None else None,
        "E_gap": float(E_gap) if E_gap is not None else None,
        "score": float(score) if score is not None else (model.score if model else None),
        "reproduced_score": reproduced,
        "score_abs_error": reproduced,
        "model": model,
        "status": payload.get("status"),
    }
