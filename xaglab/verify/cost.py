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
        m = CostModel(self.Q_total, self.T_rest, self.lambda_eff,
                      self.Lambda, self.L + dL)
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
