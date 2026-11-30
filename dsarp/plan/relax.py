"""Which rules stand between a group and a plan? (minimal relaxation, as in minimal correction sets)

When no plan is recommended for a group, DSARP says which of its rules would have to be relaxed, and by how
little, for one of the evaluated plans to be acceptable. The rules form a small set of categories; the
smallest sets of categories that suffice are found by trying all subsets in increasing size (minimal
correction sets of the acceptance rules). A plan found this way is reported as *conditional*: it is never
recommended, but the developer sees the exact trade-off (e.g. "possible if 3 widely used public classes may
move, with deprecated stubs: removes 40 % of the smell in 5 steps").

Lessons from failed verifications are never relaxed.
"""

from __future__ import annotations

from itertools import combinations
from typing import Callable

RULES = {
    "min_benefit": "accept a smaller improvement than the minimum",
    "side_effects": "accept new or worse smells elsewhere",
    "api_limit": "accept more public API changes than the limit",
    "safety_rules": "accept steps a safety rule blocks (hidden constructors, internal packages, injection, ...)",
    "frozen_api": "allow moving widely used public API classes (with deprecated stubs for one release)",
}
CHEAP = ("min_benefit", "side_effects", "api_limit", "safety_rules")     # judged on the evaluated plans


def blocking(e: dict) -> set[str]:
    """The rule categories that block plan ``e`` as evaluated (``lesson`` cannot be relaxed)."""
    ch = e.get("checks") or {}
    out = set()
    if ch.get("status") == "blocked":
        if ch.get("api_limit"):
            out.add("api_limit")
        if ch.get("lesson"):
            out.add("lesson")
        if ch.get("blocked"):
            out.add("safety_rules")
    return out


def acceptable(e: dict, relax: set[str], needed: Callable[[dict], float], new_smell_weight: float) -> bool:
    """Would plan ``e`` be recommended if the rules in ``relax`` were relaxed?"""
    if not blocking(e) <= relax:
        return False
    benefit = e.get("benefit") or 0
    if benefit <= 0:
        return False
    if benefit < needed(e) - 1e-9 and "min_benefit" not in relax:
        return False
    score = e.get("score") or 0
    if "side_effects" in relax:
        score += new_smell_weight * (e.get("new_smells") or 0)
    elif (e.get("new_smell_count") or 0) > 0:
        return False
    return score > 0


def minimal_relaxations(plans: list[dict], judge: Callable[[dict, set[str]], bool],
                        rules: tuple[str, ...] = CHEAP, max_size: int = 3,
                        min_size: int = 1) -> tuple[list[frozenset], dict]:
    """Smallest sets of rules whose relaxation makes some plan acceptable, and for each the best plan."""
    cands = [p for p in plans if p.get("operations") and "score" in p]
    for k in range(min_size, max_size + 1):
        found, best = [], {}
        for combo in combinations(rules, k):
            s = frozenset(combo)
            ok = [p for p in cands if judge(p, set(s))]
            if ok:
                found.append(s)
                best[s] = max(ok, key=lambda p: (p.get("benefit") or 0, p.get("score") or 0))
        if found:
            return found, best
    return [], {}


def describe(rules: frozenset, plan: dict) -> str:
    what = "; ".join(RULES[r] for r in sorted(rules))
    return (f"possible if DSARP may {what}: plan {plan['name']} would remove {100 * (plan.get('benefit') or 0):.1f}% "
            f"of the smell in {len(plan.get('operations', []))} steps")
