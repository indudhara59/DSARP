"""Pareto planner: CP-SAT chooses steps, the simulator checks them, failures become constraints.

The plan models of each smell type propose plans with a single objective, and a plan that would create a
new smell is only rejected after it was chosen. For many groups every proposed plan creates some new smell
(e.g. a new feature concentration in the package a class moves into), so the group gets no recommendation
although a smaller part of a plan would be clean.

This planner works on top of all other planners, for every smell type:

1. **Step pool.** Every step any planner proposed for the group (at most one step per element: a class is
   moved to one place, a member deleted once).
2. **Single steps.** Each step is simulated alone on the whole repository: its benefit, the new smells it
   creates, whether a check blocks it. A step that creates a new smell or is blocked on its own is left out.
3. **Master problem (CP-SAT, or HiGHS).** Choose a set of steps: maximise the estimated benefit (sum of the
   single benefits) for a change budget, or minimise the change for a benefit target (epsilon-constraint).
4. **Check (simulation).** The chosen set is simulated as a whole. If it creates a new smell, the smallest
   set of its steps that still does (found by delta debugging on the simulator) becomes a constraint
   "not all of these together" (a no-good cut), and the master is solved again. A set that is blocked as a
   whole (e.g. the public API limit) or falls short of the target is cut the same way.

This is logic-based Benders decomposition: the master is exact over the cuts found so far, and every plan it
returns has been simulated without new smells. Three plans come out, a small Pareto front:

* ``pareto_min``: the smallest change that removes part of the smell without new smells;
* ``pareto_mid``: at most half the change of the deepest clean plan;
* ``pareto_max``: the most smell removed without new smells.

Deterministic for the same inputs; no evolutionary or random search is used.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from . import solver as slv

MAX_POOL = 40          # steps considered at most (the ones with the highest single benefit first)


def conflict_key(o: dict) -> str:
    """Steps with the same key cannot be applied together (the same element changed twice)."""
    op = o.get("op", "")
    if op in ("move_class",):
        return f"class:{o['class']}"
    if op in ("delete_member",):
        return f"member:{o['member']}"
    if op == "remove_unused_import":
        return f"import:{o['class']}:{o['import']}"
    if op == "extract_interface":
        return f"invert:{o['client']}:{o['provider']}"
    members = o.get("members") or ([o["member"]] if o.get("member") else [])
    if members:
        return "members:" + ",".join(sorted(members))
    return f"{op}:{o.get('class') or o.get('client') or ''}:{o.get('to_package') or o.get('to_class') or ''}"


def clean_op(o: dict) -> dict:
    return {k: v for k, v in o.items() if k not in ("check", "confidence", "planners_agreeing")}


@dataclass
class Evaluation:
    benefit: float
    new_smells: float
    blocked: bool
    score: float
    entry: dict = field(repr=False, default_factory=dict)


@dataclass
class ParetoResult:
    plans: list[tuple[str, list[dict], Evaluation]]
    info: dict


class ParetoPlanner:
    """``evaluate(ops) -> entry`` is the planner's normal evaluation (simulation, checks, score);
    ``cost(op)`` the change cost of one step."""

    def __init__(self, evaluate: Callable[[list[dict]], dict], cost: Callable[[dict], float],
                 backend: str = "auto", time_limit: float = 10.0, max_evaluations: int = 60,
                 log: Callable[[str], None] | None = None):
        self._evaluate, self.cost = evaluate, cost
        self.backend, self.time_limit, self.max_evaluations = backend, time_limit, max_evaluations
        self.evaluations = 0
        self.cache: dict[tuple, Evaluation] = {}
        self.log = log or (lambda *_: None)

    # ------------------------------------------------------------------ evaluation

    def evaluate(self, ops: list[dict]) -> Evaluation:
        key = tuple(sorted(conflict_key(o) + "|" + str(sorted(o.items())) for o in ops))
        if key not in self.cache:
            self.evaluations += 1
            e = self._evaluate(ops)
            strict = e.get("new_smell_count")
            self.cache[key] = Evaluation(float(e.get("benefit") or 0),
                                         float(strict if strict is not None else (e.get("new_smells") or 0)),
                                         (e.get("checks") or {}).get("status") == "blocked",
                                         float(e.get("score") or 0), e)
        return self.cache[key]

    def budget_left(self) -> bool:
        return self.evaluations < self.max_evaluations

    # ------------------------------------------------------------------ pool

    @staticmethod
    def pool(plans: list[list[dict]]) -> list[dict]:
        """All distinct steps of the given plans, in the order they first appear."""
        seen, out = set(), []
        for ops in plans:
            for o in ops:
                o = clean_op(o)
                k = str(sorted(o.items()))
                if k not in seen:
                    seen.add(k)
                    out.append(o)
        return out

    # ------------------------------------------------------------------ culprits

    def culprit(self, ops: list[dict], bad: Callable[[Evaluation], bool]) -> list[int]:
        """Indices of a small subset of ``ops`` that is still bad (delta debugging, ddmin)."""
        idx = list(range(len(ops)))
        n = 2
        while len(idx) >= 2 and self.budget_left():
            chunk = max(len(idx) // n, 1)
            parts = [idx[i:i + chunk] for i in range(0, len(idx), chunk)]
            reduced = False
            for part in parts:                      # a part alone is bad
                if self.budget_left() and bad(self.evaluate([ops[i] for i in part])):
                    idx, n, reduced = part, 2, True
                    break
            if not reduced:
                for part in parts:                  # the rest without a part is still bad
                    rest = [i for i in idx if i not in part]
                    if rest and self.budget_left() and bad(self.evaluate([ops[i] for i in rest])):
                        idx, n, reduced = rest, max(n - 1, 2), True
                        break
            if not reduced:
                if n >= len(idx):
                    break
                n = min(n * 2, len(idx))
        return idx

    # ------------------------------------------------------------------ master

    def _master(self, steps: list[dict], gain: list[float], costs: list[float], cuts: list[list[int]],
                mode: str, limit: float | None, api: list[float] | None = None,
                max_api: float | None = None) -> list[int] | None:
        m = slv.LinearModel()
        xs = [m.binary(f"x{i}") for i in range(len(steps))]
        groups: dict[str, list[str]] = {}
        for i, o in enumerate(steps):
            groups.setdefault(conflict_key(o), []).append(xs[i])
        for k, vs in groups.items():
            if len(vs) > 1:
                m.add({v: 1 for v in vs}, ub=1, name=f"one change of {k}")
        for c in cuts:
            m.add({xs[i]: 1 for i in c}, ub=len(c) - 1, name="no-good")
        if api is not None and max_api is not None:
            m.add({xs[i]: api[i] for i in range(len(steps)) if api[i]}, ub=max_api, name="api limit")
        if mode == "max":                           # most benefit within a change budget, then least change
            if limit is not None:
                m.add({xs[i]: costs[i] for i in range(len(steps))}, ub=limit, name="change budget")
            pos = [g for g in gain if g > 0]
            if not pos:
                return None
            big = (1.0 + sum(costs)) / min(pos)     # lexicographic: any benefit outweighs all change cost
            m.minimize({xs[i]: -gain[i] * big + costs[i] for i in range(len(steps))})
        else:                                       # least change for a benefit target
            m.add({xs[i]: gain[i] for i in range(len(steps))}, lb=limit or 1e-6, name="benefit target")
            m.minimize({xs[i]: costs[i] for i in range(len(steps))})
        sol = slv.solve(m, backend=self.backend, time_limit=self.time_limit)
        if not sol.ok:
            return None
        chosen = [i for i in range(len(steps)) if sol.value(xs[i]) > 0.5]
        return chosen or None

    def _search(self, steps, gain, costs, cuts, mode, limit, api, max_api, accept) -> tuple[list[int], Evaluation] | None:
        """Benders loop: solve the master, simulate, cut, until a clean set is found."""
        while self.budget_left():
            chosen = self._master(steps, gain, costs, cuts, mode, limit, api, max_api)
            if chosen is None:
                return None
            ops = [steps[i] for i in chosen]
            ev = self.evaluate(ops)
            if accept(ev):
                return chosen, ev
            if ev.new_smells > 0:
                sub = self.culprit(ops, lambda e: e.new_smells > 0)
                cuts.append([chosen[i] for i in sub])
            elif ev.blocked:
                sub = self.culprit(ops, lambda e: e.blocked)
                cuts.append([chosen[i] for i in sub])
            else:
                cuts.append(chosen)                  # falls short: not this set again
        return None

    # ------------------------------------------------------------------ run

    def run(self, plans: list[list[dict]], max_api: float | None = None, min_benefit: float = 0.0,
            acceptable: Callable[[dict], bool] | None = None) -> ParetoResult:
        t0 = time.time()
        steps = self.pool(plans)
        info = {"pool": len(steps), "excluded": {}, "cuts": 0}
        if not steps:
            info["seconds"] = 0.0
            return ParetoResult([], info)
        singles = []
        for i, o in enumerate(steps):
            if not self.budget_left():
                break
            singles.append((i, self.evaluate([o])))
        keep: list[int] = []
        for i, ev in singles:
            if ev.blocked:
                info["excluded"]["blocked alone"] = info["excluded"].get("blocked alone", 0) + 1
            elif ev.new_smells > 0:
                info["excluded"]["new smell alone"] = info["excluded"].get("new smell alone", 0) + 1
            else:
                keep.append(i)
        # steps from plans that reduce the smell may help only together: keep them with a small gain
        gain_of = {i: ev.benefit for i, ev in singles}
        keep.sort(key=lambda i: -gain_of[i])
        keep = keep[:MAX_POOL]
        if not keep:
            info["seconds"] = round(time.time() - t0, 2)
            return ParetoResult([], info)
        sub = [steps[i] for i in keep]
        gain = [round(max(gain_of[i], 0.0), 6) for i in keep]
        costs = [max(float(self.cost(o)), 0.01) for o in sub]
        api = [float((self.cache_entry_api(steps[i])) or 0) for i in keep]
        cuts: list[list[int]] = []

        def accept(ev: Evaluation) -> bool:
            if acceptable is not None:
                return ev.new_smells == 0 and acceptable(ev.entry)
            return not ev.blocked and ev.new_smells == 0 and ev.benefit > min_benefit and ev.score > 0

        out: list[tuple[str, list[dict], Evaluation]] = []
        best = self._search(sub, gain, costs, cuts, "max", None, api, max_api, accept)
        if best:
            out.append(("pareto_max", [sub[i] for i in best[0]], best[1]))
            full_cost = sum(costs[i] for i in best[0])
            mid = self._search(sub, gain, costs, cuts, "max", full_cost / 2, api, max_api, accept)
            if mid and sorted(mid[0]) != sorted(best[0]):
                out.append(("pareto_mid", [sub[i] for i in mid[0]], mid[1]))
            pos = [g for g in gain if g > 0]
            low = self._search(sub, gain, costs, cuts, "min", min(pos), api, max_api, accept) if pos else None
            if low and all(sorted(low[0]) != sorted(x) for x in [best[0]] + ([mid[0]] if mid else [])):
                out.append(("pareto_min", [sub[i] for i in low[0]], low[1]))
        info.update({"kept": len(keep), "cuts": len(cuts), "evaluations": self.evaluations,
                     "seconds": round(time.time() - t0, 2)})
        return ParetoResult(out, info)

    def cache_entry_api(self, o: dict) -> float:
        ev = self.evaluate([o])
        ch = (ev.entry.get("checks") or {})
        return ch.get("api_breaks", 0) or 0
