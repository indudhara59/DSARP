"""Dependency cutter: plans that remove unstable and hub-like dependencies as the detectors define them.

Both smells are about specific dependencies of one element (the "central" package or class):

* **Unstable dependency** (Arcan, Designite): the package depends on packages that are less stable than itself
  (Martin's instability ``I = Ce / (Ca + Ce)``). Arcan reports it when the share of such dependencies, its
  *degree of unstable dependency* ``DoUD = bad / all``, reaches its threshold (30 %, calibrated 50 %); Designite
  reports any. It is removed by cutting enough of the bad dependencies (Martin's stable dependencies principle,
  usually by dependency inversion): with ``b`` bad of ``n`` dependencies and threshold ``t``, ``k`` cuts with
  ``(b - k) / (n - k) < t``, i.e. ``k > (b - t n) / (1 - t)``; all of them for Designite.
* **Hub-like dependency** (Arcan): many incoming *and* many outgoing dependencies, balanced. It is removed by
  cutting enough incoming dependencies (fan-in at most the threshold, or unbalanced) or enough outgoing ones.

The cuts and the checks are those of the cycle breaker (:mod:`.breaker`): a cut removes one dependency completely
(move the few classes behind it, or remove each class dependency behind it: imports, static members and constants,
instance methods, extract an interface), and the whole-repository simulation decides. The master problem
(CP-SAT, or HiGHS) per smell: ``z <= sum of a_j`` over the alternatives (all bad dependencies; the incoming or the
outgoing ones), and ``sum of y_e over the edges of alternative j >= k_j a_j``. Maximise the smells removed, then
minimise the change. The counts ``k`` assume the other packages keep their instability and the thresholds stay;
when the simulation shows the smell still there, the Benders loop raises ``k`` for that alternative (or learns
that two cuts undo each other) and solves again. Plans ``cut_max``, ``cut_mid`` and ``cut_min``.
"""

from __future__ import annotations

import math

from .. import detect as det
from ..verify import instances as inst
from .breaker import Breaker


class Cutter(Breaker):
    prefix = "cut"
    kinds = ("unstable_dependency", "hub_like_dependency")
    what = "unstable or hub-like dependency"

    # ------------------------------------------------------------------ what has to be cut

    def alternatives(self, i: inst.Instance) -> list[tuple[list[tuple], int, str]]:
        """Ways to remove the smell: (dependencies as keys ``(level, with tests, from, to)``, how many of them
        must go, description)."""
        cache = self.__dict__.setdefault("_alts", {})
        if i.smell_id in cache:
            return cache[i.smell_id]
        rule = self.rules.get(i.smell_id)
        out: list[tuple[list[tuple], int, str]] = []
        if rule is not None:
            name, wt = inst.split_rule(rule)
            th = inst.THRESHOLDS[name]
            lv = "package" if i.type == "unstable_dependency" else i.level
            g = self.base.graph(lv, wt)
            c = i.central
            if c in g:
                if i.type == "unstable_dependency":
                    out = self._unstable(g, c, th, lv, wt)
                else:
                    out = self._hub(g, c, rule, lv, wt)
        cache[i.smell_id] = out
        return out

    @staticmethod
    def _unstable(g, c, th: det.Thresholds, lv: str, wt: bool):
        inst_ = det.degrees(g)["instability"].to_dict()
        succ = list(g.successors(c))
        bad = [t for t in succ if inst_[t] > inst_[c]]
        if not bad:
            return []
        n, b, t = len(succ), len(bad), th.unstable_ratio
        k = b if t <= 0 else min(b, max(1, math.floor((b - t * n) / (1 - t)) + 1))
        return [([(lv, wt, c, x) for x in bad], k, f"{k} of its {b} dependencies on less stable packages")]

    def _hub(self, g, c, rule: str, lv: str, wt: bool):
        h = self.base.hubs(lv, rule)
        if c not in h.index:
            return []
        fi, fo = int(h.loc[c, "fan_in"]), int(h.loc[c, "fan_out"])
        in_thr, out_thr = float(h.loc[c, "in_threshold"]), float(h.loc[c, "out_threshold"])
        bal = inst.THRESHOLDS[inst.split_rule(rule)[0]].hub_balance

        def needed(own: int, other: int, thr: float) -> int:
            """Fewest dependencies on one side to cut: down to the threshold, or until unbalanced."""
            below = own - math.floor(thr)
            for d in range(0, own + 1):
                if abs(other - (own - d)) >= bal * (other + own - d):
                    return min(below, d)
            return below
        ins = [(lv, wt, p, c) for p in g.predecessors(c)]
        outs = [(lv, wt, c, s) for s in g.successors(c)]
        alts = []
        k_in, k_out = needed(fi, fo, in_thr), needed(fo, fi, out_thr)
        if 0 < k_in <= len(ins):
            alts.append((ins, k_in, f"{k_in} of its {fi} incoming dependencies"))
        if 0 < k_out <= len(outs):
            alts.append((outs, k_out, f"{k_out} of its {fo} outgoing dependencies"))
        return alts

    def _edges_of(self, i: inst.Instance, code: inst.Code) -> list[tuple]:
        return [e for edges, _, _ in self.alternatives(i) for e in edges]

    # ------------------------------------------------------------------ master and learning

    def _initial_state(self, targets: list[inst.Instance]) -> dict:
        return {"cuts": [], "cycles": {}, "extra": [], "k": {}}

    def _constraints(self, m, targets, zs, ys, xs, state) -> None:
        """A smell counts as removed (z) only if, for one of its alternatives, enough of its dependencies are cut."""
        for i in targets:
            z, choices = zs[i.smell_id], []
            for j, (edges, k0, _) in enumerate(self.alternatives(i)):
                k = state["k"].get((i.smell_id, j), k0)
                usable = [ys[e] for e in edges if e in ys]
                if k <= 0 or len(usable) < k:
                    continue
                a = m.binary(f"a{len(choices)}_{abs(hash((i.smell_id, j))) % 10**8}")
                choices.append(a)
                m.add({**{y: 1 for y in usable}, a: -k}, lb=0, name="enough dependencies cut")
            if choices:
                m.add({z: 1, **{a: -1 for a in choices}}, ub=0, name="one way is enough")
            else:
                m.add({z: 1}, ub=0, name="cannot be cut")

    def _learn(self, ops, chosen, promised, cuts, targets, state) -> bool:
        """A smell promised removed but still there: two cuts undo each other, or more dependencies have to go
        (the instabilities or the thresholds moved). True when something was learnt."""
        st = self.status(ops, targets)
        missing = [sid for sid in promised if st.get(sid) != "removed"]
        if not missing:
            return False
        code = self.after(ops)
        for sid in missing:
            i = next(x for x in targets if x.smell_id == sid)
            for j, (edges, k0, _) in enumerate(self.alternatives(i)):
                present = [e for e in edges if code.graph(e[0], e[1]).has_edge(e[2], e[3])]
                claimed = [e for e in present if any(e in cuts[c].cuts for c in chosen)]
                found = self._undoing(ops, chosen, cuts, claimed) if claimed else []
                if found:
                    state.setdefault("conflicts", []).extend(found)
                else:
                    state["k"][(sid, j)] = state["k"].get((sid, j), k0) + 1
        return True
