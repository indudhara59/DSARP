"""Cycle breaker: plans that remove the detectors' cycle smells one by one.

Triage plans all cycles of one strongly connected component as one group, and the other planners measure the
group as a whole ("packages on the cycle", "dependencies to cut"). A large component holds hundreds of cycles
that Arcan and Designite report separately, many of them small; a plan that cuts the right dependency removes
several of them completely although the component hardly shrinks. This planner aims at those smells:

1. **Targets.** Every cycle smell of the group as the detector reported it (its elements), checked on the
   dependencies the detector saw: the production code, or all code when the cycle exists only through test
   classes (Arcan counts a package with its test classes). A cycle that is not found is not a target.
2. **Cuts.** For every dependency inside a target cycle, the ways to remove it completely: move the (few)
   classes that cause it to the other package, move the (few) classes it points to, or remove each class
   dependency behind it with the class-level operations (unused import, move static members or constants,
   move instance methods, extract an interface: :mod:`.classlevel`). Test code is never changed; a cycle that
   runs through test code is broken at one of its production dependencies.
3. **Master problem (CP-SAT, or HiGHS).** Choose cuts: ``x_c`` per cut, ``y_e <= sum of the cuts that remove
   dependency e``, ``z_s`` per target smell with ``z_s <= sum of y_e over the edges of each cycle known among
   its elements``. Maximise the smells removed, then minimise the change (lexicographic); a public API limit and
   "one change per element" constraints as in :mod:`.pareto`.
4. **Check (simulation).** The chosen cuts are applied to the whole repository. A target that still has a
   cycle among its elements adds that cycle to the master (a cycle through a dependency a chosen cut created
   only holds while that cut is chosen); a set that creates a new smell or is blocked by the checks becomes a
   no-good cut (its smallest failing subset, by delta debugging). This is logic-based Benders decomposition, as
   in :mod:`.pareto`; no evolutionary or random search is used.

Three plans come out: ``break_max`` (most detector smells removed), ``break_mid`` (at most half its change)
and ``break_min`` (the smallest change that removes at least one detector smell).
"""

from __future__ import annotations

import itertools
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

from ..verify import instances as inst
from . import simulate as simm
from . import solver as slv
from .pareto import conflict_key

MAX_CLASSES = 3          # classes on one side of a package dependency that a cut may move
MAX_CLASS_EDGES = 4      # class dependencies behind a package dependency removed one by one
MAX_CUTS = 300           # cuts evaluated with the full simulation and checks (about 0.1 s each)
MAX_CYCLES = 30          # cycles per target added to the master at the start
MAX_TARGETS = 400
MAX_ROUNDS = 8          # master problems per plan


@dataclass
class Cut:
    key: str
    ops: list[dict]
    cost: float
    label: str
    cuts: set = field(default_factory=set)       # target dependencies it removes on its own
    adds: set = field(default_factory=set)       # dependencies among target elements it creates on its own
    gain: int = 0                                # target smells it removes on its own
    api: float = 0.0
    entry: dict = field(default_factory=dict, repr=False)


@dataclass
class Breaker:
    planner: object
    instances: list[inst.Instance]
    test_edges: set[tuple[str, str]]             # top-level test class -> top-level class
    test_pkg: dict[str, str]
    rules: dict[str, str | None] = field(default_factory=dict)
    base: inst.Code | None = None
    _status_cache: dict = field(default_factory=dict)
    max_evaluations: int = 300

    # ------------------------------------------------------------------ set up

    prefix = "break"
    kinds = ("cyclic_dependency",)
    what = "cycle"

    @classmethod
    def build(cls, planner, results: str | Path) -> "Breaker | None":
        rf = planner.rf
        found = [i for i in inst.load(results, rf.top) if i.type in cls.kinds]
        if not found:
            return None
        t = planner.model.types
        tl = t[t["type"] == t["top_level"]]
        flag = lambda s: s.astype(str).str.lower().isin(["true", "1"])          # noqa: E731
        tests = set(tl.loc[flag(tl["is_test"]) & ~flag(tl["is_generated"]), "type"])
        test_pkg = dict(zip(tl["type"], tl["package"]))
        test_pkg = {c: p for c, p in test_pkg.items() if c in tests}
        d = planner.model.deps
        if "in_bytecode" in d and getattr(planner.model, "aligned", False):
            d = d[d["in_bytecode"].astype(bool)]
        st, tt = d["source_type"].map(rf.top), d["target_type"].map(rf.top)
        known = rf.prod | tests
        edges = {(a, b) for a, b in zip(st, tt) if a in tests and b in known and a != b}
        b = cls(planner, found, edges, test_pkg)
        b.base = b.code(simm.initial_state(rf), {})
        b.rules = inst.reproduce(b.base, b.instances)
        return b

    def code(self, st: simm.State, moved_tests: dict[str, str]) -> inst.Code:
        """Package and class graphs of the production code and of all code after a plan."""
        pkg = st.package_graph()
        cls = nx.DiGraph()
        cls.add_nodes_from(st.package)
        cls.add_edges_from((a, b) for a, b in st.edges if a != b)
        pkg_all, cls_all = pkg.copy(), cls.copy()

        def where(c: str) -> str | None:
            return moved_tests.get(c) or self.test_pkg.get(c) or st.package.get(c) or st.interfaces.get(c)
        for a, b in self.test_edges:
            cls_all.add_edge(a, b)
            pa, pb = where(a), where(b)
            if pa and pb and pa != pb:
                pkg_all.add_edge(pa, pb)
        return inst.Code(pkg, cls, None, pkg_all, cls_all)

    def targets(self, gid: str) -> list[inst.Instance]:
        return [i for i in self.instances if i.group_id == gid and self.rules.get(i.smell_id) is not None][:MAX_TARGETS]

    # ------------------------------------------------------------------ status of the targets after a plan

    def after(self, ops: list[dict]) -> inst.Code:
        st = simm.apply(self.planner.rf, ops)
        moved = {c: o["to_package"] for o in ops if o["op"] == "move_class" for c in o.get("tests", [])}
        return self.code(st, moved)

    def status(self, ops: list[dict], targets: list[inst.Instance]) -> dict[str, str]:
        key = (tuple(sorted(i.smell_id for i in targets)), _ops_key(ops))
        if key not in self._status_cache:
            rows = inst.check(self.base, self.after(ops), targets, self.rules)
            self._status_cache[key] = {r["smell_id"]: r["status"] for r in rows}
        return self._status_cache[key]

    def summary(self, ops: list[dict], gid: str) -> dict:
        """Detector smells of the group a plan removes (simulated); used for every plan of a cycle group."""
        tg = self.targets(gid)
        if not tg:
            return {}
        s = self.status(ops, tg)
        removed = sorted(k for k, v in s.items() if v == "removed")
        return {"targets": len(tg), "removed": len(removed), "smaller": sum(v == "smaller" for v in s.values()),
                "removed_ids": removed[:50]}

    # ------------------------------------------------------------------ cuts

    def _view(self, i: inst.Instance) -> tuple[str, bool]:
        """The graph a smell is checked on: its level, and whether test code counts."""
        return i.level, self.rules[i.smell_id] == "with tests"

    def _edges_of(self, i: inst.Instance, code: inst.Code) -> list[tuple]:
        """Dependencies among the smell's elements, as keys ``(level, with tests, from, to)``."""
        lv, wt = self._view(i)
        g = code.graph(lv, wt)
        return [(lv, wt, a, b) for a, b in g.subgraph([m for m in i.members if m in g]).edges]

    def _support(self) -> dict[tuple[str, str], list[tuple[str, str]]]:
        rf = self.planner.rf
        sup: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
        for a, b in rf.edges:
            pa, pb = rf.package[a], rf.package[b]
            if pa != pb:
                sup[(pa, pb)].append((a, b))
        return sup

    def _movable(self, c: str, to: str) -> bool:
        rf = self.planner.rf
        if c in rf.frozen or rf.protected.get(c) or c not in rf.prod:
            return False
        mods = rf.pkg_modules.get(to)
        return not mods or rf.module.get(c) in mods                 # never across build modules

    def _move(self, classes: set[str], to: str, why: str) -> list[dict] | None:
        rf = self.planner.rf
        if not classes or len(classes) > MAX_CLASSES or not all(self._movable(c, to) for c in classes):
            return None
        names = {c.rsplit(".", 1)[-1] for c in classes}
        if names & rf.simple_names.get(to, set()):
            return None                                             # a class of that name exists there
        return [{"op": "move_class", "class": c, "from_package": rf.package[c], "to_package": to,
                 "affinity": round(rf.affinity(c, to), 3), "module": rf.module.get(c, ""), "reason": why}
                for c in sorted(classes)]

    def _best_home(self, c: str, avoid: set[str]) -> str | None:
        """The package (other than ``avoid``) the class depends on or is used by most."""
        rf = self.planner.rf
        score: dict[str, int] = defaultdict(int)
        for a, b in rf.out_edges.get(c, []):
            score[rf.package[b]] += rf.edges[(a, b)].weight
        for a, b in rf.in_edges.get(c, []):
            score[rf.package[a]] += rf.edges[(a, b)].weight
        for p in list(score):
            if p in avoid:
                del score[p]
        return max(score, key=lambda p: (score[p], p)) if score else None

    def cuts(self, targets: list[inst.Instance]) -> list[Cut]:
        from . import classlevel as cl
        rf = self.planner.rf
        out: dict[str, Cut] = {}
        sup = self._support()
        cost = self.planner._op_cost
        pkg_edges, cls_edges = set(), set()
        for i in targets:
            for lv, _, a, b in self._edges_of(i, self.base):
                (pkg_edges if lv == "package" else cls_edges).add((a, b))

        def add(key: str, ops: list[dict] | None, label: str) -> None:
            if ops and key not in out:
                out[key] = Cut(key, ops, round(sum(cost(o) for o in ops), 3), label)
        all_edges = set(rf.edges)
        for p, q in sorted(pkg_edges):
            pairs = sup.get((p, q), [])
            if not pairs:
                continue                                            # only test code depends this way
            srcs, tgts = {a for a, _ in pairs}, {b for _, b in pairs}
            add(f"src:{p}>{q}", self._move(srcs, q, f"the only classes of {p} that use {q}"),
                f"move the classes of {p} that use {q} to {q}")
            if len(srcs) == 1:
                c = next(iter(srcs))
                home = self._best_home(c, {p, q})
                if home:
                    add(f"src:{p}>{q}@{home}", self._move(srcs, home, f"closer to {home}"),
                        f"move {c} (the only class of {p} that uses {q}) to {home}")
            add(f"tgt:{p}>{q}", self._move(tgts, p, f"used by {p}"), f"move the classes of {q} that {p} uses to {p}")
            if len(tgts) == 1:
                c = next(iter(tgts))
                home = self._best_home(c, {p, q})
                if home:
                    add(f"tgt:{p}>{q}@{home}", self._move(tgts, home, f"closer to {home}"),
                        f"move {c} (the only class of {q} that {p} uses) to {home}")
            if len(pairs) <= MAX_CLASS_EDGES:
                ops: list[dict] = []
                for a, b in pairs:
                    cands = [c for c in cl.candidates(rf, [(a, b)], all_edges) if (a, b) in c.removes]
                    if not cands:
                        ops = []
                        break
                    ops += min(cands, key=lambda c: c.cost).ops
                if ops and len({conflict_key(o) for o in ops}) == len(ops):
                    add(f"deps:{p}>{q}", ops, f"remove the {len(pairs)} class dependencies of {p} on {q}")
        for a, b in sorted(cls_edges):
            if (a, b) not in rf.edges:
                continue
            for c in cl.candidates(rf, [(a, b)], all_edges):
                if (a, b) in c.removes:
                    add(f"cls:{c.key}", c.ops, c.label)
            for c, to, avoid in ((a, rf.package[b], rf.package[a]), (b, rf.package[a], rf.package[b])):
                if to != avoid:
                    add(f"mv:{c}>{to}", self._move({c}, to, f"next to {b if c == a else a}"),
                        f"move {c} to {to}")
        return list(out.values())

    @staticmethod
    def _edges_among(code: inst.Code, nodes: set[str]) -> set[tuple]:
        out = set()
        for lv in ("package", "class"):
            for wt in (False, True):
                out |= {(lv, wt, a, b) for a, b in code.graph(lv, wt).subgraph(nodes).edges}
        return out

    def _single(self, cuts: list[Cut], targets: list[inst.Instance]) -> list[Cut]:
        """What each cut does alone: dependencies it removes and creates, target smells it removes."""
        tedges = {e for i in targets for e in self._edges_of(i, self.base)}
        nodes = {m for i in targets for m in i.members} | {x for e in tedges for x in (e[2], e[3])}
        before = self._edges_among(self.base, nodes)
        keep = []
        for c in cuts:
            after = self._edges_among(self.after(c.ops), nodes)
            c.cuts = {e for e in tedges if e not in after}
            c.adds = after - before
            if not c.cuts:
                continue
            s = self.status(c.ops, targets)
            c.gain = sum(v == "removed" for v in s.values())
            keep.append(c)
        keep.sort(key=lambda c: (-c.gain, -len(c.cuts) / max(c.cost, 0.1), c.key))
        return keep

    # ------------------------------------------------------------------ master and Benders loop

    def plan(self, gid: str, evaluate, acceptable_api: float | None, log=lambda *_: None,
             time_limit: float = 20.0) -> tuple[list[tuple[str, list[dict], dict]], dict]:
        """Plans for group ``gid``; ``evaluate(ops)`` is the planner's evaluation (simulation, checks, score)."""
        t0 = time.time()
        targets = self.targets(gid)
        info = {"targets": len(targets), "not_reproduced": sum(1 for i in self.instances if i.group_id == gid)
                - len(targets)}
        if not targets:
            return [], {**info, "skipped": f"no detector {self.what} of the group is found on the code"}
        cuts = self._single(self.cuts(targets), targets)
        info["cuts"] = len(cuts)
        evals = {"n": 0}

        def full(ops: list[dict]) -> dict:
            if evals["n"] >= 3 * self.max_evaluations:
                raise _Budget()
            evals["n"] += 1
            return evaluate(ops)

        clean = []
        for c in cuts[:MAX_CUTS]:
            if evals["n"] >= self.max_evaluations:
                break
            c.entry = full(c.ops)
            if (c.entry.get("checks") or {}).get("status") == "blocked" or (c.entry.get("new_smell_count") or 0) > 0:
                continue
            c.api = float((c.entry.get("checks") or {}).get("api_breaks") or 0)
            clean.append(c)
        info["clean_cuts"] = len(clean)
        if not clean:
            info["seconds"] = round(time.time() - t0, 1)
            return [], {**info, "skipped": f"every way to cut a dependency of this {self.what} creates a new smell, "
                                           "breaks a check or changes too much public API"}
        state = self._initial_state(targets)
        out: list[tuple[str, list[dict], dict]] = []
        try:
            self._front(out, clean, targets, state, full, acceptable_api, time_limit)
        except _Budget:
            info["budget_used"] = True
        info.update({"evaluations": evals["n"], "benders_cuts": len(state["cuts"]) + len(state["extra"]),
                     "seconds": round(time.time() - t0, 1)})
        return out, info

    def _front(self, out, clean, targets, state, full, acceptable_api, time_limit) -> None:
        best = self._search(clean, targets, state, full, "max", None, acceptable_api, time_limit)
        if best:
            out.append((f"{self.prefix}_max", best[0], best[1]))
            full_cost = sum(c.cost for c in best[2])
            if len(best[2]) > 1:
                mid = self._search(clean, targets, state, full, "max", full_cost / 2, acceptable_api, time_limit)
                if mid and _ops_key(mid[0]) != _ops_key(best[0]):
                    out.append((f"{self.prefix}_mid", mid[0], mid[1]))
            low = self._search(clean, targets, state, full, "min", 1, acceptable_api, time_limit)
            if low and all(_ops_key(low[0]) != _ops_key(x[1]) for x in out):
                out.append((f"{self.prefix}_min", low[0], low[1]))

    def _initial_state(self, targets: list[inst.Instance]) -> dict:
        return {"cuts": [], "cycles": {i.smell_id: self._initial_cycles(i) for i in targets}, "extra": []}

    def _learn(self, ops, chosen, promised, cuts, targets, state) -> bool:
        return self._learn_cycles(ops, chosen, promised, cuts, targets, state)

    def _initial_cycles(self, i: inst.Instance) -> list[list[tuple]]:
        lv, wt = self._view(i)
        g = self.base.graph(lv, wt)
        sub = g.subgraph([m for m in i.members if m in g])
        out = []
        for cyc in itertools.islice(nx.simple_cycles(sub), MAX_CYCLES):
            out.append([(lv, wt, cyc[k], cyc[(k + 1) % len(cyc)]) for k in range(len(cyc))])
        return out

    def _master(self, cuts: list[Cut], targets: list[inst.Instance], state: dict, mode: str,
                limit: float | None, max_api: float | None, time_limit: float) -> list[int] | None:
        m = slv.LinearModel()
        xs = [m.binary(f"x{k}") for k in range(len(cuts))]
        by_edge: dict = defaultdict(list)
        for k, c in enumerate(cuts):
            for e in c.cuts:
                by_edge[e].append(xs[k])
        ys = {}
        for n, (e, vs) in enumerate(sorted(by_edge.items(), key=str)):
            ys[e] = m.binary(f"y{n}")
            m.add({ys[e]: 1, **{v: -1 for v in vs}}, ub=0, name="cut needs a chosen way")
        conflicts: dict[str, set[int]] = defaultdict(set)
        for k, c in enumerate(cuts):
            for o in c.ops:
                conflicts[conflict_key(o)].add(k)
        for key, ks in conflicts.items():
            if len(ks) > 1:
                m.add({xs[k]: 1 for k in ks}, ub=1, name=f"one change of {key}")
        zs = {i.smell_id: m.binary(f"z{n}") for n, i in enumerate(targets)}
        self._constraints(m, targets, zs, ys, xs, state)
        for ng in state["cuts"]:
            m.add({xs[k]: 1 for k in ng}, ub=len(ng) - 1, name="no-good")
        for e, k in state.get("conflicts", []):              # this cut brings the dependency back
            if e in ys:
                m.add({ys[e]: 1, xs[k]: 1}, ub=1, name="undone by another cut")
        if max_api is not None:
            m.add({xs[k]: c.api for k, c in enumerate(cuts) if c.api}, ub=max_api, name="api limit")
        cost = {xs[k]: max(c.cost, 0.01) for k, c in enumerate(cuts)}
        if mode == "max":
            if limit is not None:
                m.add(cost, ub=limit, name="change budget")
            big = 1.0 + sum(cost.values())
            m.minimize({**{z: -big for z in zs.values()}, **cost})
        else:
            m.add({z: 1 for z in zs.values()}, lb=limit or 1, name="smells removed")
            m.minimize(cost)
        sol = slv.solve(m, backend=self.planner._backend(), time_limit=time_limit)
        if not sol.ok:
            return None
        chosen = [k for k in range(len(cuts)) if sol.value(xs[k]) > 0.5]
        promised = [i.smell_id for i in targets if sol.value(zs[i.smell_id]) > 0.5]
        return (chosen, promised) if chosen and promised else None

    def _constraints(self, m, targets, zs, ys, xs, state) -> None:
        """A smell counts as removed (z) only if every known cycle among its elements is cut."""
        for i in targets:
            z = zs[i.smell_id]
            cyc_list = state["cycles"].get(i.smell_id) or []
            if not cyc_list:
                m.add({z: 1}, ub=0)
            for cyc in cyc_list:
                terms = {}
                for e in cyc:
                    if e in ys:
                        terms[ys[e]] = terms.get(ys[e], 0) - 1
                m.add({z: 1, **terms}, ub=0, name="a cycle among its elements must be cut")
        for sid, cyc, creators in state["extra"]:            # cycles through dependencies chosen cuts created
            if sid not in zs:
                continue
            terms = {zs[sid]: 1}
            for e in cyc:
                if e in ys:
                    terms[ys[e]] = terms.get(ys[e], 0) - 1
            for k in creators:
                terms[xs[k]] = terms.get(xs[k], 0) + 1
            m.add(terms, ub=len(creators), name="a created cycle must be cut")

    def _search(self, cuts: list[Cut], targets, state, full, mode, limit, max_api, time_limit):
        """Benders loop. When the master's set creates a new smell, a clean subset of it is also built directly
        (:meth:`_repair`), so a clean plan comes out even if the loop does not settle within its budget."""
        try:
            return self._loop(cuts, targets, state, full, mode, limit, max_api, time_limit)
        except _Budget:
            return state.get("fallback")

    def _loop(self, cuts, targets, state, full, mode, limit, max_api, time_limit):
        """Every clean set the master proposes is an incumbent (its smells removed counted on the simulation);
        the master's promise is an upper bound that the learnt cycles and cuts tighten. The best incumbent is
        returned when the promise is met or the rounds are used up."""
        state["fallback"] = None

        def better(a, b):
            return b is None or (a is not None and a[1]["detector"]["removed"] > b[1]["detector"]["removed"])
        for _ in range(MAX_ROUNDS):
            res = self._master(cuts, targets, state, mode, limit, max_api, time_limit)
            if res is None:
                break
            chosen, promised = res
            ops = [o for k in chosen for o in cuts[k].ops]
            entry = full(ops)
            bad_new = (entry.get("new_smell_count") or 0) > 0
            if bad_new or (entry.get("checks") or {}).get("status") == "blocked":
                if state["fallback"] is None:                # a clean plan from this set, whatever the loop does
                    state["fallback"] = self._repair(chosen, cuts, full, targets)
                state["cuts"].append(self._culprit(chosen, cuts, full, bad_new))
                continue
            res = self._result(ops, entry, chosen, cuts, targets)
            if better(res, state["fallback"]):
                state["fallback"] = res
            if not self._learn(ops, chosen, promised, cuts, targets, state):
                if res is None:
                    state["cuts"].append(list(chosen))
                    continue
                break                                        # the promise is met: no better set exists
        return state["fallback"]

    def _result(self, ops, entry, chosen, cuts, targets):
        st = self.status(ops, targets)
        removed = sum(v == "removed" for v in st.values())
        if removed == 0:
            return None
        entry = {**entry, "detector": {"targets": len(targets), "removed": removed,
                                       "smaller": sum(v == "smaller" for v in st.values()),
                                       "removed_ids": sorted(k for k, v in st.items() if v == "removed")[:50]}}
        return ops, entry, [cuts[k] for k in chosen]

    def _learn_cycles(self, ops, chosen, promised, cuts, targets, state) -> bool:
        """Cycles left among the elements of smells the master expected to remove; True if any was added."""
        st = self.status(ops, targets)
        missing = [sid for sid in promised if st.get(sid) != "removed"]
        code, added = None, False
        for sid in missing:
            i = next(x for x in targets if x.smell_id == sid)
            code = code or self.after(ops)
            lv, wt = self._view(i)
            g = code.graph(lv, wt)
            try:
                cyc = nx.find_cycle(g.subgraph([m for m in i.members if m in g]))
            except nx.NetworkXNoCycle:
                continue
            cyc = [(lv, wt, a, b) for a, b, *_ in cyc]
            if any(set(cyc) == set(k) for k in state["cycles"].get(sid, [])) or \
                    any(x[0] == sid and set(x[1]) == set(cyc) for x in state["extra"]):
                # a dependency one chosen cut removes, another one brings back: they do not go together
                found = self._undoing(ops, chosen, cuts, cyc)
                if found:
                    state.setdefault("conflicts", []).extend(found)
                else:
                    state["cuts"].append(list(chosen))
                return True
            created = [e for e in cyc if not self.base.graph(lv, wt).has_edge(e[2], e[3])]
            if created:
                creators = [k for k in chosen if set(created) & cuts[k].adds] or list(chosen)
                state["extra"].append((sid, cyc, creators))
            else:
                state["cycles"].setdefault(sid, []).append(cyc)
            added = True
        return added

    def _undoing(self, ops, chosen, cuts, cyc) -> list[tuple]:
        """(dependency, cut) pairs: the dependency is removed by a chosen cut but present after all of them,
        because the other cut (which changes a class behind it) brings it back."""
        rf = self.planner.rf
        st = simm.apply(rf, ops)
        moved = {c: o["to_package"] for o in ops if o["op"] == "move_class" for c in o.get("tests", [])}

        def pkg(c):
            return moved.get(c) or self.test_pkg.get(c) or st.package.get(c) or st.interfaces.get(c)
        out = []
        for e in cyc:
            lv, wt, a, b = e
            claimed = [k for k in chosen if e in cuts[k].cuts]
            if not claimed:
                continue
            pairs = list(st.edges) + (list(self.test_edges) if wt else [])
            behind = {(x, y) for x, y in pairs if (pkg(x), pkg(y)) == (a, b)} if lv == "package" else {(a, b)}
            classes = {c for pr in behind for c in pr}
            for k in chosen:
                if k in claimed:
                    continue
                touched = {o.get(f) for o in cuts[k].ops for f in ("class", "from_class", "to_class", "client",
                                                                   "provider")} - {None}
                if touched & classes:
                    out.append((e, k))
        return out

    def _repair(self, chosen: list[int], cuts: list[Cut], full, targets):
        """A clean subset of the chosen cuts, built greedily: the most useful cut first, each kept only if the
        set stays clean (one simulation per cut)."""
        kept: list[int] = []
        entry = None
        for k in sorted(chosen, key=lambda k: (-cuts[k].gain, -len(cuts[k].cuts), cuts[k].cost)):
            trial = kept + [k]
            e = full([o for j in trial for o in cuts[j].ops])
            if (e.get("new_smell_count") or 0) == 0 and (e.get("checks") or {}).get("status") != "blocked":
                kept, entry = trial, e
        if not kept:
            return None
        return self._result([o for k in kept for o in cuts[k].ops], entry, kept, cuts, targets)

    def _culprit(self, chosen: list[int], cuts: list[Cut], full, new: bool) -> list[int]:
        """Smallest subset of the chosen cuts that still fails (delta debugging on the simulation)."""
        def bad(ks: list[int]) -> bool:
            e = full([o for k in ks for o in cuts[k].ops])
            return (e.get("new_smell_count") or 0) > 0 if new else (e.get("checks") or {}).get("status") == "blocked"
        idx, n = list(chosen), 2
        while len(idx) >= 2:
            size = max(len(idx) // n, 1)
            parts = [idx[i:i + size] for i in range(0, len(idx), size)]
            for part in parts:
                if bad(part):
                    idx, n = part, 2
                    break
            else:
                for part in parts:
                    rest = [k for k in idx if k not in part]
                    if rest and bad(rest):
                        idx, n = rest, max(n - 1, 2)
                        break
                else:
                    if n >= len(idx):
                        break
                    n = min(n * 2, len(idx))
        return idx


class _Budget(Exception):
    """The evaluation budget of a group is used up."""


def _ops_key(ops: list[dict]) -> tuple:
    return tuple(sorted(str(sorted((k, str(v)) for k, v in o.items() if k not in ("check", "reason"))) for o in ops))
