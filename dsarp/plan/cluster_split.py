"""Split a god component by clustering its classes (added to :func:`.restructure.split_god`).

:func:`.restructure.split_god` moves whole *units*: classes related by association, aggregation,
composition or inheritance, with their nested classes and tests. In large packages these relations
often glue most of the package into one unit, and one protected or widely used class then pins the
whole unit, so no split is possible. This planner works on smaller pieces and lets cohesion decide
(the classic software-clustering approach of Bunch, Mitchell and Mancoridis, IEEE TSE 2006, and the
package re-modularization of Bavota et al., EMSE 2013):

1. **Atoms.** A production class with its nested classes and its tests (by name or exclusive use);
   a test class that tests several classes is an atom of its own. Atoms are never broken up.
2. **Clusters.** Louvain community detection on the atom graph, weighted by dependencies (production
   and test code) and relations, with a fixed seed (the same input gives the same clusters). A
   cluster larger than ``CLUSTER_CAP`` types is split again with a higher resolution. Atoms whose
   class must stay (protected, or widely used public API) are taken out of their cluster and stay.
3. **Assignment** (CP-SAT, or HiGHS). Each cluster stays or goes to one of up to four new
   sub-packages::

       x[a,p] = 1        cluster a ends up in part p (part 0: the package itself)
       size(p) <= 30     new parts; part 0 may keep a remainder ``over`` (the remaining smell)
       E[p,q] >= x[a,p] + x[b,q] - 1       for a dependency a -> b between clusters
       E[p,0] >= x[a,p]  if a uses a package of the package cycle the package is in (and E[0,p] reversed)
       o[p] >= o[q] + 1 - big (1 - E[p,q])   the parts and the package cycle form no new cycle
       sets(p) = sum k[a] x[a,p] - sum merge[a,c] y[a,c,p]     (related sets of classes in part p)
       f[p] >= 5 sets(p) - size(p) + 1  unless size(p) < 6        (Designite's feature concentration)
       minimise  over * BIG + moves + cut dependencies between clusters + new packages + FC_COST * f

   ``k[a]`` is the number of sets of related classes (association, aggregation, composition,
   inheritance) in cluster ``a``, ``merge[a,c]`` how many of them join when ``a`` and ``c`` share a
   part (exact for each pair). Without the ``f`` term the parts of a split are often each a bin of
   unrelated classes, i.e. new feature-concentration smells; with it the solver keeps related classes
   together where it can. When the package has the smell today (``k0`` sets in ``n0`` types), part 0
   is only held to "no worse than today": ``g >= n0 sets(0) - k0 size(0)`` (cost scaled by ``5 / n0``).
   A new sub-package with the smell counts as a new smell, an old package with a higher LCC as a
   worse one; a god component whose largest set of related classes is above the limit cannot be split
   without either, so the two strengths of the term give different trade-offs for the score to judge:
   ``cluster_*`` (FC_COST) and ``cluster_cohesive_*`` (COHESIVE_COST).

   The package cycle (all packages strongly connected with the package today) counts as part 0:
   a new sub-package may use the cycle or be used by it, not both, so it never joins a cycle.
   A test-only cluster can only go to a part that receives production classes.

Plans ``cluster_*``; when no split without a new cycle exists, ``cluster_open_*`` allows them at a
cost, and the simulation reports the new cycles like for every other plan. The simulation, the
checks and the score decide between these plans and the unit-based ones.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import networkx as nx

from . import solver as slv
from .extra import FC_MIN_TYPES, GOD_CLASSES, extra, fc_present
from .facts import RepoFacts
from .generator import Plan

CLUSTER_CAP = 12              # types per cluster: small enough to pack the parts, large enough to stay cohesive
MAX_PARTS = 4
NEW_PACKAGE_COST = 3.0
CUT_COST = 0.4                # per log(1 + dependencies) cut between two clusters
OPEN_CYCLE_COST = 20.0
RESOLUTIONS = (1.0, 2.0, 4.0, 8.0)
FC_COST = 1.0                 # per unit of 5 * sets - types + 1 above Designite's feature-concentration limit
COHESIVE_COST = 6.0           # the same, for the variant that puts cohesion before fewer moves


# ------------------------------------------------------------------------ atoms and clusters

def atoms(rf: RepoFacts, pkg: str) -> tuple[list[dict], int]:
    """Atoms of ``pkg`` (see the module docstring) and the number of types the detector counts."""
    xf = extra(rf)
    types = sorted(t for t, p in xf.type_pkg.items() if p == pkg and t not in xf.generated)
    ts = set(types)
    tops = [t for t in types if xf.top.get(t, t) == t]
    nested = defaultdict(list)
    for t in types:
        top = xf.top.get(t, t)
        if top != t:
            nested[top].append(t)
    out, taken = [], set()
    for c in tops:
        if c not in rf.prod:
            continue
        members = {c, *nested.get(c, [])}
        tests = [x for x in xf.tests_of(c) if x in ts and x not in taken]
        for x in tests:
            members |= {x, *nested.get(x, [])}
        taken |= members
        out.append({"class": c, "types": sorted(members), "tests": tests, "prod": True,
                    "fixed": rf.fixed(c)})
    for c in tops:
        if c in taken:
            continue
        members = {c, *nested.get(c, [])}
        taken |= members
        out.append({"class": c, "types": sorted(members), "tests": [c], "prod": False, "fixed": None})
    for t in types:                     # nested types whose top is not in the package (rare): stay
        if t not in taken:
            out.append({"class": t, "types": [t], "tests": [], "prod": False, "fixed": "nested type"})
    for a in out:
        a["size"] = len(a["types"])
    return out, len(types)


def atom_graph(rf: RepoFacts, ats: list[dict]) -> tuple[nx.Graph, Counter]:
    """Undirected weighted graph of the atoms, and the directed dependency counts between them."""
    xf = extra(rf)
    of = {t: i for i, a in enumerate(ats) for t in a["types"]}
    top = xf.top
    g = nx.Graph()
    g.add_nodes_from(range(len(ats)))
    directed: Counter = Counter()
    for (s, t), e in rf.edges.items():
        a, b = of.get(s), of.get(t)
        if a is not None and b is not None and a != b:
            directed[(a, b)] += e.weight
    for tst, c in xf.test_edges:
        a, b = of.get(tst), of.get(c)
        if a is not None and b is not None and a != b:
            directed[(a, b)] += 1
    d = rf.model.deps
    for st, tt in zip(d["source_type"], d["target_type"]):          # test code using test code
        a, b = of.get(top.get(st, st)), of.get(top.get(tt, tt))
        if a is not None and b is not None and a != b and not ats[a]["prod"] and not ats[b]["prod"]:
            directed[(a, b)] += 1
    for (a, b), w in directed.items():
        if g.has_edge(a, b):
            g[a][b]["weight"] += w
        else:
            g.add_edge(a, b, weight=float(w))
    for pr in xf.rel_pairs:
        x, y = tuple(pr)
        a, b = of.get(x), of.get(y)
        if a is not None and b is not None and a != b:
            if g.has_edge(a, b):
                g[a][b]["weight"] += 2.0
            else:
                g.add_edge(a, b, weight=2.0)
    return g, directed


def clusters(g: nx.Graph, ats: list[dict], cap: int = CLUSTER_CAP) -> list[list[int]]:
    """Louvain communities of the movable atoms, re-split above ``cap`` types; fixed atoms alone."""
    movable = [i for i, a in enumerate(ats) if not a["fixed"]]
    out = [[i] for i, a in enumerate(ats) if a["fixed"]]

    def size(c):
        return sum(ats[i]["size"] for i in c)

    todo = [(sorted(movable), 0)]
    while todo:
        nodes, level = todo.pop()
        if not nodes:
            continue
        if size(nodes) <= cap or len(nodes) == 1 or level >= len(RESOLUTIONS):
            out.append(nodes)
            continue
        sub = g.subgraph(nodes)
        comms = nx.community.louvain_communities(sub, weight="weight", resolution=RESOLUTIONS[level], seed=0)
        comms = [sorted(c) for c in comms]
        if len(comms) == 1:
            todo.append((nodes, level + 1))
            continue
        for c in comms:
            todo.append((c, level + 1 if size(c) > cap else level))
    return sorted(out, key=lambda c: (min(c), len(c)))


def cycle_packages(rf: RepoFacts, pkg: str) -> set[str]:
    """The other packages strongly connected with ``pkg`` today (its package cycle)."""
    pg = nx.DiGraph()
    for (s, t) in rf.edges:
        a, b = rf.package.get(s), rf.package.get(t)
        if a and b and a != b:
            pg.add_edge(a, b)
    if pkg not in pg:
        return set()
    for comp in nx.strongly_connected_components(pg):
        if pkg in comp:
            return set(comp) - {pkg}
    return set()


# ------------------------------------------------------------------------ the plans

def cluster_split(rf: RepoFacts, gid: str, pkg: str, time_limit: float = 60.0, backend: str = "auto",
                  max_parts: int = MAX_PARTS) -> tuple[list[Plan], dict]:
    from .restructure import _key, _move, _solve_variants, name_part, split_cost

    xf = extra(rf)
    ats, n_types = atoms(rf, pkg)
    if n_types <= GOD_CLASSES or not ats:
        return [], {"skipped": f"{pkg} has {n_types} types (limit {GOD_CLASSES})"}
    g, directed = atom_graph(rf, ats)
    cls = clusters(g, ats)
    of_atom = {i: k for k, c in enumerate(cls) for i in c}
    size = [sum(ats[i]["size"] for i in c) for c in cls]
    fixed = [any(ats[i]["fixed"] for i in c) for c in cls]
    prod = [any(ats[i]["prod"] for i in c) for c in cls]
    movable_types = sum(s for s, f in zip(size, fixed) if not f)
    k = min(max_parts, max(1, math.ceil((n_types - GOD_CLASSES) / GOD_CLASSES)))
    if movable_types == 0:
        return [], {"skipped": f"no class of {pkg} may move"}
    parts = [pkg] + [f"#{j}" for j in range(1, k + 1)]
    cdeps: Counter = Counter()
    for (a, b), w in directed.items():
        ca, cb = of_atom[a], of_atom[b]
        if ca != cb:
            cdeps[(ca, cb)] += w
    cut_w: Counter = Counter()
    for (a, b), w in cdeps.items():
        cut_w[tuple(sorted((a, b)))] += w
    # dependencies between the clusters and the other packages of the package cycle
    cyc = cycle_packages(rf, pkg)
    owner = {t: of_atom[i] for i, a in enumerate(ats) for t in a["types"]}
    uses_cycle, used_by_cycle = set(), set()
    for (s, t) in rf.edges:
        if s in owner and rf.package.get(t) in cyc:
            uses_cycle.add(owner[s])
        if t in owner and rf.package.get(s) in cyc:
            used_by_cycle.add(owner[t])
    # related sets per cluster and how many join when two clusters share a part
    xf_rel = defaultdict(set)
    for pr in xf.rel_pairs:
        x_, y_ = tuple(pr)
        if x_ in owner and y_ in owner:
            xf_rel[x_].add(y_)
            xf_rel[y_].add(x_)

    def n_sets(types):
        sub = nx.Graph()
        sub.add_nodes_from(types)
        ts_ = set(types)
        for t in types:
            for u in xf_rel.get(t, ()):
                if u in ts_:
                    sub.add_edge(t, u)
        return nx.number_connected_components(sub)

    ctypes = [[t for i in c for t in ats[i]["types"]] for c in cls]
    ksets = [n_sets(ts) for ts in ctypes]
    merge = {}
    for t, us in xf_rel.items():
        for u in us:
            a, c = owner[t], owner[u]
            if a < c and (a, c) not in merge:
                merge[(a, c)] = ksets[a] + ksets[c] - n_sets(ctypes[a] + ctypes[c])
    merge = {k_: v for k_, v in merge.items() if v > 0}
    k_now = n_sets([t for ts in ctypes for t in ts])
    fc_now = fc_present(n_types, k_now)
    info = {"types": n_types, "limit": GOD_CLASSES, "atoms": len(ats), "clusters": len(cls),
            "feature_concentration_today": fc_now,
            "movable_types": movable_types, "new_parts": k, "package_cycle": len(cyc)}

    def build(open_cycles: bool, fc_cost: float = FC_COST):
        def b():
            m = slv.LinearModel()
            cost, back, meta = {}, {}, {"moves": {}}
            for a in range(len(cls)):
                opts = [pkg] if fixed[a] else parts
                vs = [m.binary(f"x|{a}|{p}") for p in opts]
                m.add({v: 1 for v in vs}, lb=1, ub=1)
                for p in opts[1:]:
                    v = f"x|{a}|{p}"
                    members = [ats[i] for i in cls[a]]
                    cost[v] = round(sum(split_cost(rf, x["class"]) for x in members if x["prod"])
                                    + 0.3 * sum(len(x["tests"]) for x in members), 3)
                    meta["moves"][v] = (a, p)
            over = m.var("over", 0, n_types)
            back[over] = 1.0
            m.add({**{f"x|{a}|{pkg}": size[a] for a in range(len(cls))}, over: -1}, ub=GOD_CLASSES)
            for p in parts[1:]:
                terms = {f"x|{a}|{p}": size[a] for a in range(len(cls)) if m.has(f"x|{a}|{p}")}
                if terms:
                    m.add(terms, ub=GOD_CLASSES, name=f"size {p}")
                used = m.binary(f"used|{p}")
                cost[used] = NEW_PACKAGE_COST
                for a in range(len(cls)):
                    if m.has(f"x|{a}|{p}"):
                        m.add({f"x|{a}|{p}": 1, used: -1}, ub=0)
                        if not prod[a]:              # tests go where the classes they test go
                            m.add({f"x|{a}|{p}": 1, **{f"x|{c}|{p}": -1 for c in range(len(cls))
                                                       if prod[c] and m.has(f"x|{c}|{p}")}}, ub=0)
            for (a, c), w in cut_w.items():
                cut = m.binary(f"cut|{a}|{c}")
                cost[cut] = round(CUT_COST * math.log1p(w), 3)
                for p in parts:
                    xa, xc = f"x|{a}|{p}", f"x|{c}|{p}"
                    terms = {cut: 1}
                    if m.has(xa):
                        terms[xa] = -1
                    if m.has(xc):
                        terms[xc] = terms.get(xc, 0) + 1
                    m.add(terms, lb=0)
            # feature concentration of the parts (soft)
            nmax = n_types + 1
            for p in parts:
                xs = {a: f"x|{a}|{p}" for a in range(len(cls)) if m.has(f"x|{a}|{p}")}
                if not xs:
                    continue
                ys = {}
                for (a, c), w in merge.items():
                    if a in xs and c in xs:
                        y = m.binary(f"y|{a}|{c}|{p}")
                        m.add({y: 1, xs[a]: -1}, ub=0)
                        m.add({y: 1, xs[c]: -1}, ub=0)
                        ys[y] = w
                if p == pkg and fc_now:                    # no worse than today
                    g_ = m.var("fc_worse", 0, 5 * n_types * n_types)
                    cost[g_] = fc_cost * 5.0 / n_types
                    m.add({**{v: n_types * ksets[a] - k_now * size[a] for a, v in xs.items()},
                           **{y: -n_types * w for y, w in ys.items()}, g_: -1}, ub=0)
                    continue
                terms = {v: 5 * ksets[a] - size[a] for a, v in xs.items()}
                terms.update({y: -5 * w for y, w in ys.items()})
                small = m.binary(f"small|{p}")              # fewer than FC_MIN_TYPES types: no smell
                m.add({**{v: size[a] for a, v in xs.items()}, small: nmax}, ub=FC_MIN_TYPES - 1 + nmax)
                f = m.var(f"fc|{p}", 0, 5 * nmax)
                cost[f] = fc_cost
                big_f = 5 * sum(ksets) + 1
                m.add({**terms, f: -1, small: -big_f}, ub=-1)
            edges = set()
            for (a, c) in cdeps:
                for p in parts:
                    for q in parts:
                        if p != q and m.has(f"x|{a}|{p}") and m.has(f"x|{c}|{q}"):
                            e = f"E|{p}|{q}"
                            if not m.has(e):
                                m.binary(e)
                            edges.add(e)
                            m.add({e: 1, f"x|{a}|{p}": -1, f"x|{c}|{q}": -1}, lb=-1)
            for a in range(len(cls)):
                for p in parts[1:]:
                    xa = f"x|{a}|{p}"
                    if not m.has(xa):
                        continue
                    for e, flag in ((f"E|{p}|{pkg}", a in uses_cycle), (f"E|{pkg}|{p}", a in used_by_cycle)):
                        if flag:
                            if not m.has(e):
                                m.binary(e)
                            edges.add(e)
                            m.add({e: 1, xa: -1}, lb=0)
            big = len(parts) + 1
            for p in parts:
                m.var(f"o|{p}", 0, big)
            for e in sorted(edges):
                _, p, q = e.split("|")
                terms = {f"o|{p}": 1, f"o|{q}": -1, e: -big}
                if open_cycles:
                    kv = m.binary(f"k|{p}|{q}")
                    cost[kv] = OPEN_CYCLE_COST
                    terms[kv] = big
                m.add(terms, lb=1 - big)
            return m, cost, back, meta
        return b

    def ops_of(sol, meta):
        by_part: dict[str, list[int]] = defaultdict(list)
        for v, (a, p) in meta["moves"].items():
            if sol.value(v) > 0.5:
                by_part[p].append(a)
        names, taken = {}, set()
        for n_, p in enumerate(sorted(by_part, key=lambda p: -sum(size[a] for a in by_part[p]))):
            members = [ats[i]["class"] for a in by_part[p] for i in cls[a] if ats[i]["prod"]]
            names[p] = name_part(rf, pkg, members, taken, n_ + 1)
            taken.add(names[p])
        ops = []
        for p, cs in by_part.items():
            to = names[p]
            prod_atoms = [i for a in cs for i in cls[a] if ats[i]["prod"]]
            listed = ", ".join(ats[i]["class"].rsplit(".", 1)[-1] for i in prod_atoms[:4]) + \
                (" ..." if len(prod_atoms) > 4 else "")
            why = (f"split {pkg} ({n_types} types, limit {GOD_CLASSES}): {listed} depend mostly on each other "
                   f"(dependency clustering)")
            first: dict[int, dict] = {}
            for i in prod_atoms:
                a = ats[i]
                op = _move(rf, xf, a["class"], to, None, True, why)
                if a["tests"]:
                    op["tests"] = list(a["tests"])
                else:
                    op.pop("tests", None)
                ops.append(op)
                first[i] = op
            for a_ in cs:                 # test classes of several classes go with the class they use most
                for i in cls[a_]:
                    if ats[i]["prod"]:
                        continue
                    used = Counter({j: w for (s, j), w in directed.items() if s == i and j in first})
                    target = first[used.most_common(1)[0][0]] if used else (ops[-1] if ops else None)
                    if target is not None:
                        target.setdefault("tests", []).append(ats[i]["class"])
        return ops

    plans = []
    for prefix, fc_cost in (("cluster_", FC_COST), ("cluster_cohesive_", COHESIVE_COST)):
        found = _solve_variants(build(False, fc_cost), gid, time_limit, backend, ops_of)
        for p in found:
            p.name = prefix + p.name
        best = found[0] if found else None
        if best is None or not best.operations or best.remaining > 0:
            open_ = _solve_variants(build(True, fc_cost), gid, time_limit, backend, ops_of)
            for p in open_:
                p.name = prefix + "open_" + p.name
            found += open_
        plans += found
    keys = []
    out = []
    for p in plans:
        k_ = _key(p)
        if p.operations and k_ not in keys:
            keys.append(k_)
            out.append(p)
    plans = out
    info["remaining"] = min((p.remaining for p in plans), default=None)
    return plans, info
