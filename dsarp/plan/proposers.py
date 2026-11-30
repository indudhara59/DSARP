"""More planners that propose steps (all deterministic; the simulator and the checks decide).

* **Community detection** (Louvain modularity, networkx): the classes of a group's packages are clustered by
  their dependencies and co-changes; classes that must stay (protected, frozen API) are anchors. Each cluster
  is assigned the package that holds most of its anchors (or most of its classes); the classes of a cluster
  that live elsewhere become move candidates. This finds regroupings that class-by-class candidates miss.
* **Beam search**: plans are built step by step; at every depth the ``width`` best partial plans (by the
  simulated score) are extended by one step from the candidate pool. An independent planner next to the
  solver and the tree search, so that agreement between planners means more.
* **Large neighbourhood search (LNS)**: starting from the best plan, a neighbourhood of steps (those touching
  the same packages) is freed and re-chosen by the exact Pareto master; the rest stays fixed. It improves
  large plans without solving the whole problem at once.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Callable

import networkx as nx

from .pareto import clean_op, conflict_key


def community_moves(rf, xf, packages: list[str], seed: int = 0, max_moves: int = 30,
                    resolution: float = 1.0) -> list[dict]:
    """Moves that align the packages of ``packages`` with dependency/co-change communities."""
    from .restructure import _move
    classes = sorted({c for p in packages for c in rf.pkg_classes.get(p, ())})
    if len(classes) < 4:
        return []
    cls = set(classes)
    g = nx.Graph()
    g.add_nodes_from(classes)
    for (s, t), e in rf.edges.items():
        if s in cls and t in cls:
            w = g.get_edge_data(s, t, {}).get("weight", 0.0)
            g.add_edge(s, t, weight=w + min(e.weight, 10) / 10.0)
    files = {rf.file.get(c, ""): c for c in classes}
    for c in classes:
        for f, n in rf.cochange.get(rf.file.get(c, ""), {}).items():
            d = files.get(f)
            if d and d != c and n >= 2:
                w = g.get_edge_data(c, d, {}).get("weight", 0.0)
                g.add_edge(c, d, weight=w + min(n, 10) / 20.0)
    if g.number_of_edges() == 0:
        return []
    comms = nx.community.louvain_communities(g, weight="weight", resolution=resolution, seed=seed)
    out = []
    for comm in sorted(comms, key=lambda c: (-len(c), sorted(c)[0])):
        if len(comm) < 2:
            continue
        anchors = [c for c in comm if rf.fixed(c)]
        votes = Counter(rf.package[c] for c in (anchors or comm))
        target, _ = max(votes.items(), key=lambda kv: (kv[1], kv[0]))
        mods = rf.pkg_modules.get(target, set())
        for c in sorted(comm):
            if rf.package[c] == target or rf.fixed(c) or (mods and rf.module.get(c) not in mods):
                continue
            if c.rsplit(".", 1)[-1] in rf.simple_names.get(target, set()):
                continue                                      # a class of that name exists there
            out.append(_move(rf, xf, c, target, rf.affinity(c, target), False,
                             f"its dependency/co-change community lives in {target}"))
            if len(out) >= max_moves:
                return out
    return out


def beam_search(pool: list[dict], evaluate: Callable[[list[dict]], dict], width: int = 4, depth: int = 6,
                max_evaluations: int = 60, acceptable: Callable[[dict], bool] | None = None) -> list[dict] | None:
    """Best acceptable plan found by beam search over ``pool`` (None if none)."""
    steps = [clean_op(o) for o in pool]
    evals = 0
    cache: dict[tuple, dict] = {}

    def ev(ops):
        nonlocal evals
        k = tuple(sorted(str(sorted(o.items())) for o in ops))
        if k not in cache:
            evals += 1
            cache[k] = evaluate(ops)
        return cache[k]

    def ok(e):
        return acceptable(e) if acceptable else (e.get("score") or 0) > 0

    beam: list[list[int]] = [[]]
    best, best_score = None, float("-inf")
    for _ in range(depth):
        cands = []
        for partial in beam:
            used = {conflict_key(steps[i]) for i in partial}
            for i, o in enumerate(steps):
                if i in partial or conflict_key(o) in used or (partial and i < partial[-1]):
                    continue
                if evals >= max_evaluations:
                    break
                ops = [steps[j] for j in partial + [i]]
                e = ev(ops)
                cands.append((e.get("score") or 0, partial + [i], e))
        if not cands:
            break
        cands.sort(key=lambda x: -x[0])
        for sc, idx, e in cands:
            if ok(e) and sc > best_score:
                best, best_score = [steps[j] for j in idx], sc
        beam = [idx for _, idx, _ in cands[:width]]
        if evals >= max_evaluations:
            break
    return best


def lns_improve(plan: list[dict], pool: list[dict], evaluate: Callable[[list[dict]], dict],
                master: Callable[[list[dict], list[dict]], list[dict] | None], rounds: int = 4,
                acceptable: Callable[[dict], bool] | None = None) -> list[dict] | None:
    """Free the steps touching each package of ``plan`` in turn and let ``master(fixed, free)`` re-choose them;
    keep a change when the simulated score improves. Returns the improved plan or None."""
    def pkgs(o):
        return {o.get("from_package"), o.get("to_package")} - {None, ""}
    cur = [clean_op(o) for o in plan]
    cur_e = evaluate(cur)
    cur_s = cur_e.get("score") or 0
    improved = False
    hoods = sorted({p for o in cur for p in pkgs(o)})[:rounds]
    pool = [clean_op(o) for o in pool]
    for p in hoods:
        fixed = [o for o in cur if p not in pkgs(o)]
        free = [o for o in pool if p in pkgs(o)]
        if not free:
            continue
        new = master(fixed, free)
        if not new:
            continue
        cand = fixed + new
        e = evaluate(cand)
        if (e.get("score") or 0) > cur_s + 1e-6 and (acceptable(e) if acceptable else True):
            cur, cur_s, improved = cand, e.get("score") or 0, True
    return cur if improved else None
