"""Move Method plans for scattered functionality (added to :func:`.restructure.consolidate`).

Designite reports scattered functionality when a package has more than one method that uses classes
of two or more concern packages other than its own. :func:`.restructure.consolidate` gathers the
concern classes into one package; that is often impossible (they are widely used public API). This
planner moves the scattering *methods* instead (Move Method, in the spirit of JDeodorant's
feature-envy refactoring, Tsantalis and Chatzigeorgiou, IEEE TSE 2009): a method that uses concern
classes of packages P1 and P2 and moves into a concern class of P1 only uses one package other than
its own afterwards, so it no longer counts.

For every scattering method, the destinations are the concern classes it uses whose package leaves
fewer than two other concern packages; among them the class it uses most (member-level uses), then
the cheapest. A method moves only if the existing, verified member moves allow it:

* static methods (with the static members of their class they need, :func:`.classlevel.movable_group`);
* instance methods that take the destination as a parameter and use no state of their class
  (:func:`.classlevel.movable_instance`).

Per reporting package, the smell needs at most one scattering method left; the plans fix the cheapest
``n - 1`` movable methods of each package (``move_methods``) or only the packages where that removes
the package's share completely (``move_methods_min``). Most scattering methods in practice use the
state of their class or three and more concern packages: these plans then reduce the smell (fewer
scattering methods) without removing it, and the simulation reports exactly that.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict

from .extra import extra
from .facts import RepoFacts
from .generator import Plan


def _uses(rf: RepoFacts, m: str) -> Counter:
    """Member-level uses of production classes by method ``m``."""
    from .classlevel import index
    out: Counter = Counter()
    for _, top, _ in index(rf).member_uses.get(m, []):
        out[top] += 1
    return out


def _dest_ok(rf: RepoFacts, dest: str, names: set[str], callers: set[str]) -> bool:
    if rf.kind.get(dest) != "class" or rf.protected.get(dest) or rf.fixed(dest) or dest not in rf.prod:
        return False
    taken = {mid.split("#", 1)[1].split("(")[0] for mid, i in rf.member_info.items() if i["owner"] == dest}
    if names & taken:
        return False
    if str(rf.visibility.get(dest, "public")) != "public":
        if any(rf.package.get(u) != rf.package.get(dest) for u in callers):
            return False
    return True


def _op(rf: RepoFacts, m: str, owner: str, dest: str, why: str) -> dict | None:
    from .classlevel import index, movable_group, movable_instance
    info = rf.member_info.get(m)
    if info is None or info["kind"] != "method":
        return None
    ix = index(rf)
    if info["static"]:
        grp = movable_group(rf, owner, {m})
        if not grp:
            return None
        members, extra_op = sorted(grp), {}
    else:
        k = movable_instance(rf, owner, m, dest)
        if k is None:
            return None
        members, extra_op = [m], {"instance": True, "param_index": {m: k}}
    callers = {a for x in members for _, a in ix.member_users.get(x, []) if a not in (owner, dest)}
    names = {x.split("#", 1)[1].split("(")[0] for x in members}
    if not _dest_ok(rf, dest, names, callers | {owner}):
        return None
    api = any(rf.member_info[x]["api"] for x in members)
    cost = round(1.5 + 0.5 * len(members) + 0.3 * len(callers) + (5.0 if api else 0.0), 3)
    return {"op": "move_member", **extra_op, "member": members[0], "members": members, "from_class": owner,
            "to_class": dest, "callers": sorted(callers), "cost": cost, "reason": why}


def move_methods(rf: RepoFacts, gid: str, methods: list[str], concern: set[str]) -> tuple[list[Plan], dict]:
    from .restructure import _plan
    t0 = time.time()
    xf = extra(rf)
    per_pkg: dict[str, list[str]] = defaultdict(list)
    spread: dict[str, set[str]] = {}
    for m in methods:
        owner = xf.method_owner.get(m)
        own = rf.package.get(owner)
        pk = {rf.package[c] for c in xf.method_targets.get(m, ()) if c in concern} - {own, None}
        if len(pk) >= 2:
            per_pkg[own].append(m)
            spread[m] = pk
    over = {p: ms for p, ms in per_pkg.items() if len(ms) > 1}
    options: dict[str, dict] = {}
    for p, ms in over.items():
        for m in ms:
            owner = xf.method_owner[m]
            uses = _uses(rf, m)
            dests = [c for c in xf.method_targets.get(m, ()) if c in concern
                     and len(spread[m] - {rf.package[c]}) < 2]
            best = None
            for c in sorted(dests, key=lambda c: (-uses.get(c, 0), c)):
                name = m.split("#", 1)[1].split("(")[0]
                op = _op(rf, m, owner, c, f"{name} uses classes of {len(spread[m])} concern packages; in "
                                          f"{c.rsplit('.', 1)[-1]} it uses only one other (Move Method)")
                if op is not None and (best is None or op["cost"] < best["cost"]):
                    best = op
                    if uses.get(c, 0) > 0:
                        break                   # the most used destination that works
            if best is not None:
                options[m] = best
    info = {"scattering_methods": sum(len(v) for v in per_pkg.values()),
            "to_fix": sum(len(v) - 1 for v in over.values()), "movable": len(options)}
    plans = []
    for name, full_only in (("move_methods", False), ("move_methods_min", True)):
        ops, moved, left = [], set(), 0
        for p in sorted(over):
            need = len(over[p]) - 1
            cands = sorted((options[m] for m in over[p] if m in options), key=lambda o: o["cost"])
            if full_only and len(cands) < need:
                left += need
                continue
            chosen = 0
            for o in cands:
                if chosen >= need:
                    break
                if moved & set(o["members"]):
                    continue
                ops.append(o)
                moved |= set(o["members"])
                chosen += 1
            left += need - chosen
        if ops and all(ops != p_.operations for p_ in plans):
            plans.append(_plan(gid, name, None, sum(o["cost"] for o in ops), float(left),
                               {"methods_moved": len(ops), "still_to_fix": left}, ops, time.time() - t0,
                               status="optimal" if left == 0 else "feasible"))
    return plans, info
