"""Guided refactorings (tier B) and design advice (tier C) for groups without a verifiable plan.

DSARP's verified plans (tier A) only use changes it can apply and test automatically: moves, interface
extraction, dead-code deletion, import removal. Some smells need a design change that it cannot apply
mechanically. For those groups this module adds, on top of the existing plans:

**Tier B, guided refactorings.** An exact refactoring with its measured effect, computed from the
member-level dependencies of the program model; it is not applied or tested automatically, and it is
never counted as a fix.

* **Extract Class** for a hub-like class (Arcan: fan-in and fan-out above the median and balanced, test
  classes counted as clients). The class's methods and fields are grouped by what they share (calls,
  field accesses) with Louvain community detection (fixed seed); one or two groups become a new class next
  to it. Clients that only use members of the extracted group then depend on the new class, dependencies
  that only the extracted group needs go with it. Arcan's rule is applied again to the class graph after
  the change, for the old and the new class (JDeodorant's Extract Class, Fokaefs, Tsantalis et al. 2011;
  Bavota et al. 2014).
* **Introduce Facade** for scattered functionality. A facade class in one concern package offers static
  delegates for the static methods, static fields and constructors of the other concern packages that the
  scattering methods use (exception classes excepted: they are thrown and caught by type); a method whose
  uses of a concern class are all delegable then reaches that class through the facade. Designite's rule (more than one method per package using concern classes of two or
  more other packages) is applied again (Facade, Gamma et al.).

**Tier C, design advice.** For every group that has a smell at this commit but no plan of tier A or B, a
rule-based recommendation from the catalogue of refactorings for its smell type, filled in with the
group's own elements and numbers (no language model; the optional ``dsarp advise`` adds one).

Every group gets a ``tier``: ``A`` (a verifiable plan is recommended), ``B``, ``C``, or ``-`` (not a
smell at this commit).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

import networkx as nx

from .. import detect as det
from ..outcome import NOT_A_SMELL
from .facts import RepoFacts, tokens

MAX_COMMUNITIES = 12
DELEGABLE = {"call", "new", "field_access"}


# ------------------------------------------------------------------------ Extract Class

def _class_graph(rf: RepoFacts):
    from .extra import extra
    g = nx.DiGraph()
    g.add_nodes_from(rf.prod)
    g.add_edges_from(rf.edges)
    g.add_edges_from(extra(rf).test_edges)           # Arcan counts test classes as clients
    return g


def _new_name(rf: RepoFacts, owner: str, members: list[str], suffix: str = "") -> str:
    pkg, simple = rf.package.get(owner, owner.rsplit(".", 1)[0]), owner.rsplit(".", 1)[-1]
    own = tokens(simple) | {"get", "set", "is", "has", "create", "new", "init", "to", "from", "with"}
    words = Counter()
    for m in members:
        for w in tokens(m.split("#", 1)[1].split("(")[0]):
            if w not in own and w.isalpha():
                words[w] += 1
    taken = rf.simple_names.get(pkg, set())
    for w, _ in words.most_common():
        name = simple + w.capitalize() + suffix
        if name not in taken:
            return f"{pkg}.{name}"
    k = 2
    while f"{simple}Part{k}{suffix}" in taken:
        k += 1
    return f"{pkg}.{simple}Part{k}{suffix}"


def extract_class(rf: RepoFacts, hub: str, th: det.Thresholds | None = None) -> dict | None:
    """A guided Extract Class plan for hub-like class ``hub`` (see the module docstring), or None."""
    from .classlevel import CLASS_HUB, index
    from .extra import extra
    th = th or CLASS_HUB
    hub = rf.top.get(hub, hub)
    g = _class_graph(rf)
    if hub not in g:
        return None
    base = det.hubs(g, th)
    r0 = base.loc[hub]
    if not bool(r0["hub"]):
        return None
    ix, xf = index(rf), extra(rf)
    members = {m for m, i in rf.member_info.items() if i["owner"] == hub}
    movable = set()
    for m in members:
        i = rf.member_info[m]
        name = m.split("#", 1)[1]
        if i["kind"] == "field" or (i["kind"] == "method" and not name.startswith("<") and not i["override"]
                                    and not rf._is_overridden(m) and not i.get("protected")):
            movable.add(m)
    mg = nx.Graph()
    for m in movable:
        if rf.member_info[m]["kind"] == "method":
            mg.add_node(m)
            for tgt, top, _ in ix.member_uses.get(m, []):
                if top == hub and tgt in movable and tgt != m:
                    w = mg[m][tgt]["weight"] + 1 if mg.has_edge(m, tgt) else 1
                    mg.add_edge(m, tgt, weight=w)
    if mg.number_of_nodes() < 2:
        return None
    comms = [set(c) for c in nx.community.louvain_communities(mg, weight="weight", seed=0)]
    comms = [c for c in comms if any(rf.member_info[m]["kind"] == "method" for m in c)]
    comms.sort(key=lambda c: (-len(c), sorted(c)[0]))
    comms = comms[:MAX_COMMUNITIES]
    # who uses what of the hub, and what the hub's members use
    users: dict[str, set[str]] = defaultdict(set)
    type_users: set[str] = set()
    for src, a, tgt, kind in ix.rows_to.get(hub, []):
        if a == hub:
            continue
        if "#" in tgt and tgt in members:
            users[a].add(tgt)
        else:
            type_users.add(a)
    for tst, tgt, kind in xf.test_rows.get(hub, []):
        if "#" in tgt and tgt in members:
            users[tst].add(tgt)
        else:
            type_users.add(tst)
    out_srcs: dict[str, set] = defaultdict(set)
    for src, tgt, b, kind in ix.rows_from.get(hub, []):
        if b != hub:
            out_srcs[b].add(src if "#" in src and src in members else None)
    inside_uses = defaultdict(set)                       # member -> hub members it uses
    for m in members:
        for tgt, top, _ in ix.member_uses.get(m, []):
            if top == hub and tgt in members and tgt != m:
                inside_uses[m].add(tgt)

    def evaluate(s: set[str]) -> dict:
        moved_users = sorted(u for u, t in users.items() if t and t <= s and u not in type_users)
        both = sorted(u for u, t in users.items() if t & s and u not in moved_users)
        moved_out = sorted(b for b, ss in out_srcs.items() if None not in ss and ss <= s)
        new_out = sorted(b for b, ss in out_srcs.items() if ss & s)
        n = "__new__"
        g2 = g.copy()
        g2.remove_edges_from([(u, hub) for u in moved_users])
        g2.remove_edges_from([(hub, b) for b in moved_out])
        g2.add_node(n)
        g2.add_edges_from([(u, n) for u in moved_users + both])
        g2.add_edges_from([(n, b) for b in new_out])
        if any(inside_uses[m] - s for m in s):
            g2.add_edge(n, hub)
        if any(inside_uses[m] & s for m in members - s):
            g2.add_edge(hub, n)
        h = det.hubs(g2, th)
        r, rn = h.loc[hub], h.loc[n]
        return {"members": sorted(s), "moved_users": moved_users, "shared_users": both, "moved_out": moved_out,
                "hub_after": bool(r["hub"]), "new_is_hub": bool(rn["hub"]),
                "fan_in": int(r["fan_in"]), "fan_out": int(r["fan_out"]),
                "max_in": int(r["in_threshold"]), "max_out": int(r["out_threshold"]),
                "new_fan_in": int(rn["fan_in"]), "new_fan_out": int(rn["fan_out"]),
                "uses_rest": any(inside_uses[m] - s for m in s), "used_by_rest": any(inside_uses[m] & s
                                                                                    for m in members - s)}

    tried = [evaluate(c) for c in comms]
    tried += [evaluate(a | b) for a, b in combinations(comms[:8], 2)]
    if not tried:
        return None
    fan0 = int(r0["fan_in"]) + int(r0["fan_out"])

    def key(e):
        # removed without a new hub first, then the largest drop in dependencies, then the fewest members
        return (e["hub_after"] or e["new_is_hub"], -(fan0 - e["fan_in"] - e["fan_out"]), len(e["members"]))
    best = min(tried, key=key)
    if fan0 - best["fan_in"] - best["fan_out"] <= 0:
        return None
    new = _new_name(rf, hub, best["members"])
    methods = [m for m in best["members"] if rf.member_info[m]["kind"] == "method"]
    fields = [m for m in best["members"] if rf.member_info[m]["kind"] == "field"]
    removed = not best["hub_after"] and not best["new_is_hub"]
    short = new.rsplit(".", 1)[-1]
    steps = [f"Create class {short} in package {rf.package.get(hub)}.",
             f"Move {len(fields)} fields and {len(methods)} methods of {hub.rsplit('.', 1)[-1]} into it: "
             + ", ".join(m.split("#", 1)[1].split("(")[0] for m in (fields + methods)[:10])
             + (" ..." if len(best["members"]) > 10 else "") + "."]
    if best["used_by_rest"]:
        steps.append(f"{hub.rsplit('.', 1)[-1]} keeps a field of type {short} for the members it still calls.")
    if best["uses_rest"]:
        steps.append(f"{short} receives the {hub.rsplit('.', 1)[-1]} it needs in its constructor (or as a parameter).")
    steps.append(f"Change {len(best['moved_users'])} classes that only use the moved members to use {short}: "
                 + ", ".join(u.rsplit(".", 1)[-1] for u in best["moved_users"][:8])
                 + (" ..." if len(best["moved_users"]) > 8 else "") + "."
                 if best["moved_users"] else f"Change the callers of the moved members to use {short}.")
    steps.append("Run the tests of both classes and of the changed callers.")
    before = {"present": True, "fan_in": int(r0["fan_in"]), "fan_out": int(r0["fan_out"]),
              "max_in": int(r0["in_threshold"]), "max_out": int(r0["out_threshold"])}
    after = {"present": best["hub_after"], "fan_in": best["fan_in"], "fan_out": best["fan_out"],
             "max_in": best["max_in"], "max_out": best["max_out"]}
    return {"name": "guided_extract_class", "tier": "B", "guided": True, "refactoring": "Extract Class",
            "operations": [{"op": "extract_class", "from_class": hub, "new_class": new,
                            "methods": methods, "fields": fields, "callers": best["moved_users"] + best["shared_users"],
                            "reason": f"{len(best['members'])} members of {hub.rsplit('.', 1)[-1]} work together "
                                      "(dependency clustering of its members)"}],
            "manual_steps": steps,
            "simulation": {"target_before": before, "target_after": after, "target_removed": removed,
                           "new_smells": ([{"type": "hub_like_dependency", "central": new}]
                                          if best["new_is_hub"] else [])},
            "effect": (f"fan-in {before['fan_in']} → {after['fan_in']}, fan-out {before['fan_out']} → "
                       f"{after['fan_out']} (thresholds {after['max_in']} and {after['max_out']}); "
                       + ("no longer a hub" if removed else "still a hub, smaller")
                       + ("; the new class would be a hub itself" if best["new_is_hub"] else ""))}


# ------------------------------------------------------------------------ Introduce Facade

def facade(rf: RepoFacts, methods: list[str], concern: set[str]) -> dict | None:
    """A guided Introduce Facade plan for a scattered-functionality group (see the module docstring)."""
    from .classlevel import index
    from .extra import extra
    ix, xf = index(rf), extra(rf)
    cpk = {c: rf.package[c] for c in concern if c in rf.package}
    # exceptions are thrown and caught by type: a facade that constructs them is no design improvement
    throwable = {c for c in cpk if c.rsplit(".", 1)[-1].endswith(("Exception", "Error"))}
    rows: dict[str, dict[str, set[bool]]] = {}
    own_of = {}
    for m in methods:
        owner = xf.method_owner.get(m)
        if owner is None:
            continue
        own_of[m] = rf.package.get(owner)
        per = defaultdict(set)                                   # concern class -> {delegable?}
        qualifier = set()                                        # type references of a qualified static use
        for tgt, top, kind in ix.member_uses.get(m, []):
            if top not in cpk:
                continue
            if "#" in tgt:
                info = rf.member_info.get(tgt) or {}
                ok = kind in DELEGABLE and (info.get("static") or tgt.split("#", 1)[1].startswith("<init>"))
            elif kind == "type_ref":
                qualifier.add(top)                               # decided below: goes with the static use
                continue
            else:
                ok = kind == "new"
            per[top].add(bool(ok))
        for top in qualifier:
            if top not in per:
                per[top].add(False)                              # a type reference alone (cast, class literal)
        rows[m] = per

    def spread(m, pkgs):
        return len(pkgs - {own_of[m]}) >= 2

    def measure(target_pkg):
        per_pkg, delegated = Counter(), defaultdict(set)
        for m, per in rows.items():
            pkgs = set()
            for c, oks in per.items():
                if target_pkg is not None and cpk[c] != target_pkg and oks == {True} and c not in throwable:
                    delegated[m].add(c)
                    pkgs.add(target_pkg)
                else:
                    pkgs.add(cpk[c])
            if spread(m, pkgs):
                per_pkg[own_of[m]] += 1
        return per_pkg, delegated

    before, _ = measure(None)
    if not any(v > 1 for v in before.values()):
        return None
    best = None
    for p in sorted(set(cpk.values())):
        after, delegated = measure(p)
        k = (any(v > 1 for v in after.values()), sum(after.values()), p)
        if best is None or k < best[0]:
            best = (k, p, after, delegated)
    (_, _, _), p, after, delegated = best
    if sum(after.values()) >= sum(before.values()):
        return None
    word = p.rsplit(".", 1)[-1].capitalize()
    name = f"{p}.{word}Facade"
    if f"{word}Facade" in rf.simple_names.get(p, set()):
        name = f"{p}.{word}ConcernFacade"
    targets = sorted({c for cs in delegated.values() for c in cs})
    changed = sorted(m for m, cs in delegated.items() if cs)
    removed = not any(v > 1 for v in after.values())
    steps = [f"Create class {name.rsplit('.', 1)[-1]} in package {p}.",
             f"Give it static delegates for the static methods, static fields and constructors of "
             f"{len(targets)} classes of the other concern packages: "
             + ", ".join(t.rsplit(".", 1)[-1] for t in targets[:8]) + (" ..." if len(targets) > 8 else "") + ".",
             f"Change {len(changed)} methods to call the facade instead: "
             + ", ".join(m.split("#", 1)[0].rsplit(".", 1)[-1] + "." + m.split("#", 1)[1].split("(")[0]
                         for m in changed[:6]) + (" ..." if len(changed) > 6 else "") + ".",
             "Run the tests of the changed classes."]
    return {"name": "guided_facade", "tier": "B", "guided": True, "refactoring": "Introduce Facade",
            "operations": [{"op": "introduce_facade", "facade": name, "package": p, "delegates_for": targets,
                            "callers": changed,
                            "reason": f"one entry point in {p} for the concern spread over "
                                      f"{len(set(cpk.values()))} packages"}],
            "manual_steps": steps,
            "simulation": {"target_before": {"present": True, "methods": sum(before.values()),
                                             "packages": dict(before)},
                           "target_after": {"present": not removed, "methods": sum(after.values()),
                                            "packages": dict(after)},
                           "target_removed": removed, "new_smells": []},
            "effect": (f"scattering methods {sum(before.values())} → {sum(after.values())}; "
                       + ("no package has more than one left: removed" if removed else "smaller"))}


# ------------------------------------------------------------------------ advice (tier C)

CATALOGUE = {
    "cyclic_dependency": ("Break the cycle with dependency inversion",
                          "Find the dependency of the cycle that is cheapest to reverse (fewest uses) and let the "
                          "depending side own an interface that the other side implements; or merge packages that "
                          "always change together."),
    "unstable_dependency": ("Follow the Stable Dependencies Principle",
                            "Introduce an abstraction (interface) in {central} for what it uses from less stable "
                            "packages, implemented there; or move the used classes into a more stable package. "
                            "Dependencies that construct objects or call static members need a factory first."),
    "hub_like_dependency": ("Split the hub's responsibilities",
                            "Separate what clients use from what the hub itself depends on: extract the parts used "
                            "by different clients into their own packages (Interface Segregation), so fan-in and "
                            "fan-out no longer meet in {central}."),
    "god_component": ("Split the package by feature",
                      "Split {central} into sub-packages by feature; related classes that are larger than one "
                      "sub-package need their responsibilities separated first."),
    "feature_concentration": ("Separate the concerns",
                              "Move each unrelated set of classes in {central} to the package of the concern it "
                              "serves, or introduce a shared abstraction that relates them."),
    "scattered_functionality": ("Centralise the concern",
                                "Give the concern one entry point (a facade or a service) in one of its packages, "
                                "or treat it as a cross-cutting concern (interceptor, aspect, configuration) "
                                "instead of calls spread over many methods."),
    "cyclic_dependency:class": ("Break the class cycle",
                                "Invert one dependency with an interface, or move the members that cause it to the "
                                "class they work on."),
    "hub_like_dependency:class": ("Extract Class / Interface Segregation",
                                  "Split {central} into classes with one responsibility each, or give its clients "
                                  "narrow interfaces instead of the whole class."),
}


def advice(out: dict, kind: str) -> dict:
    title, text = CATALOGUE.get(kind, ("Design change", "The verifiable operations cannot fix this group."))
    central = out.get("central") or ", ".join((out.get("core") or [])[:3])
    why = out.get("skipped") or out.get("no_plan_reason") or ""
    m = out.get("model") or {}
    facts = []
    for k in ("fan_in", "fan_out", "max_in", "max_out", "classes", "limit", "lcc", "sets", "methods"):
        if isinstance(m.get(k), (int, float)):
            facts.append(f"{k.replace('_', ' ')} {m[k]}")
    return {"tier": "C", "title": title, "text": text.format(central=central or "the package"),
            "elements": (out.get("core") or [])[:10], "facts": facts, "why_not_automatic": why,
            "source": "rule-based catalogue (no language model)"}


# ------------------------------------------------------------------------ tiers

def not_a_smell(out: dict) -> bool:
    why = out.get("skipped") or out.get("no_plan_reason") or ""
    return not out.get("recommended") and any(k in why for k in NOT_A_SMELL)


def guide(rf: RepoFacts, out: dict, kind: str) -> None:
    """Add guided plans (tier B), advice (tier C) and the group's tier to ``out``."""
    if out.get("recommended"):
        rec = next((p for p in out.get("plans", []) if p.get("name") == out["recommended"]), {})
        removes = bool((rec.get("simulation") or {}).get("target_removed"))
        out["tier"] = "A"
        if removes:
            return                                # a verifiable plan removes it: nothing to add
    elif not_a_smell(out):
        out["tier"] = "-"
        return
    guided = []
    try:
        if kind == "hub_like_dependency:class":
            p = extract_class(rf, out.get("central") or (out.get("core") or [""])[0])
            if p:
                guided.append(p)
        elif kind == "scattered_functionality":
            ctx = out.get("context") or {}
            if ctx.get("methods"):
                p = facade(rf, ctx["methods"], set(ctx.get("concern_classes", [])))
                if p:
                    guided.append(p)
    except Exception as exc:                       # a guided plan is an extra: never fail the group for it
        out["guided_error"] = f"{type(exc).__name__}: {exc}"
    if guided:
        out["guided"] = guided
        out.setdefault("tier", "B")
    if not out.get("recommended") and not guided:
        out["advice"] = advice(out, kind)
        out["tier"] = "C"
