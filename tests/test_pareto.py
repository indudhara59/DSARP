"""Pareto planner: CP-SAT chooses steps, a (here: fake) simulator checks them, culprit sets become cuts."""

from dsarp.plan.pareto import ParetoPlanner, conflict_key


def _step(name, cls=None):
    return {"op": "move_class", "class": cls or f"p.{name}", "from_package": "p", "to_package": "q"}


A, B, C, D = _step("A"), _step("B"), _step("C"), _step("D")
A2 = {**_step("A"), "to_package": "r"}             # the same class moved elsewhere: conflicts with A


def fake_eval(ops):
    """Benefit adds up; A and B together create a new smell; D is blocked by a check."""
    names = {o["class"].split(".")[-1] for o in ops}
    benefit = 0.3 * ("A" in names) + 0.3 * ("B" in names) + 0.2 * ("C" in names) + 0.1 * ("D" in names)
    new = 1 if {"A", "B"} <= names else 0
    blocked = "D" in names
    return {"benefit": benefit, "new_smells": float(new), "new_smell_count": new, "score": benefit - 0.3 * new,
            "checks": {"status": "blocked" if blocked else "ok"}}


def test_conflicting_steps_are_never_chosen_together():
    assert conflict_key(A) == conflict_key(A2) != conflict_key(B)


def test_culprit_set_becomes_a_cut_and_the_plans_are_clean():
    pp = ParetoPlanner(fake_eval, lambda o: 1.0, backend="highs", max_evaluations=50)
    res = pp.run([[A, B, C], [D], [A2]])
    names = {n: {o["class"].split(".")[-1] for o in ops} for n, ops, _ in res.plans}
    assert "pareto_max" in names
    best = names["pareto_max"]
    assert not {"A", "B"} <= best and "D" not in best and "C" in best     # clean, not blocked, most benefit
    assert res.info["excluded"] == {"blocked alone": 1}
    assert res.info["cuts"] >= 1                                          # A+B found by delta debugging
    for _, ops, ev in res.plans:
        assert ev.new_smells == 0 and not ev.blocked
        keys = [conflict_key(o) for o in ops]
        assert len(keys) == len(set(keys))
    assert "pareto_min" in names and len(names["pareto_min"]) == 1        # smallest clean change


def test_culprit_is_found_by_delta_debugging():
    pp = ParetoPlanner(fake_eval, lambda o: 1.0, backend="highs", max_evaluations=50)
    ops = [C, A, _step("E"), B]
    idx = pp.culprit(ops, lambda e: e.new_smells > 0)
    assert sorted(ops[i]["class"] for i in idx) == ["p.A", "p.B"]


def test_custom_acceptance_and_evaluation_budget():
    pp = ParetoPlanner(fake_eval, lambda o: 1.0, backend="highs", max_evaluations=50)
    res = pp.run([[A, C]], acceptable=lambda e: e["benefit"] >= 0.45)
    assert [n for n, _, _ in res.plans] == ["pareto_max"]
    small = ParetoPlanner(fake_eval, lambda o: 1.0, backend="highs", max_evaluations=2)
    small.run([[A, B, C]])
    assert small.evaluations <= 2


def test_minimal_relaxations_name_the_smallest_set_of_rules():
    from dsarp.plan.relax import acceptable, blocking, describe, minimal_relaxations
    plans = [
        {"name": "a", "operations": [1], "benefit": 0.02, "score": 0.01, "checks": {"status": "ok"}, "smell_size": 1},
        {"name": "b", "operations": [1, 2], "benefit": 0.4, "score": -0.1, "new_smells": 1.0, "new_smell_count": 1,
         "checks": {"status": "ok"}, "smell_size": 1},
        {"name": "c", "operations": [1], "benefit": 0.6, "score": 0.3,
         "checks": {"status": "blocked", "api_limit": "too many", "blocked": 0}, "smell_size": 1},
        {"name": "d", "operations": [1], "benefit": 0.9, "score": 0.5,
         "checks": {"status": "blocked", "lesson": "broke the tests"}, "smell_size": 1},
    ]
    assert blocking(plans[2]) == {"api_limit"} and blocking(plans[3]) == {"lesson"}

    def judge(e, r):
        return acceptable(e, r, lambda _: 0.05, 0.25)
    assert not any(judge(p, set()) for p in plans)
    sets, best = minimal_relaxations(plans, judge)
    assert set(sets) == {frozenset({"min_benefit"}), frozenset({"side_effects"}), frozenset({"api_limit"})}
    assert best[frozenset({"api_limit"})]["name"] == "c"            # a lesson is never relaxed (d stays out)
    assert "public API" in describe(frozenset({"api_limit"}), plans[2])


def test_groups_that_share_elements_are_planned_together():
    from dsarp.plan.run import Planner
    pl = Planner.__new__(Planner)
    pl.joint, pl.backend, pl.time_limit, pl.pareto_evals, pl.max_api_breaks, pl.min_benefit = \
        "auto", "highs", 5.0, 40, None, 0.05
    pl.rf = type("RF", (), {"coverage": {}})()
    pl.lessons = type("L", (), {"calibration": staticmethod(lambda t: (0.5, 0))})()
    pl._op_cost = lambda o: 1.0
    pl._ctx = {"G1": ("scattered_functionality", ["p"], "", None), "G2": ("scattered_functionality", ["p"], "", None),
               "G3": ("scattered_functionality", ["z"], "", None)}

    def fake(plan, kind, core, central, ctx):
        names = {o["class"].split(".")[-1] for o in plan.operations}
        b = 0.3 if "A" in names else 0.0
        new = 1 if "X" in names else 0
        return {"name": plan.name, "operations": plan.operations, "benefit": b, "score": b - 0.25 * new - 0.01,
                "new_smells": float(new), "new_smell_count": new, "smell_size": 1, "checks": {"status": "ok"}}
    pl._evaluate = fake
    X = _step("X")
    groups = [{"group_id": g, "type": "scattered_functionality", "rank": i, "core": core, "recommended": None,
               "plans": [{"name": "most_removed", "operations": [A, X], "benefit": 0.3, "score": -0.2}]}
              for i, (g, core) in enumerate((("G1", ["p"]), ("G2", ["p"]), ("G3", ["z"])))]
    pl._joint(groups)
    g1, g2, g3 = groups
    assert g1["recommended"] and g1["recommended"].startswith("joint_") and g2["recommended"].startswith("joint_")
    rec = next(p for p in g1["plans"] if p["name"] == g1["recommended"])
    assert rec["joint_with"] == ["G2"] and [o["class"] for o in rec["operations"]] == ["p.A"]
    assert g3["recommended"] is None and "joint" not in g3                 # shares nothing with the others


def _fake_repo():
    from types import SimpleNamespace
    pkg = {"a.A1": "a", "a.A2": "a", "a.B1": "a", "b.B2": "b", "b.B3": "b", "b.X": "b"}
    E = lambda w: SimpleNamespace(weight=w)                                     # noqa: E731
    edges = {("a.B1", "b.B2"): E(9), ("b.B2", "a.B1"): E(9), ("a.B1", "b.B3"): E(8), ("b.B3", "b.B2"): E(9),
             ("a.A1", "a.A2"): E(9), ("a.A2", "a.A1"): E(9), ("b.X", "a.A1"): E(1)}
    pc = {}
    for c, p in pkg.items():
        pc.setdefault(p, set()).add(c)
    return SimpleNamespace(
        package=pkg, pkg_classes=pc, edges=edges, cochange={}, file={c: c + ".java" for c in pkg},
        module={c: "m" for c in pkg}, pkg_modules={"a": {"m"}, "b": {"m"}},
        simple_names={p: {c.rsplit(".", 1)[1] for c in cs} for p, cs in pc.items()},
        fixed=lambda c: "frozen" if c == "b.B2" else None, affinity=lambda c, p: 0.5)


def test_community_detection_moves_a_class_to_its_cluster():
    from types import SimpleNamespace

    from dsarp.plan.proposers import community_moves
    xf = SimpleNamespace(tests_of=lambda c: [], type_pkg={})
    moves = community_moves(_fake_repo(), xf, ["a", "b"])
    assert {(m["class"], m["to_package"]) for m in moves} == {("a.B1", "b"), ("b.X", "a")}  # B1 with B2, B3; X with A1
    assert all(m["class"] != "b.B2" for m in moves)                             # anchors never move


def test_beam_search_and_lns_find_better_clean_plans():
    from dsarp.plan.proposers import beam_search, lns_improve
    C2 = {**_step("C"), "to_package": "z"}

    def ev(ops):
        names = [o["class"].split(".")[-1] + o["to_package"] for o in ops]
        b = 0.3 * ("Aq" in names) + 0.2 * ("Cq" in names) + 0.35 * ("Cz" in names)
        new = 1 if "Bq" in names else 0
        return {"benefit": b, "score": b - 0.3 * new - 0.02 * len(ops), "new_smell_count": new,
                "checks": {"status": "ok"}}
    ok = lambda e: e["score"] > 0 and not e["new_smell_count"]                  # noqa: E731
    best = beam_search([A, B, C, C2], ev, width=2, depth=3, max_evaluations=40, acceptable=ok)
    assert sorted(o["class"] + o["to_package"] for o in best) == ["p.Aq", "p.Cz"]

    def master(fixed, free):                     # best clean step per element
        from dsarp.plan.pareto import conflict_key
        best = {}
        for o in free:
            k = conflict_key(o)
            if ev([o])["new_smell_count"] == 0 and ev([o])["benefit"] > ev([best[k]])["benefit"] if k in best else \
                    ev([o])["new_smell_count"] == 0 and ev([o])["benefit"] > 0:
                best[k] = o
        return list(best.values())
    better = lns_improve([A, C], [A, B, C, C2], ev, master, acceptable=ok)
    assert better is not None and ev(better)["score"] > ev([A, C])["score"]
