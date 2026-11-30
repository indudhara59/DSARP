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
