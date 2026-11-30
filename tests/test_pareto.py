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
