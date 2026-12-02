"""Detector smells checked one by one on the compiled code, and the control run for failing tests."""

import networkx as nx
import pytest

from dsarp.plan import extra as ex
from dsarp.verify import instances as inst
from dsarp.verify.build import BuildResult


def code(edges, cls_edges=()):
    g = nx.DiGraph()
    g.add_edges_from(edges)
    c = nx.DiGraph()
    c.add_edges_from(cls_edges)
    snap = ex.Snapshot({}, {}, set(), set(), set(), set(), {}, {})
    return inst.Code(g, c, snap)


def cyc(sid, members, level="package", group="G"):
    return inst.Instance(sid, "arcan", "cyclic_dependency", level, members, "", group)


def test_cycles_are_checked_one_by_one():
    before = code([("a", "b"), ("b", "c"), ("c", "a"), ("b", "a"), ("d", "e"), ("e", "d"), ("x", "y")])
    smells = [cyc("abc", ["a", "b", "c"]), cyc("ab", ["a", "b"]), cyc("de", ["d", "e"], group="H"),
              cyc("xy", ["x", "y"], group="H")]
    rules = inst.reproduce(before, smells)
    assert rules == {"abc": "", "ab": "", "de": "", "xy": None}          # x -> y only: not reproduced
    # cutting c -> a breaks the reported 3-cycle; a <-> b is still a (smaller) cycle among its elements
    after = code([("a", "b"), ("b", "c"), ("b", "a"), ("e", "d")])
    rows = {r["smell_id"]: r for r in inst.check(before, after, smells, rules)}
    assert rows["abc"]["status"] == "smaller" and rows["abc"]["cycle_after"] == 2
    assert rows["ab"]["status"] == "present"
    assert rows["de"]["status"] == "removed"                              # d -> e is gone
    assert rows["xy"]["status"] == "not reproduced"
    s = inst.summarise(list(rows.values()), {"H"})
    assert s["all"]["checked"] == 3 and s["all"]["removed"] == 1 and s["all"]["smaller"] == 1
    assert s["in_group"] == {**s["in_group"], "checked": 1, "removed": 1}
    assert s["removed_ids"] == ["de"] and s["smaller_ids"] == ["abc"]
    assert inst.describe(s["all"]) == "1 of 3 detector smells removed, 1 more broken into a smaller cycle"


def test_class_cycles_follow_moved_classes_and_vanished_packages_count_as_removed():
    before = code([("p", "q"), ("q", "p")], [("p.A", "q.B"), ("q.B", "p.A")])
    smells = [cyc("cls", ["p.A", "q.B"], level="class"), cyc("pkg", ["p", "q"])]
    rules = inst.reproduce(before, smells)
    # q.B moved to p (renamed p.B): the class cycle is still there; package q no longer exists
    after = code([], [("p.A", "p.B"), ("p.B", "p.A")])
    rows = {r["smell_id"]: r["status"] for r in inst.check(before, after, smells, rules, {"q.B": "p.B"})}
    assert rows == {"cls": "present", "pkg": "removed"}


def test_a_cycle_only_through_test_code_is_checked_with_the_test_code():
    prod = [("a", "b")]
    before = code(prod)
    before.pkg_all = nx.DiGraph(prod + [("b", "a")])                  # a test class in b uses a
    before.cls_all = nx.DiGraph()
    sm = [cyc("t", ["a", "b"])]
    rules = inst.reproduce(before, sm)
    assert rules == {"t": "with tests"}
    after = code(prod)
    after.pkg_all, after.cls_all = nx.DiGraph(prod), nx.DiGraph()
    rows = inst.check(before, after, sm, rules)
    assert rows[0]["status"] == "removed" and rows[0]["through_tests"]
    assert inst.summarise(rows)["all"]["through_tests"] == 1


def test_unstable_dependency_uses_the_rule_it_is_reproduced_with():
    # s (stable, many users) depends on u (unstable): unstable dependency of s
    edges = [("u1", "s"), ("u2", "s"), ("u3", "s"), ("s", "u"), ("u", "z1"), ("u", "z2")]
    before = code(edges)
    sm = [inst.Instance("ud", "arcan", "unstable_dependency", "package", ["s", "u"], "s", "U")]
    rules = inst.reproduce(before, sm)
    assert rules["ud"]
    after = code([e for e in edges if e != ("s", "u")] + [("s", "z1")])
    assert inst.check(before, after, sm, rules)[0]["status"] == "removed"


def test_group_measured_kinds_take_the_group_result():
    before = after = code([])
    sm = [inst.Instance("sf", "designite", "scattered_functionality", "package", ["a", "b"], "", "S")]
    assert inst.check(before, after, sm, {})[0]["status"] == "not checked"
    assert inst.check(before, after, sm, {}, groups_removed={"S": True})[0]["status"] == "removed"


@pytest.mark.skipif(not __import__("shutil").which("javac"), reason="needs a JDK (javac)")
def test_failures_that_also_happen_on_the_unchanged_code_do_not_count(project):
    from tests.test_verify_evaluate import PROJECT
    from dsarp.verify.run import Verifier
    v = Verifier(project, PROJECT, log=lambda *_: None)
    mods, tests = ["core"], ["p.ATest", "q.BTest"]
    ctrl = BuildResult("maven", False, [], 1.0, compiled=True, tests_run=10, failing=["p.ATest#m"])
    v._base_builds[("control", tuple(mods), tuple(tests))] = ctrl
    after = BuildResult("maven", False, [], 1.0, compiled=True, tests_run=10, failing=["r.ATest#m", "q.BTest#n"])
    cmpb = {"status": "breaks tests", "new_failures": ["q.BTest#n", "r.ATest#m"], "reason": "x"}
    # p.ATest was moved to r.ATest by the plan: its failure maps back and also happens on the unchanged code
    out = v._control("G", mods, tests, cmpb, after, {"p.ATest": "r.ATest"})
    assert out["new_failures"] == ["q.BTest#n"] and out["control"]["also_fail_unchanged"] == ["r.ATest#m"]
    assert out["status"] == "breaks tests" and "control run" in out["reason"]
    cmpb2 = {"status": "breaks tests", "new_failures": ["r.ATest#m"], "reason": "x"}
    out2 = v._control("G", mods, tests, cmpb2, after, {"p.ATest": "r.ATest"})
    assert out2["status"] == "builds and tests pass" and out2["new_failures"] == []


@pytest.mark.skipif(not __import__("shutil").which("javac"), reason="needs a JDK (javac)")
def test_cycle_breaker_plans_remove_the_detector_cycle(project):
    import pandas as pd
    from dsarp.plan.run import Planner
    p = Planner(project / "model", project / "triage", log=lambda *_: None, search="never")
    b = p.breaker()
    assert b is not None and len(b.instances) == 1
    gid = b.instances[0].group_id
    assert b.rules[b.instances[0].smell_id] == ""                 # found on the production code
    row = p.groups[p.groups["group_id"] == gid].iloc[0]
    out = p.plan_group(row)
    assert out["breaker"]["targets"] == 1 and out["breaker"]["clean_cuts"] >= 1
    # the breaker's plans that equal another planner's plan are not listed twice
    plans, info = b.plan(gid, lambda ops: p._evaluate(p._plan_of(gid, "break", ops), "cyclic_dependency",
                                                      out["core"], "", None), None)
    assert plans and plans[0][0] == "break_max" and plans[0][2]["detector"]["removed"] == 1
    assert not plans[0][2].get("new_smell_count")
    # every plan of the group says how many detector smells it removes; the recommended one removes it
    rec = next(x for x in out["plans"] if x["name"] == out["recommended"])
    assert rec["detector"]["removed"] == 1
    # the planner's order puts cycle groups with the most detector smells first
    assert p.select(5).iloc[0]["type"] == "cyclic_dependency"
    assert Planner(project / "model", project / "triage", log=lambda *_: None, breaker="never").breaker() is None


def test_test_failures_learnt_before_control_runs_are_not_trusted(tmp_path):
    import json
    from dsarp.lessons import Lessons
    (tmp_path / "lessons.json").write_text(json.dumps({
        "banned": {"move_class:a.X->b": {"reason": "breaks tests", "source": "tests"},
                   "move_class:a.Y->b": {"reason": "breaks tests", "source": "tests", "control": True},
                   "move_class:a.Z->b": {"reason": "compile errors", "source": "compile"}},
        "banned_sets": [{"steps": ["s1", "s2"], "reason": "breaks tests", "source": "tests"}], "risky": {}, "log": []}))
    les = Lessons(tmp_path)
    assert set(les.data["banned"]) == {"move_class:a.Y->b", "move_class:a.Z->b"} and les.data["banned_sets"] == []
    les.learn({"group_id": "G", "status": "breaks tests", "build": {"reason": "x", "control": {"tests_run": 3}}},
              [{"op": "move_class", "class": "a.W", "to_package": "b"}], [])
    assert les.data["banned"]["move_class:a.W->b"]["control"] is True


def test_verify_tries_the_plans_that_remove_the_most_detector_smells_first():
    from dsarp.verify.run import _acceptable
    breaker = {"operations": [{}], "score": -0.01, "benefit": 0.01, "detector": {"removed": 3}, "checks": {}}
    assert _acceptable(breaker)
    assert not _acceptable({**breaker, "new_smell_count": 1})
    assert not _acceptable({**breaker, "detector": {"removed": 0}})


def test_maven_config_comments_are_removed_while_maven_runs(tmp_path):
    from dsarp.verify import build as bld
    (tmp_path / ".mvn").mkdir()
    cfg = tmp_path / ".mvn" / "maven.config"
    original = "# fix for nlp module\n-Xss4m\n\n-Dfoo=bar\n"
    cfg.write_text(original)
    ok, out, _ = bld._run(["cat", ".mvn/maven.config"], tmp_path, 30)
    assert ok and out == "-Xss4m\n-Dfoo=bar\n"
    assert cfg.read_text() == original                 # restored: never part of a patch


def test_assembly_runs_when_a_module_needs_an_archive_another_module_assembles(tmp_path):
    from dsarp.verify import build as bld
    pom = "<project><artifactId>{a}</artifactId>{deps}</project>"
    (tmp_path / "pom.xml").write_text(pom.format(a="root", deps="<modules><module>fs</module><module>fork</module>"
                                                                 "</modules>"))
    for d, deps in (("fs", ""), ("fork", "<dependencies><dependency><artifactId>fs</artifactId><type>zip</type>"
                                         "</dependency></dependencies>")):
        (tmp_path / d).mkdir()
        (tmp_path / d / "pom.xml").write_text(pom.format(a=d, deps=deps))
    assert bld.uses_assembled_archives(tmp_path)
    assert "-Dassembly.skipAssembly=true" not in bld.skip_checks(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "pom.xml").write_text(pom.format(a="x", deps="<dependencies><dependency><artifactId>junit</artifactId>"
                                                         "<type>zip</type></dependency></dependencies>"))
    assert "-Dassembly.skipAssembly=true" in bld.skip_checks(other)        # an outside archive: skip as before


def test_prepare_runs_one_small_test_per_module_and_fetches_test_providers(tmp_path, monkeypatch):
    from dsarp.verify import build as bld
    t = tmp_path / "core" / "src" / "test" / "java" / "a"
    t.mkdir(parents=True)
    (t / "BigTest.java").write_text("class BigTest { @Test void a() {} " + "// x\n" * 50 + "}")
    (t / "SmallTest.java").write_text("class SmallTest { @Test void a() {} }")
    (t / "AbstractBaseTest.java").write_text("abstract class AbstractBaseTest { @Test void a() {} }")
    (t / "Helper.java").write_text("class Helper {}")
    (tmp_path / "core" / "pom.xml").write_text("<project/>")
    assert bld.sample_tests(tmp_path) == ["SmallTest"]
    m2 = tmp_path / "m2"
    for d in ("org/apache/maven/plugins/maven-surefire-plugin/3.5.4", "org/junit/platform/junit-platform-commons/1.11.0",
              "org/apache/maven/plugins/maven-failsafe-plugin/3.2.5"):
        (m2 / d).mkdir(parents=True)
        (m2 / d / "x.jar").write_text("")
    monkeypatch.setenv("DSARP_MAVEN_REPO", str(m2))
    arts = {c[-2].split("=", 1)[1] for c in bld.provider_fetch_commands(tmp_path)}
    assert "org.apache.maven.surefire:surefire-junit-platform:3.5.4" in arts
    assert "org.apache.maven.surefire:surefire-junit4:3.2.5" in arts
    assert "org.junit.platform:junit-platform-launcher:1.11.0" in arts
    assert all("-N" in c and "-o" not in c for c in bld.provider_fetch_commands(tmp_path))


def test_build_errors_are_kept_compiler_messages_first():
    from dsarp.verify import build as bld
    log = ("[INFO] x\n[ERROR] Failed to execute goal org.apache.maven.plugins:maven-compiler-plugin:3.13.0:compile\n"
           "[ERROR] /w/core/src/main/java/a/B.java:[12,8] package a.c does not exist\n[ERROR] \n"
           "[ERROR] -> [Help 1]\n[ERROR] Re-run Maven using the -X switch\n")
    e = bld.error_lines(log)
    assert e[0].endswith("B.java:[12,8] package a.c does not exist") and len(e) == 2
    # Maven's own failure line keeps its text (it ends in "-> [Help 1]"); the help footer goes
    e2 = bld.error_lines("[ERROR] Failed to execute goal de.thetaphi:forbiddenapis:3.8:check (default) on project "
                         "tika-core: Check for forbidden API calls failed -> [Help 1]\n[ERROR] \n[ERROR] After "
                         "correcting the problems, you can resume the build with the command\n"
                         "[ERROR]   mvn <args> -rf :tika-core\n")
    assert e2 == ["[ERROR] Failed to execute goal de.thetaphi:forbiddenapis:3.8:check (default) on project "
                  "tika-core: Check for forbidden API calls failed"]
    after = bld.BuildResult("maven", False, [], 1.0, compiled=False, error="compilation failed", errors=e)
    base = bld.BuildResult("maven", True, [], 1.0, compiled=True)
    r = bld.compare(base, after)
    assert r["status"] == "breaks the build" and "package a.c does not exist" in r["reason"]


def test_verify_drops_the_step_that_creates_a_new_smell():
    from types import SimpleNamespace
    from dsarp.verify.run import Verifier
    ops = [{"op": "move_class", "class": f"a.C{i}"} for i in range(3)]

    def attempt(ws, o, c, out):
        return True, SimpleNamespace(ops=o), None, None

    def measure(group, res, comp, o):
        names = {x["class"] for x in o}
        bad = "a.C1" in names                                # step 2 creates the new smell
        return {"new_smells_count": int(bad), "target_before": {"n": 5}, "target_after": {"n": 5 - len(o)}}
    v = SimpleNamespace(_attempt=attempt, measure=measure, log=lambda *_: None)
    compiles = {"n": 0}
    from pathlib import Path
    j = Verifier._smell_culprit(v, None, {"group_id": "G"}, ops, [{}] * 3, [0, 1, 2], Path("/tmp"), compiles)
    assert j == 1 and compiles["n"] == 2                    # tried step 3 (still bad), then step 2 (clean)


def test_a_partial_build_includes_the_modules_whose_archive_another_module_copies(tmp_path):
    from dsarp.verify import build as bld
    pom = "<project><artifactId>{a}</artifactId>{x}</project>"
    (tmp_path / "pom.xml").write_text(pom.format(a="root", x="<modules><module>fs</module><module>server</module>"
                                                            "</modules>"))
    for d, x in (("fs", ""), ("server", "<build><plugins><plugin><artifactId>maven-dependency-plugin</artifactId>"
                                        "<configuration><artifactItems><artifactItem><artifactId>fs</artifactId>"
                                        "<type>zip</type></artifactItem></artifactItems></configuration></plugin>"
                                        "</plugins></build>")):
        (tmp_path / d).mkdir()
        (tmp_path / d / "pom.xml").write_text(pom.format(a=d, x=x))
    assert bld.archive_modules(tmp_path) == {"fs"}
    assert "-Dassembly.skipAssembly=true" not in bld.skip_checks(tmp_path)
    (tmp_path / "mvnw").write_text("#!/bin/sh\necho \"$@\" > args.txt\n")
    (tmp_path / "mvnw").chmod(0o755)
    bld.build(tmp_path, ["server"], [], "maven", offline=True)
    args = (tmp_path / "args.txt").read_text().split()
    assert args[args.index("-pl") + 1] == "fs,server" and "-am" in args


def test_dependency_cutter_counts_how_many_dependencies_must_go():
    import networkx as nx
    from dsarp import detect as det
    from dsarp.plan.cutter import Cutter
    # c is stable (3 users); it depends on u1, u2 (less stable: they depend on others) and on s (more stable)
    g = nx.DiGraph([("x1", "c"), ("x2", "c"), ("x3", "c"), ("c", "u1"), ("c", "u2"), ("c", "s"),
                    ("u1", "z"), ("u2", "z"), ("u1", "s"), ("u2", "s"), ("x1", "s"), ("x2", "s"), ("x3", "s"), ("z", "s")])
    designite = Cutter._unstable(g, "c", det.DESIGNITE_LIKE, "package", False)
    assert [(sorted(e[3] for e in edges), k) for edges, k, _ in designite] == [(["u1", "u2"], 2)]   # all bad ones
    arcan = Cutter._unstable(g, "c", det.ARCAN_LIKE, "package", False)                              # 30 %
    # 2 of 3 bad (67 %): one cut leaves 1 of 2 (50 %), two cuts leave 0 of 1: below 30 % only after two
    assert arcan[0][1] == 2
    calibrated = Cutter._unstable(g, "c", det.ARCAN_CALIBRATED, "package", False)                   # 50 %
    assert calibrated[0][1] == 2                                                                    # 1 of 2 is 50 %


def test_hub_alternatives_cut_incoming_or_outgoing_dependencies(monkeypatch):
    import networkx as nx
    import pandas as pd
    from dsarp.plan.cutter import Cutter
    from dsarp.verify import instances as inst
    g = nx.DiGraph([(f"i{k}", "h") for k in range(6)] + [("h", f"o{k}") for k in range(5)])
    hubs = pd.DataFrame({"fan_in": [6], "fan_out": [5], "in_threshold": [2.0], "out_threshold": [2.0], "hub": [True]},
                        index=["h"])
    c = Cutter.__new__(Cutter)
    c.base = type("B", (), {"hubs": lambda self, lv, rule: hubs})()
    alts = Cutter._hub(c, g, "h", "arcan", "package", False)
    # unbalanced (|in - out| >= 25 % of all) after cutting 3 incoming (3 vs 5) or 2 outgoing (6 vs 3): fewer
    # than cutting down to the thresholds (4 incoming, 3 outgoing)
    assert [(len(e), k) for e, k, _ in alts] == [(6, 3), (5, 2)]
