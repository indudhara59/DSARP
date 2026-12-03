"""Tier B guided refactorings (Extract Class, Introduce Facade), tier C advice and the tier of every group."""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from dsarp.plan import guided as gd
from dsarp.plan.facts import RepoFacts
from dsarp.program import ProgramModel

needs_jdk = pytest.mark.skipif(not shutil.which("javac"), reason="needs a JDK (javac)")


def _java(root: Path, pkg: str, name: str, body: str) -> None:
    d = root / "src/main/java" / pkg.replace(".", "/")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.java").write_text(f"package {pkg};\npublic class {name} {{\n{body}\n}}\n")


def make_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pom.xml").write_text("<project><modelVersion>4.0.0</modelVersion><groupId>g</groupId>"
                                  "<artifactId>guided</artifactId><version>1</version></project>")
    # a hub class: a counter part used by eight clients, a reporting part that uses eight helpers
    calls = " + ".join(f"com.h.x.X{i}.v()" for i in range(1, 9))
    _java(root, "com.h", "Hub",
          "    private int count;\n    private StringBuilder log = new StringBuilder();\n"
          "    public void inc() { count++; }\n    public int get() { return count; }\n"
          f"    public int report() {{ log.append('r'); return helper(); }}\n"
          f"    private int helper() {{ log.append('h'); return {calls}; }}")
    for i in range(1, 9):
        _java(root, "com.h.x", f"X{i}", "    public static int v() { return 1; }")
        _java(root, "com.h.c", f"C{i}", "    public int f(com.h.Hub h) { h.inc(); return h.get(); }")
    _java(root, "com.h.d", "D1", "    public int f(com.h.Hub h) { return h.report(); }")
    # scattered functionality: static uses of two concern packages from two methods of com.h.a
    _java(root, "com.h.p", "Tax", "    public static int rate() { return 19; }")
    _java(root, "com.h.q", "Fee", "    public static int fee() { return 2; }")
    _java(root, "com.h.a", "Report",
          "    public int total() { return com.h.p.Tax.rate() + com.h.q.Fee.fee(); }\n"
          "    public int net() { return com.h.p.Tax.rate() - com.h.q.Fee.fee(); }")


@pytest.fixture(scope="module")
def rf(tmp_path_factory):
    if not shutil.which("javac"):
        pytest.skip("needs a JDK (javac)")
    from dsarp.config import parse_config
    from dsarp.program import build_model
    base = tmp_path_factory.mktemp("guided")
    repo, res = base / "repo", base / "results"
    make_repo(repo)
    cfg = parse_config({"name": "guided", "repo_url": "x", "build": "maven",
                        "detectors": [{"tool": "designite", "path": "x"}]}, Path("."))
    build_model(cfg, repo, res / "model", history_commits=0)
    return RepoFacts.build(ProgramModel(res / "model"))


@needs_jdk
def test_extract_class_removes_the_hub(rf):
    p = gd.extract_class(rf, "com.h.Hub")
    assert p is not None and p["tier"] == "B" and p["guided"]
    op = p["operations"][0]
    assert op["op"] == "extract_class" and op["from_class"] == "com.h.Hub"
    names = {m.split("#", 1)[1].split("(")[0] for m in op["methods"] + op["fields"]}
    assert names == {"report", "helper", "log"}                   # the reporting part, with its field
    assert op["callers"] == ["com.h.d.D1"]
    sim = p["simulation"]
    assert sim["target_before"]["fan_out"] == 8 and sim["target_after"]["fan_out"] == 0
    assert sim["target_removed"] and not sim["new_smells"]
    assert any("Create class" in s for s in p["manual_steps"])


@needs_jdk
def test_extract_class_is_none_for_a_class_that_is_no_hub(rf):
    assert gd.extract_class(rf, "com.h.x.X1") is None


@needs_jdk
def test_facade_delegates_the_static_uses(rf):
    from dsarp.plan.extra import extra, scattered_methods
    methods, classes = scattered_methods(extra(rf), {"com.h.a"}, {"com.h.p", "com.h.q"})
    p = gd.facade(rf, methods, classes)
    assert p is not None and p["refactoring"] == "Introduce Facade"
    op = p["operations"][0]
    assert op["package"] in ("com.h.p", "com.h.q") and op["facade"].endswith("Facade")
    assert len(op["callers"]) == 2 and len(op["delegates_for"]) == 1
    assert p["simulation"]["target_before"]["methods"] == 2 and p["simulation"]["target_after"]["methods"] == 0
    assert p["simulation"]["target_removed"]


def test_tiers_and_advice_without_facts():
    out = {"group_id": "g", "type": "hub_like_dependency", "level": "package", "central": "com.x",
           "core": ["com.x"], "plans": [], "recommended": None,
           "no_plan_reason": "every candidate creates new cycles", "model": {"fan_in": 40, "fan_out": 30}}
    gd.guide(None, out, "hub_like_dependency")
    assert out["tier"] == "C" and out["advice"]["title"] == "Split the hub's responsibilities"
    assert "com.x" in out["advice"]["text"] and "fan in 40" in out["advice"]["facts"]
    gone = {"group_id": "h", "type": "god_component", "level": "package", "central": "com.y", "plans": [],
            "recommended": None, "skipped": "com.y has 12 types at this commit (a god component needs more than 30)"}
    gd.guide(None, gone, "god_component")
    assert gone["tier"] == "-" and "advice" not in gone
    rec = {"group_id": "i", "type": "cyclic_dependency", "level": "package", "recommended": "most_removed",
           "plans": [{"name": "most_removed", "simulation": {"target_removed": True}}]}
    gd.guide(None, rec, "cyclic_dependency")
    assert rec["tier"] == "A" and "guided" not in rec and "advice" not in rec


def test_verification_never_takes_guided_or_conditional_plans():
    from dsarp.verify.run import _acceptable
    base = {"operations": [{"op": "move_class"}], "benefit": 1.0, "score": 0.5, "checks": {"status": "ok"}}
    assert _acceptable(base)
    assert not _acceptable({**base, "guided": True})
    assert not _acceptable({**base, "conditional": True})


def test_report_lists_guided_plans_and_advice():
    from dsarp.report import guided_section
    html = guided_section([{"group_id": "g", "type": "scattered_functionality", "level": "package", "tier": "B",
                            "guided": [{"name": "guided_facade", "refactoring": "Introduce Facade",
                                        "effect": "scattering methods 5 → 1", "manual_steps": ["Create class X."]}]},
                           {"group_id": "h", "type": "god_component", "level": "package", "tier": "C",
                            "advice": {"title": "Split the package by feature", "text": "Split it.",
                                       "elements": ["com.y"], "facts": [], "why_not_automatic": "why"}}])
    assert "Introduce Facade" in html and "Create class X." in html and "Split the package by feature" in html
    assert guided_section([]) == ""


def test_build_includes_the_modules_of_the_selected_tests():
    from types import SimpleNamespace
    from dsarp.verify.run import Verifier
    v = Verifier.__new__(Verifier)
    v.rw = SimpleNamespace(type_file={"a.Core": "core/src/main/java/a/Core.java",
                                      "it.CoreIT": "itests/src/test/java/it/CoreIT.java"})
    v.file_module = {"core/src/main/java/a/Core.java": "core", "itests/src/test/java/it/CoreIT.java": "itests"}
    v._destination_modules = lambda ops: set()
    assert v._build_modules({"a.Core"}, [], ["it.CoreIT"]) == ["core", "itests"]


def test_web_verify_can_redo_chosen_groups_only():
    from dsarp.web.stages import BY_ID, StageError, option_args
    st = BY_ID["verify"]
    args = option_args(st, {"only": "G-pac-8ad8143b, F-pac-e721a6c6"})
    assert args[:4] == ["--group", "G-pac-8ad8143b", "--group", "F-pac-e721a6c6"]
    with pytest.raises(StageError):
        option_args(st, {"only": "G-pac-8ad8143b; rm -rf /"})
