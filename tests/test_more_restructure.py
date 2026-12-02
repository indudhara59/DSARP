"""The plans added on top of the unit-based restructuring: the clustering split of a god component and
Move Method for scattered functionality, from planning to verification on the compiled code."""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from dsarp.plan.facts import RepoFacts
from dsarp.plan.run import Planner, kind_of
from dsarp.program import ProgramModel

needs_jdk = pytest.mark.skipif(not shutil.which("javac"), reason="needs a JDK (javac)")


def _java(root: Path, pkg: str, name: str, body: str, imports: str = "") -> None:
    d = root / "src/main/java" / pkg.replace(".", "/")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.java").write_text(f"package {pkg};\n{imports}\npublic class {name} {{\n{body}\n}}\n")


def make_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pom.xml").write_text("<project><modelVersion>4.0.0</modelVersion><groupId>s</groupId>"
                                  "<artifactId>more</artifactId><version>1</version></project>")
    # god component: two chains of related classes, glued into one related set by a single field;
    # the unit-based split cannot move a set of 34 classes, the clustering split cuts the weak link
    for prefix in ("Order", "Invoice"):
        for i in range(1, 18):
            nxt = f"    private {prefix}{i + 1} next;" if i < 17 else ""
            if prefix == "Order" and i == 17:
                nxt = "    private Invoice1 invoice;"
            _java(root, "com.more.big", f"{prefix}{i}", nxt + f"\n    public int id() {{ return {i}; }}")
    # scattered functionality: two static helpers of com.more.a use the concern spread over p and q;
    # moving one of them into a concern class leaves one scattering method in com.more.a
    _java(root, "com.more.p", "Tax", "    public static int rate() { return 19; }")
    _java(root, "com.more.q", "Fee", "    public static int fee() { return 2; }")
    _java(root, "com.more.a", "Report",
          "    public static int total() { return com.more.p.Tax.rate() + com.more.q.Fee.fee(); }\n"
          "    public static int net() { return com.more.p.Tax.rate() - com.more.q.Fee.fee(); }")
    _java(root, "com.more.a", "Use", "    public int all() { return Report.total() + Report.net(); }")


SMELLS = [
    {"smell_id": "d:1", "type": "god_component", "level": "package", "members": ["com.more.big"],
     "central": "com.more.big"},
    {"smell_id": "d:2", "type": "scattered_functionality", "level": "package", "members": ["com.more.p", "com.more.q"],
     "central": "", "attributes": {"reported_by": ["com.more.a"]}},
]


@pytest.fixture(scope="module")
def more(tmp_path_factory):
    if not shutil.which("javac"):
        pytest.skip("needs a JDK (javac)")
    from dsarp.config import parse_config
    from dsarp.program import build_model
    from dsarp.triage import triage
    base = tmp_path_factory.mktemp("more")
    repo, res = base / "repo", base / "results"
    make_repo(repo)
    cfg = parse_config({"name": "more", "repo_url": "x", "build": "maven",
                        "detectors": [{"tool": "designite", "path": "x"}]}, Path("."))
    build_model(cfg, repo, res / "model", history_commits=0)
    rows = [{"tool": "designite", "severity": 5.0, "matched_with": "", "confirmed_by": "", "external_members": 0,
             "generated_only": False, "size": len(s["members"]), **s, "members": json.dumps(s["members"]),
             "attributes": json.dumps(s.get("attributes", {}))} for s in SMELLS]
    pd.DataFrame(rows).to_csv(res / "smells.csv", index=False)
    triage(res, res / "model", res / "triage", repo="more")
    return repo, res


def _plan(res, kind):
    p = Planner(res / "model", res / "triage", backend="highs", time_limit=20, max_api_breaks=None, log=lambda *_: None)
    row = next(r for _, r in p.groups.iterrows() if kind_of(r["type"], r["level"]) == kind)
    return p, row, p.plan_group(row)


def _removed(plan):
    return bool((plan.get("simulation") or {}).get("target_removed"))


# ---------------------------------------------------------------------- clustering split

@needs_jdk
def test_atoms_and_clusters_separate_the_two_chains(more):
    from dsarp.plan import cluster_split as cs
    _, res = more
    rf = RepoFacts.build(ProgramModel(res / "model"))
    ats, n = cs.atoms(rf, "com.more.big")
    assert n == 34 and len(ats) == 34 and all(a["prod"] and a["size"] == 1 for a in ats)
    g, _ = cs.atom_graph(rf, ats)
    cls = cs.clusters(g, ats)
    assert all(sum(ats[i]["size"] for i in c) <= cs.CLUSTER_CAP for c in cls)
    for c in cls:                       # no cluster mixes the chains except around the one link
        names = {ats[i]["class"].rsplit(".", 1)[1].rstrip("0123456789") for i in c}
        assert len(names) == 1 or {ats[i]["class"].rsplit(".", 1)[1] for i in c} & {"Order17", "Invoice1"}


@needs_jdk
def test_clustering_split_removes_the_god_component_the_unit_split_cannot(more):
    _, res = more
    _, _, out = _plan(res, "god_component")
    units = [x for x in out["plans"] if x.get("operations") and not x["name"].startswith("cluster")]
    clusters = [x for x in out["plans"] if x["name"].startswith("cluster")]
    assert not any(_removed(x) for x in units)                    # one related set of 34 classes
    best = max((x for x in clusters if _removed(x)), key=lambda x: x["score"])
    assert best["simulation"]["target_after"]["classes"] <= 30
    assert not [s for s in best["simulation"]["new_smells"] if s["type"] == "cyclic_dependency"]
    assert all(o.get("new_package") for o in best["operations"])
    assert out["recommended"].startswith("cluster")
    assert out["model"]["clustering"]["clusters"] >= 3


@needs_jdk
def test_cycle_packages_and_open_variant_names(more):
    from dsarp.plan import cluster_split as cs
    _, res = more
    rf = RepoFacts.build(ProgramModel(res / "model"))
    assert cs.cycle_packages(rf, "com.more.big") == set()
    plans, info = cs.cluster_split(rf, "g", "com.more.big", 20, "highs")
    assert info["package_cycle"] == 0 and plans and plans[0].name.startswith("cluster_")
    assert not any("open" in p.name for p in plans)                # a split without cycles exists


# ---------------------------------------------------------------------- Move Method

@needs_jdk
def test_move_method_plan_moves_one_scattering_method_into_a_concern_class(more):
    _, res = more
    _, _, out = _plan(res, "scattered_functionality")
    mm = next(x for x in out["plans"] if x["name"] == "move_methods")
    assert len(mm["operations"]) == 1
    op = mm["operations"][0]
    assert op["op"] == "move_member" and op["from_class"] == "com.more.a.Report"
    assert op["to_class"] in ("com.more.p.Tax", "com.more.q.Fee")
    assert _removed(mm) and not mm["simulation"]["new_smells"]
    assert out["model"]["move_method"] == {"scattering_methods": 2, "to_fix": 1, "movable": 2}


@needs_jdk
def test_move_method_plan_compiles_and_removes_the_smell(more):
    from dsarp.verify.run import Verifier
    repo, res = more
    _, _, out = _plan(res, "scattered_functionality")
    mm = next(x for x in out["plans"] if x["name"] == "move_methods")
    r = Verifier(res, repo, log=lambda *_: None).verify_plan(out, mm)
    assert r["compiles"] and r["kept"] == r["operations"], r.get("new_errors_codes")
    assert r["target_removed"] and r["prediction_matches"], (r["target_after"], r["predicted_after"])


@needs_jdk
def test_clustering_split_compiles_and_removes_the_smell(more):
    from dsarp.verify.run import Verifier
    repo, res = more
    _, _, out = _plan(res, "god_component")
    rec = next(x for x in out["plans"] if x["name"] == out["recommended"])
    r = Verifier(res, repo, log=lambda *_: None).verify_plan(out, rec)
    assert r["compiles"] and r["kept"] == r["operations"], r.get("new_errors_codes")
    assert r["target_removed"] and r["prediction_matches"], (r["target_after"], r["predicted_after"])


def test_exception_errors_from_missing_libraries_are_not_new():
    from dsarp.verify.compile import new_errors
    cols = ["file", "line", "code", "message"]
    before = pd.DataFrame([["A.java", 3, "compiler.err.doesnt.exist", "package org.lib does not exist"]], columns=cols)
    after = pd.DataFrame([
        ["A.java", 3, "compiler.err.doesnt.exist", "package org.lib does not exist"],
        ["B.java", 2, "compiler.err.doesnt.exist", "package org.lib does not exist"],
        ["B.java", 9, "compiler.err.except.never.thrown.in.try", "exception java.io.IOException is never thrown"],
        ["C.java", 9, "compiler.err.except.never.thrown.in.try", "exception java.io.IOException is never thrown"],
    ], columns=cols)
    out = new_errors(before, after, repo_packages={"com.more.a"})
    # B misses the library: its exception error is noise; C resolves everything: its error is real
    assert list(out["file"]) == ["C.java"]
