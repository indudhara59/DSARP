"""Detector smells one by one, on the compiled code.

Triage groups overlapping detector smells so that they are planned together: every cycle inside one strongly
connected component becomes one group, so a group can hold a hundred cycles Arcan reported separately. The group
measure ("packages on the cycle 41 -> 40") then hides what a plan did to the smells as the detectors count them.
This module checks every detector smell triage kept on a compiled version of the code, with the definition of the
detector that reported it:

* **cyclic dependency** (package or class level): the smell's elements still form one cycle, i.e. the subgraph
  they induce is strongly connected. Arcan analyses the test code too (a package counts with its test classes),
  so a cycle that exists only through test code is checked on the dependencies of all code. *Removed*: no cycle is left among them at all. *Smaller*: the reported cycle
  is gone, but some of its elements still form a smaller cycle (the detector would report that smaller cycle).
* **unstable dependency**, **hub-like dependency**: the central element still meets the rule of the tool, with
  the thresholds under which the smell is found on the original compiled code (:mod:`dsarp.detect`), on the
  production code or, if it is only found there, on all code (test code included).
* **god component**, **feature concentration**: Designite's rules (more than 30 types; LCC), as the planner
  measures them (:mod:`dsarp.plan.extra`).
* **scattered functionality** depends on the methods a group was planned for; it is measured per group (the
  group's own measure) and counted here only for the group the plan was made for.

A smell that is not found on the original compiled code with these rules (the detector saw dependencies the
compiler does not, or used other thresholds) is *not reproduced* and left out of the counts, so every removal
counted here is a removal DSARP can show on the code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import pandas as pd

from .. import detect as det
from ..plan import extra as ex
from . import compile as cmp

CHECKED = ("cyclic_dependency", "unstable_dependency", "hub_like_dependency", "god_component",
           "feature_concentration")
THRESHOLDS = {"arcan_calibrated": det.ARCAN_CALIBRATED, "arcan": det.ARCAN_LIKE, "designite": det.DESIGNITE_LIKE,
              "pipeline": det.PIPELINE}
RULES = {"arcan": ("arcan_calibrated", "arcan"), "designite": ("designite", "arcan_calibrated")}
DEFAULT_RULES = ("pipeline", "arcan", "designite")
GONE = ("removed", "smaller")
WITH_TESTS = "+tests"           # rule suffix: measured on the dependencies of all code, test code included


def split_rule(rule: str) -> tuple[str, bool]:
    """``"designite+tests"`` -> ("designite", True)."""
    return (rule[:-len(WITH_TESTS)], True) if rule.endswith(WITH_TESTS) else (rule, False)


@dataclass
class Code:
    """One compiled version of the code as the smell rules need it: dependencies of the production code and,
    for detectors that analyse the test code too (Arcan counts a package with its test classes), of all code."""

    pkg: nx.DiGraph
    cls: nx.DiGraph
    snap: ex.Snapshot
    pkg_all: nx.DiGraph | None = None
    cls_all: nx.DiGraph | None = None
    _cache: dict = field(default_factory=dict)

    @classmethod
    def of(cls, comp: cmp.CompileResult, production_files: set[str]) -> "Code":
        g, _ = cmp.package_graph(comp, production_files)
        snap = ex.snapshot_from_compile(comp, production_files)
        every = set(comp.types["file"])
        g_all, _ = cmp.package_graph(comp, every)
        return cls(g, snap.class_graph(), snap, g_all, cmp.class_graph(comp, every))

    def graph(self, level: str, with_tests: bool = False) -> nx.DiGraph:
        if with_tests and self.pkg_all is not None:
            return self.pkg_all if level == "package" else self.cls_all
        return self.pkg if level == "package" else self.cls

    def hubs(self, level: str, rule: str) -> pd.DataFrame:
        key = ("hub", level, rule)
        if key not in self._cache:
            name, tests = split_rule(rule)
            self._cache[key] = det.hubs(self.graph(level, tests), THRESHOLDS[name])
        return self._cache[key]

    def unstable(self, rule: str) -> pd.DataFrame:
        key = ("unstable", rule)
        if key not in self._cache:
            name, tests = split_rule(rule)
            self._cache[key] = det.unstable(self.graph("package", tests), THRESHOLDS[name])
        return self._cache[key]


@dataclass
class Instance:
    smell_id: str
    tool: str
    type: str
    level: str
    members: list[str]
    central: str
    group_id: str


def load(results: str | Path, top: dict[str, str] | None = None) -> list[Instance]:
    """The detector smells triage kept, with their elements mapped to top-level classes."""
    f = Path(results) / "triage" / "smells_triaged.csv"
    if not f.exists():
        return []
    df = pd.read_csv(f, dtype=str, keep_default_na=False)
    df = df[df["decision"] == "keep"]
    top = top or {}
    out = []
    for r in df.itertuples(index=False):
        try:
            members = json.loads(r.members) if r.members else []
        except ValueError:
            members = []
        if r.level == "class":
            members = [top.get(m, m.split("$")[0]) for m in members]
        central = top.get(r.central, r.central) if r.level == "class" else r.central
        out.append(Instance(r.smell_id, r.tool, r.type, r.level, list(dict.fromkeys(members)),
                            central or (members[0] if members else ""), r.group_id))
    return out


# ---------------------------------------------------------------- rules

def _cycle(code: Code, inst: Instance, renamed: dict[str, str], with_tests: bool = False) -> dict:
    g = code.graph(inst.level, with_tests)
    nodes = [renamed.get(m, m) if inst.level == "class" else m for m in inst.members]
    nodes = [n for n in dict.fromkeys(nodes) if n in g]
    sub = g.subgraph(nodes)
    if len(nodes) < 2:
        return {"present": False, "cycle": 0, "of": len(inst.members)}
    largest = max((len(c) for c in nx.strongly_connected_components(sub)), default=0)
    return {"present": largest == len(nodes) and len(nodes) == len(inst.members), "cycle": largest if largest > 1 else 0,
            "of": len(inst.members)}


def _central_rule(code: Code, inst: Instance, rule: str, renamed: dict[str, str]) -> bool | None:
    c = renamed.get(inst.central, inst.central) if inst.level == "class" else inst.central
    if inst.type == "hub_like_dependency":
        h = code.hubs(inst.level, rule)
        return bool(h.loc[c, "hub"]) if c in h.index else False
    if inst.type == "unstable_dependency":
        if inst.level != "package":
            return None
        u = code.unstable(rule)
        return bool(u.loc[c, "unstable"]) if c in u.index else False
    return None


def _measure(code: Code, inst: Instance, rule: str | None, renamed: dict[str, str]) -> dict:
    """``present`` and the numbers behind it; ``rule`` names the thresholds for unstable and hub-like smells."""
    if inst.type == "cyclic_dependency":
        return _cycle(code, inst, renamed, with_tests=rule == "with tests")
    if inst.type == "god_component":
        return ex.god_size(code.snap, inst.central)
    if inst.type == "feature_concentration":
        return ex.lcc(code.snap, inst.central)
    return {"present": bool(_central_rule(code, inst, rule or "pipeline", renamed))}


def reproduce(code: Code, instances: list[Instance]) -> dict[str, str | None]:
    """Per smell: the rule under which it is found on the original code ("" for rules without thresholds),
    or None when it is not found (not reproduced)."""
    out: dict[str, str | None] = {}
    for inst in instances:
        if inst.type not in CHECKED:
            continue
        if inst.type in ("unstable_dependency", "hub_like_dependency"):
            # the tool's rules on the production code first, then with the test code (Arcan and Designite count a
            # package or class with the test code that uses it)
            names = list(dict.fromkeys(RULES.get(inst.tool, ()) + DEFAULT_RULES))
            out[inst.smell_id] = next((r for r in names + [n + WITH_TESTS for n in names]
                                       if _central_rule(code, inst, r, {})), None)
        elif inst.type == "cyclic_dependency":           # production code first, then with the test code
            out[inst.smell_id] = next((r for r in ("", "with tests") if _measure(code, inst, r, {})["present"]), None)
        else:
            out[inst.smell_id] = "" if _measure(code, inst, None, {}).get("present") else None
    return out


def check(before: Code, after: Code, instances: list[Instance], rules: dict[str, str | None],
          renamed: dict[str, str] | None = None, groups_removed: dict[str, bool] | None = None) -> list[dict]:
    """Status of every detector smell after a change: removed, smaller, present, not reproduced, or not checked
    (scattered functionality of groups the change was not planned for)."""
    renamed = renamed or {}
    groups_removed = groups_removed or {}
    rows = []
    for inst in instances:
        row = {"smell_id": inst.smell_id, "tool": inst.tool, "type": inst.type, "level": inst.level,
               "group_id": inst.group_id, "size": len(inst.members)}
        if inst.type not in CHECKED:
            if inst.group_id in groups_removed:
                row["status"] = "removed" if groups_removed[inst.group_id] else "present"
                row["measured"] = "group"
            else:
                row["status"] = "not checked"
            rows.append(row)
            continue
        rule = rules.get(inst.smell_id)
        if rule is None:
            row["status"] = "not reproduced"
            rows.append(row)
            continue
        m = _measure(after, inst, rule, renamed)
        if rule == "with tests" or (rule or "").endswith(WITH_TESTS):
            row["through_tests"] = True
        if m.get("present"):
            row["status"] = "present"
        elif inst.type == "cyclic_dependency" and m.get("cycle", 0) >= 2:
            row["status"] = "smaller"
            row["cycle_after"] = m["cycle"]
        else:
            row["status"] = "removed"
        rows.append(row)
    return rows


def summarise(rows: list[dict], groups: set[str] | None = None) -> dict:
    """Counts for a report: all checked smells and, if ``groups`` is given, those of these groups."""

    def count(rs: list[dict]) -> dict:
        checked = [r for r in rs if r["status"] in ("removed", "smaller", "present")]
        out = {"checked": len(checked),
               "removed": sum(r["status"] == "removed" for r in checked),
               "smaller": sum(r["status"] == "smaller" for r in checked),
               "present": sum(r["status"] == "present" for r in checked),
               "not_reproduced": sum(r["status"] == "not reproduced" for r in rs),
               "through_tests": sum(bool(r.get("through_tests")) for r in checked)}
        out["gone"] = out["removed"] + out["smaller"]
        by: dict[str, dict] = {}
        for r in checked:
            k = f"{r['type']}:{r['level']}"
            d = by.setdefault(k, {"checked": 0, "removed": 0, "smaller": 0})
            d["checked"] += 1
            if r["status"] in GONE:
                d[r["status"]] += 1
        out["by_type"] = by
        return out

    out = {"all": count(rows)}
    out["removed_ids"] = [r["smell_id"] for r in rows if r["status"] == "removed"][:500]
    out["smaller_ids"] = [r["smell_id"] for r in rows if r["status"] == "smaller"][:500]
    if groups is not None:
        out["in_group"] = count([r for r in rows if r["group_id"] in groups])
    return out


def describe(s: dict | None) -> str:
    """One line for reports: "3 of 12 detector smells removed (1 more broken into a smaller cycle)"."""
    if not s or not s.get("checked"):
        return ""
    txt = f"{s['removed']} of {s['checked']} detector smells removed"
    if s.get("smaller"):
        txt += f", {s['smaller']} more broken into a smaller cycle"
    return txt
