"""Stage 8: verify the recommended plans on the real code.

For each group with a recommended plan:

1. create a clean working copy of the checkout at the analysed commit;
2. apply the plan (:mod:`.rewrite`) and compile all Java files
   (:mod:`.compile`); errors that were not there before are caused by the plan;
3. if there are new errors, **delta debugging** (:mod:`.debug`) finds the
   operations that cause them; the plan is reduced to the operations that
   compile, and the dropped operations are reported with their errors;
4. detect the smells again **on the compiled result** and compare with the
   original code and with the prediction of the simulation (stage 6);
5. optionally build the affected modules with Maven/Gradle and run the
   selected tests (:mod:`.build`), and re-run Arcan/Designite (:mod:`.detectors`);
6. write the patch (``git diff``), an OpenRewrite recipe for the moves and the
   results.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from ..outcome import quality as _quality
from ..plan.facts import RepoFacts
from ..plan.simulate import EXTRA_KINDS, Simulator, interface_name
from ..program import ProgramModel
from . import build as bld
from ..plan.api import api_breaks
from . import compile as cmp
from . import instances as inst
from .debug import Tester, keep_passing
from .detectors import run_detector
from .rewrite import Rewriter, openrewrite_recipe
from .workspace import Workspace


def _flag(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1"])


class Verifier:
    def __init__(self, results: str | Path, repo: str | Path, workdir: str | Path | None = None,
                 memory: str = "4g", classpath: str = "", build_tool: str = "auto", run_tests: bool = True,
                 max_compiles: int = 30, detector_cmds: dict[str, str] | None = None, log=print,
                 max_api_breaks: int | None = -1, compat: str | None = None, allow_untested: bool = False,
                 shard: tuple[int, int] | None = None, allow_partial_baseline: bool = False,
                 out_name: str = "verify", plans_file: str | Path | None = None, learn: bool = True,
                 measure_api: bool = True, step_patches: bool = True, control_runs: bool = True):
        self.results, self.repo = Path(results), Path(repo)
        self.measure_api, self.step_patches = measure_api, step_patches
        self.vdir = self.results / out_name                 # verify/ (placebo: placebo/)
        self.plans_file = Path(plans_file) if plans_file else self.results / "plans" / "plans.json"
        self.learn = learn
        self.workdir = Path(workdir) if workdir else self.vdir / "work"
        self.memory, self.classpath, self.log = memory, classpath, log
        self.build_tool, self.run_tests, self.max_compiles = build_tool, run_tests, max_compiles
        self._base_builds: dict[tuple, object] = {}      # builds of the original code, per modules and tests
        pf = self.results / "plans" / "plans.json"
        meta = json.loads(pf.read_text()) if pf.exists() else {}
        if max_api_breaks == -1:                          # the limit the plans were made with
            from ..plan.run import MAX_API_BREAKS
            max_api_breaks = meta.get("max_api_breaks", MAX_API_BREAKS.get(meta.get("api_policy", "balanced")))
        self.max_api_breaks = max_api_breaks
        self.compat = meta.get("compat", "none") if compat is None else compat
        self.allow_untested = allow_untested
        from . import baseline as bsl
        from ..lessons import Lessons
        self.base_info = bsl.load(self.results)          # the baseline stage (full suite, flaky tests)
        self.allow_partial_baseline = allow_partial_baseline
        self.shard = shard                                # (i, n): verify every n-th group starting at i
        self.tag = f"-shard{shard[0]}of{shard[1]}" if shard else ""
        self.lessons = Lessons(self.results / "lessons", self.tag)
        self.detector_cmds = detector_cmds or {}
        self.model = ProgramModel(self.results / "model")
        self.meta = json.loads((self.results / "model" / "model.json").read_text())
        self.rw = Rewriter(self.model)
        f = self.model.files
        f = f[~_flag(f["excluded"])]
        self.roots = sorted(set(f["source_root"].dropna()) - {""})
        self.prod_files = set(f.loc[~_flag(f["is_test"]) & ~_flag(f["is_generated"]), "file"])
        self.file_module = dict(zip(f["file"], f["module"]))
        self.rf = RepoFacts.build(self.model)
        self.sim = Simulator(self.rf)
        self._baseline: cmp.CompileResult | None = None
        t = self.model.types
        self.instances = inst.load(self.results, dict(zip(t["type"], t["top_level"])))
        self._inst_before: inst.Code | None = None
        self._inst_rules: dict = {}
        self.control_runs = control_runs
        self.packages = set(self.model.types["package"].dropna())
        self.symbols = {t.rsplit(".", 1)[-1].split("$")[-1] for t in self.model.types["type"]} | \
            set(self.model.members["name"]) | {t.rsplit(".", 1)[-1] for t in self.model.types["package"].dropna()}

    # ------------------------------------------------------------------ baseline

    def baseline(self) -> cmp.CompileResult:
        if self._baseline is None:
            t0 = time.time()
            # compile a clean copy at the analysed commit (the checkout itself may have local changes)
            with Workspace(self.repo, self.workdir / f"baseline{self.tag}", self.meta.get("commit")) as ws:
                self._baseline = cmp.compile_tree(ws.path, self.rw.java_files, self.roots,
                                                  self.vdir / f"baseline{self.tag}", self.classpath,
                                                  self.memory)
            self.log(f"baseline compile: {len(self._baseline.errors)} errors (missing libraries) "
                     f"in {time.time() - t0:.0f} s")
        return self._baseline

    # ------------------------------------------------------------------ attempts

    def _attempt(self, ws: Workspace, ops: list[dict], checks: list[dict], out: Path):
        ws.reset()
        res = self.rw.apply(ws.path, ops, checks)
        files = self.rw.files_after(res)
        comp = cmp.compile_tree(ws.path, files, self.roots, out, self.classpath, self.memory)
        renamed = _renamed(ops)
        new = cmp.new_errors(self.baseline().errors, comp.errors, res.moved, renamed,
                             self.symbols | {n.rsplit(".", 1)[-1] for n in res.created_types},
                             set(renamed.values()) | set(res.created_types), self.packages, ws.path)
        return new.empty, res, comp, new

    def _smell_culprit(self, ws: Workspace, group: dict, ops: list[dict], checks: list[dict], kept: list[int],
                       out: Path, compiles: dict, limit: int = 8) -> int | None:
        """The step whose removal leaves no new smell while the group's smell (or one of its detector smells) is
        still improved; the last step first (later steps tend to build on earlier ones)."""
        for j in list(reversed(kept))[:limit]:
            rest = [i for i in kept if i != j]
            ok, res, comp, _ = self._attempt(ws, [ops[i] for i in rest], [checks[i] for i in rest], out / "attempt")
            compiles["n"] += 1
            if not ok:
                continue
            m = self.measure(group, res, comp, [ops[i] for i in rest])
            if not m.get("new_smells_count") and (m.get("target_removed") or _improved(m)):
                self.log(f"  {group['group_id']}: dropped step {j + 1} ({ops[j]['op']} "
                         f"{ops[j].get('class') or ops[j].get('member') or ''}): it creates a new smell")
                return j
        return None

    def _step_patches(self, ws: Workspace, out: Path, ops: list[dict], checks: list[dict], modules: list[str],
                      limit: int = 25) -> dict:
        """One patch per step of an accepted fix, so that it can be applied (and reviewed, and reverted) in small
        commits: step i's patch is the difference between the code with steps 1..i and with steps 1..i-1, each
        made from the clean checkout. Each prefix is compiled with the project's build; a step after which the
        code does not compile has to be applied together with the next steps up to a compiling one (the
        ``checkpoints``). The compatibility stubs (compat.patch) come after the last step."""
        sdir = out / "steps"
        sdir.mkdir(exist_ok=True)
        ws.reset()
        base = prev = ws.head()
        steps, n = [], min(len(ops), limit)
        for i in range(1, n + 1):
            ws.reset_to(base)
            todo = ops[:i] if i < n else ops                     # the last patch takes all remaining steps
            self.rw.apply(ws.path, todo, checks[:len(todo)])
            cur = ws.commit_all(f"step {i}")
            patch = ws.diff_between(prev, cur)
            (sdir / f"step_{i:02d}.patch").write_text(patch)
            compiles = None
            if self.build_tool != "none" and modules:
                compiles = bld.build(ws.path, modules, [], self.build_tool).compiled
            from ..lessons import step_key
            steps.append({"step": i, "operations": [step_key(o) for o in (ops[i - 1:i] if i < n else ops[i - 1:])],
                          "patch": f"steps/step_{i:02d}.patch", "lines": patch.count("\n"), "compiles": compiles})
            prev = cur
        ws.reset_to(base)
        checkpoints = [s["step"] for s in steps if s["compiles"]]
        return {"count": len(steps), "steps": steps, "checkpoints": checkpoints,
                "all_compile": all(s["compiles"] for s in steps) if steps and steps[0]["compiles"] is not None
                else None}

    def _destination_modules(self, ops: list[dict]) -> set[str]:
        """Modules that receive a moved class (built too, so that the class is compiled where it now lives)."""
        if not hasattr(self, "_pkg_modules"):
            self._pkg_modules: dict[str, set[str]] = {}
            for c, f in self.rw.type_file.items():
                self._pkg_modules.setdefault(c.rsplit(".", 1)[0], set()).add(self.file_module.get(f, ""))
        return {m for o in ops if o.get("to_package") for m in self._pkg_modules.get(o["to_package"], set())}

    def _measure_api(self, ws: Workspace, out: Path, modules: list[str], rec: dict) -> dict:
        """japicmp on the classes the baseline compiled and the classes compiled after the plan (with its
        compatibility stubs, which are part of the recommendation)."""
        from .. import align
        from . import apicheck
        from .baseline import build_env
        old_dirs, _ = align.class_dirs(self.repo)
        if not old_dirs:
            return {"measured": False, "reason": "the original code has no compiled classes (run dsarp baseline)"}
        if (rec.get("compat") or {}).get("stubs") and (out / "compat.patch").exists():
            if not ws.apply(out / "compat.patch"):
                return {"measured": False, "reason": "the compatibility stubs do not apply"}
            b = bld.build(ws.path, modules, [], self.build_tool)
            if not b.compiled:
                return {"measured": False, "reason": "the build with the compatibility stubs failed"}
        home = (build_env(self.repo) or {}).get("JAVA_HOME")
        java = str(Path(home) / "bin" / "java") if home else "java"
        return apicheck.run(old_dirs, apicheck.after_dirs(self.repo, ws.path, old_dirs), out / "api", java=java)

    def _coverage_of(self, ops: list[dict]) -> dict | None:
        """Line coverage (baseline run) of the classes the plan changes: only code the tests run counts as
        behaviour-checked."""
        from . import baseline as bsl
        from ..plan.run import touched_classes
        cov = getattr(self, "_cov", None)
        if cov is None:
            cov = self._cov = bsl.load_coverage(self.results)
        if not cov:
            return None
        changed = sorted(c for c in touched_classes(ops) if c in cov)
        if not changed:
            return None
        return {"mean": round(sum(cov[c] for c in changed) / len(changed), 3),
                "uncovered": [c for c in changed if cov[c] == 0][:20], "classes": len(changed)}

    def _settle_flaky(self, path: Path, cmpb: dict, after_b) -> dict:
        """Re-run the tests that newly failed up to three times: one that passes is flaky, not broken."""
        from . import baseline as bsl
        still, flaky = set(cmpb["new_failures"]), set()
        for _ in range(bsl.RERUNS):
            if not still:
                break
            passed = bsl.rerun(path, sorted(still), after_b.tool, bsl.build_env(path))
            flaky |= passed
            still -= passed
        out = {**cmpb, "new_failures": sorted(still), "flaky": sorted(flaky)}
        if not still:
            out.update(status="builds and tests pass",
                       reason=f"{after_b.tests_run} tests ran; {len(flaky)} failed once and passed when re-run (flaky)")
        else:
            out["reason"] = (f"{len(still)} tests fail that passed before, also when re-run (e.g. {sorted(still)[0]})"
                             + (f"; {len(flaky)} flaky" if flaky else ""))
        return out

    def _build_modules(self, changed: set[str], ops: list[dict], tests: list[str]) -> list[str]:
        """Modules to build: those of the changed classes, of their new homes, and of the selected tests. Tests
        often live in other modules (integration-test modules); not built, they would not run, and the plan would
        look as if it stopped them from running."""
        mods = {self.file_module.get(self.rw.type_file.get(c, ""), "") for c in set(changed) | set(tests)}
        return sorted((mods | self._destination_modules(ops)) - {""})

    def _control(self, gid: str, modules: list[str], tests: list[str], cmpb: dict, after_b,
                 renamed: dict[str, str]) -> dict:
        """The same build and test selection on the unchanged code (a control run). The baseline runs the whole
        test suite; a test that passes there can fail when only a subset of the tests runs (state shared between
        tests, resources another module builds). A test that also fails in the control run is not broken by
        the change and does not count against it."""
        key = ("control", tuple(modules), tuple(tests))
        if key not in self._base_builds:
            with Workspace(self.repo, self.workdir / f"control{self.tag}", self.meta.get("commit")) as wc:
                self._base_builds[key] = bld.build(wc.path, modules, tests, self.build_tool)
        ctrl = self._base_builds[key]
        info = {"compiled": ctrl.compiled, "tests_run": ctrl.tests_run, "seconds": ctrl.seconds,
                "failing": ctrl.failing[:50]}
        if not ctrl.compiled or not ctrl.tests_finished:
            info["note"] = "the control run did not finish; the failures count"
            return {**cmpb, "control": info}
        back = {v: k for k, v in renamed.items()}
        failed = set(ctrl.failing)

        def original(t: str) -> str:
            cls, _, meth = t.partition("#")
            cls = back.get(cls, cls)
            return f"{cls}#{meth}" if meth else cls

        def fails_unchanged(t: str) -> bool:             # a failing class without a method covers its methods
            o = original(t)
            return o in failed or o.split("#")[0] in failed

        also = {t for t in cmpb["new_failures"] if fails_unchanged(t)}
        still = sorted(set(cmpb["new_failures"]) - also)
        info["also_fail_unchanged"] = sorted(also)
        out = {**cmpb, "new_failures": still, "control": info}
        if not still:
            out.update(status="builds and tests pass",
                       reason=f"{after_b.tests_run} tests ran; {len(also)} also fail on the unchanged code with the "
                              f"same build and tests (control run), so not because of the change")
        elif also:
            out["reason"] = (f"{len(still)} tests fail that passed before, also when re-run (e.g. {still[0]}); "
                             f"{len(also)} more also fail on the unchanged code (control run)")
        return out

    def _compat(self, ws: Workspace, group: dict, res, kept_ops: list[dict], out: Path) -> dict:
        """Deprecated stubs for moved public classes: written, compiled with the plan, kept when they compile;
        the group's smell is measured again with them (they add dependencies from the old package)."""
        stubs = self.rw.compat_stubs(ws.path, kept_ops, res)
        info = {"stubs": [], "failed": [], "target_removed_with_stubs": None, "new_smells_with_stubs": None}
        if not stubs:
            return info
        by_file = {f: c for c in [o["class"] for o in kept_ops if o.get("op") == "move_class"]
                   for f in [self.rw.type_file.get(c)] if f in stubs}
        ws.stage()
        for f, text in stubs.items():
            _write_stub(ws.path / f, text)
        files = self.rw.files_after(res) + list(stubs)

        def new_errs(comp):
            renamed = _renamed(kept_ops)
            return cmp.new_errors(self.baseline().errors, comp.errors, res.moved, renamed,
                                  self.symbols | {n.rsplit(".", 1)[-1] for n in res.created_types},
                                  set(renamed.values()) | set(res.created_types), self.packages, ws.path)

        comp = cmp.compile_tree(ws.path, files, self.roots, out / "attempt_compat", self.classpath, self.memory)
        new = new_errs(comp)
        bad = set(new["file"]) & set(stubs)
        if len(new) and set(new["file"]) - set(stubs):         # stubs broke other code: keep none
            bad = set(stubs)
        if bad:
            for f in bad:
                (ws.path / f).unlink(missing_ok=True)
            files = [f for f in files if f not in bad]
            comp = cmp.compile_tree(ws.path, files, self.roots, out / "attempt_compat", self.classpath, self.memory)
        info["stubs"] = sorted(by_file[f] for f in stubs if f not in bad)
        info["failed"] = sorted(by_file[f] for f in bad)
        if info["stubs"]:
            (out / "compat.patch").write_text(ws.diff_since_stage())
            res_c = copy.copy(res)
            res_c.created = list(res.created) + [f for f in stubs if f not in bad]
            m = self.measure(group, res_c, comp, kept_ops)
            info["target_removed_with_stubs"] = m["target_removed"]
            info["target_after_with_stubs"] = m["target_after"]
            info["new_smells_with_stubs"] = m["new_smells_count"]
        return info

    def _production_after(self, res, ops) -> set[str]:
        prod = {res.moved.get(f, f) for f in self.prod_files}
        for c in res.created:
            prod.add(c)
        return prod

    # ------------------------------------------------------------------ plan

    def verify_plan(self, group: dict, plan: dict, sub: str | None = None) -> dict:
        gid = group["group_id"]
        out = self.vdir / gid / sub if sub else self.vdir / gid
        out.mkdir(parents=True, exist_ok=True)
        ops = [{k: v for k, v in o.items() if k != "check"} for o in plan["operations"]]
        checks = [o.get("check", {}) for o in plan["operations"]]
        kept_ops: list[dict] = []
        t0 = time.time()
        rec = {"group_id": gid, "type": group["type"], "plan": plan["name"], "operations": len(ops)}
        with Workspace(self.repo, self.workdir / gid, self.meta.get("commit")) as ws:
            compiles = {"n": 0}

            def passes(idx: list[int]) -> bool:
                compiles["n"] += 1
                ok, *_ = self._attempt(ws, [ops[i] for i in idx], [checks[i] for i in idx], out / "attempt")
                return ok

            ok, res, comp, new = self._attempt(ws, ops, checks, out / "attempt")
            compiles["n"] += 1
            kept = list(range(len(ops)))
            dropped: list[int] = []
            method = "all"
            first_errors = new
            if not ok:
                tester = Tester(passes, self.max_compiles)
                tester.cache[tuple(kept)] = False
                kept, dropped, method = keep_passing(kept, tester)
                ok, res, comp, new = self._attempt(ws, [ops[i] for i in kept], [checks[i] for i in kept],
                                                   out / "attempt")
                compiles["n"] += 1
            first_errors.to_csv(out / "new_errors_full_plan.csv", index=False)
            new.to_csv(out / "new_errors.csv", index=False)
            kept_ops = [ops[i] for i in kept]
            rec.update({"compiles": ok, "compile_runs": compiles["n"], "kept": len(kept), "dropped": len(dropped),
                        "reduction": method, "new_errors_full_plan": len(first_errors),
                        "new_errors_codes": dict(Counter(first_errors["code"]).most_common(5)),
                        "dropped_operations": [ops[i] for i in dropped]})
            # detection on the compiled code vs the simulation
            if kept_ops:
                rec.update(self.measure(group, res, comp, kept_ops))
            # a step that creates a new smell on the compiled code (the simulation did not see it) is dropped when
            # the other steps still improve the smell without it: one compiler run per step tried
            if kept_ops and rec.get("new_smells_count") and len(kept) > 1:
                culprit = self._smell_culprit(ws, group, ops, checks, kept, out, compiles)
                if culprit is not None:
                    kept = [i for i in kept if i != culprit]
                    dropped.append(culprit)
                    ok, res, comp, new = self._attempt(ws, [ops[i] for i in kept], [checks[i] for i in kept],
                                                       out / "attempt")
                    compiles["n"] += 1
                    kept_ops = [ops[i] for i in kept]
                    rec.update({"kept": len(kept), "dropped": len(dropped), "compile_runs": compiles["n"],
                                "dropped_operations": [ops[i] for i in dropped],
                                "dropped_for_new_smell": ops[culprit]})
                    rec.update(self.measure(group, res, comp, kept_ops))
            # patch and recipe
            patch = ws.diff()
            (out / "plan.patch").write_text(patch)
            (out / "rewrite.yml").write_text(openrewrite_recipe(kept_ops, f"dsarp.{gid.replace('-', '_')}"))
            (out / "operations.json").write_text(json.dumps({"kept": kept_ops, "dropped": rec["dropped_operations"]},
                                                            indent=1))
            rec["patch_lines"] = patch.count("\n")
            rec["files_changed"] = len(res.changed) + len(res.created)
            rec["notes"] = res.notes[:50]
            stubbed: set[str] = set()
            if kept_ops and self.compat == "stubs":
                rec["compat"] = self._compat(ws, group, res, kept_ops, out)
                stubbed = set(rec["compat"]["stubs"])
            rec["api_breaks"] = (api_breaks(self.model, kept_ops, self.compat, stubbed) if kept_ops else {"count": 0})
            rec["api_breaks_without_stubs"] = (api_breaks(self.model, kept_ops)["count"] if kept_ops else 0)
            ws.reset()
            if kept_ops:
                rec["patch_applies"] = ws.apply_check(out / "plan.patch")
                if (out / "compat.patch").exists() and rec["patch_applies"]:
                    rec["compat_patch_applies"] = ws.apply(out / "plan.patch") and ws.apply_check(out / "compat.patch")
                    ws.reset()
            # the project's own build and the tests that use a changed class, on the original code and after
            if kept_ops:
                changed = {o.get("class") or o.get("owner") or o.get("from_class") or o.get("provider")
                           for o in kept_ops} - {None}
                changed |= {interface_name(o) for o in kept_ops if o["op"] == "extract_interface"}
                tests, scope = bld.select_tests_scoped(self.model, changed) if self.run_tests else ([], "not run")
                rec["test_scope"] = scope
                modules = self._build_modules(changed, kept_ops, tests)
                if self.build_tool == "none":
                    rec["build"] = {"status": "not built", "check": "compiler only",
                                    "reason": "the build was switched off (--build none): only the compiler check "
                                              "of the sources was done"}
                    self.rw.apply(ws.path, kept_ops, [checks[i] for i in kept])
                elif self.base_info and not self.base_info.get("complete") and not self.allow_partial_baseline:
                    self.rw.apply(ws.path, kept_ops, [checks[i] for i in kept])
                    rec["build"] = {"status": "not built", "check": "partial baseline",
                                    "reason": "the baseline is partial (" + "; ".join(self.base_info.get("reasons", []))
                                              + "): no plan can be proven against it"}
                else:
                    from . import baseline as bsl
                    if self.base_info:                                # the baseline stage: full suite, flaky tests
                        base_b = bsl.as_build_result(self.base_info)
                    else:
                        key = (tuple(modules), tuple(tests))
                        if key not in self._base_builds:             # the original code (workspace is clean)
                            self._base_builds[key] = bld.build(ws.path, modules, tests, self.build_tool)
                        base_b = self._base_builds[key]
                    self.rw.apply(ws.path, kept_ops, [checks[i] for i in kept])
                    after_b = bld.build(ws.path, modules, tests, self.build_tool)
                    cmpb = bld.compare(base_b, after_b)
                    if cmpb["status"] == "breaks tests" and cmpb.get("new_failures"):
                        cmpb = self._settle_flaky(ws.path, cmpb, after_b)
                    if cmpb["status"] == "breaks tests" and cmpb.get("new_failures") and self.control_runs \
                            and self.base_info:
                        cmpb = self._control(gid, modules, tests, cmpb, after_b, _renamed(kept_ops))
                    rec["build"] = {"modules": modules, "tests_selected": len(tests), **cmpb}
                    if not after_b.ok and after_b.errors:
                        rec["build"]["errors"] = after_b.errors[:30]
                    (out / "build.log").write_text(after_b.log_full or after_b.log_tail)
                rec["reflection"] = reflection_gate(ws.path, res, kept_ops)
                rec["coverage"] = self._coverage_of(kept_ops)
            rec["status"], rec["accepted"], rec["why_not_accepted"] = final_status(rec, self.max_api_breaks,
                                                                                   self.allow_untested)
            # the API change of an accepted fix, measured on the compiled classes (japicmp)
            # (also when only the count on the sources is over the limit: the measurement decides)
            if self.measure_api and self.build_tool != "none" and kept_ops and \
                    final_status(rec, None, self.allow_untested)[1]:
                rec["api_measured"] = self._measure_api(ws, out, rec.get("build", {}).get("modules") or [], rec)
                rec["status"], rec["accepted"], rec["why_not_accepted"] = final_status(rec, self.max_api_breaks,
                                                                                       self.allow_untested)
            # the real detectors confirm accepted fixes (running them on every plan would take too long)
            if rec["accepted"] and self.detector_cmds:
                for tool, command in self.detector_cmds.items():
                    d = run_detector(tool, command, ws.path, out / f"{tool}-after", groups=[group])
                    rec.setdefault("detectors", {})[tool] = d
                    if d.get("ok") and d.get("groups", {}).get(gid) is False:
                        rec.setdefault("confirmed_by", []).append(tool)
                    elif d.get("ok") and d.get("groups", {}).get(gid) is True:
                        rec.setdefault("still_reported_by", []).append(tool)
            if rec["accepted"] and self.step_patches and len(kept_ops) > 1:
                rec["steps"] = self._step_patches(ws, out, kept_ops, [checks[i] for i in kept],
                                                  (rec.get("build") or {}).get("modules") or [])
        rec["seconds"] = round(time.time() - t0, 1)
        rec["api_predicted"] = ((plan.get("checks") or {}).get("api_breaks"))
        rec["level"] = evidence_level(rec)
        if self.learn:
            self.lessons.learn(rec, kept_ops if rec.get("kept") else [], rec.get("dropped_operations") or [])
        (out / "verification.json").write_text(json.dumps(rec, indent=1, default=str))
        return rec

    def measure(self, group: dict, res, comp, kept_ops: list[dict], all_ops: list[dict] | None = None) -> dict:
        """The group's smell on the compiled code (``comp``), before and after, and the simulation's prediction.

        ``all_ops`` (default ``kept_ops``) are the operations applied to the code, used for renamed classes
        and members when several plans are applied together."""
        all_ops = all_ops if all_ops is not None else kept_ops
        prod_after = self._production_after(res, all_ops)
        after = cmp.detect(comp, prod_after)
        g_after, _ = cmp.package_graph(comp, prod_after)
        before = cmp.detect(self.baseline(), self.prod_files)
        g_before, _ = cmp.package_graph(self.baseline(), self.prod_files)
        central = group.get("central", "") if group["type"] != "cyclic_dependency" else ""
        core = group.get("core", [])
        kind = group.get("kind", group["type"])
        ctx = group.get("context") or {}
        if kind in EXTRA_KINDS:
            from ..plan.extra import snapshot_from_compile
            if kind == "hub_like_dependency:class":
                core = [central]
            snap_b = snapshot_from_compile(self.baseline(), self.prod_files)
            snap_a = snapshot_from_compile(comp, prod_after)
            ren = _renamed(all_ops)
            ctx_a = {**ctx, "methods": [_rename_member(m, ren) for m in ctx.get("methods", [])],
                     "concern_classes": [ren.get(c, c) for c in ctx.get("concern_classes", [])]}
            tb = self.sim.extra_measure(snap_b, kind, core, central, ctx)
            ta = self.sim.extra_measure(snap_a, kind, core, central, ctx_a)
        else:
            tb = self.sim.target_measure(g_before, before, group["type"], core, central)
            ta = self.sim.target_measure(g_after, after, group["type"], core, central)
        predicted = self.sim.run(kept_ops, kind, core, central, ctx)
        news = cmp.new_smells(self.baseline(), comp, self.prod_files, prod_after, _renamed(all_ops))
        ds = self.detector_smells(comp, prod_after, _renamed(all_ops), {group["group_id"]: not ta.get("present", True)},
                                  {group["group_id"]})
        return {"new_smells": news, "new_smells_count": sum(len(n["elements"]) for n in news),
                "target_before": _small(tb), "target_after": _small(ta), "target_removed": not ta.get("present", True),
                "predicted_after": _small(predicted.target_after),
                "predicted_removed": not _small(predicted.target_after).get("present", True),
                "prediction_matches": _small(predicted.target_after) == _small(ta),
                "smells_before": dict(Counter(before["type"])), "smells_after": dict(Counter(after["type"])),
                "detector_smells": ds,
                "detector_removed": (ds.get("in_group") or {}).get("removed"),
                "detector_smaller": (ds.get("in_group") or {}).get("smaller"),
                "detector_checked": (ds.get("in_group") or {}).get("checked"),
                "detector_removed_repository": (ds.get("all") or {}).get("removed")}

    def detector_smells(self, comp, prod_after: set[str], renamed: dict[str, str],
                        groups_removed: dict[str, bool], groups: set[str] | None = None) -> dict:
        """Every detector smell triage kept, checked one by one on the compiled code (:mod:`.instances`)."""
        if not self.instances:
            return {}
        if self._inst_before is None:
            self._inst_before = inst.Code.of(self.baseline(), self.prod_files)
            self._inst_rules = inst.reproduce(self._inst_before, self.instances)
        rows = inst.check(self._inst_before, inst.Code.of(comp, prod_after), self.instances, self._inst_rules,
                          renamed, groups_removed)
        return inst.summarise(rows, groups)

    def verify_group(self, g: dict) -> dict:
        """Verify the recommended plan; if it does not fully work on the code, also verify up to
        ``FALLBACK_PLANS`` next-best acceptable plans and keep the best verified result."""
        ranked = [next(p for p in g["plans"] if p["name"] == g["recommended"])]
        seen = {frozenset(json.dumps(o, sort_keys=True, default=str) for o in ranked[0]["operations"])}
        # the planner's order: most detector smells removed (cycle groups), then score
        for p in sorted(g["plans"], key=lambda p: (-((p.get("detector") or {}).get("removed") or 0),
                                                   -(p.get("score") or 0))):
            key = frozenset(json.dumps(o, sort_keys=True, default=str) for o in p.get("operations", []))
            if p["name"] != g["recommended"] and _acceptable(p) and key not in seen:
                ranked.append(p)
                seen.add(key)
        for old in (self.vdir / g["group_id"]).glob("try_*"):
            shutil.rmtree(old, ignore_errors=True)
        tried = []
        for i, plan in enumerate(ranked[:1 + FALLBACK_PLANS]):
            r = self.verify_plan(g, plan, sub=None if i == 0 else f"try_{plan['name']}")
            r["score"] = plan.get("score")
            tried.append(r)
            if _complete(r):
                break
        best = max(range(len(tried)), key=lambda i: (_quality(tried[i]), -i))
        rec = dict(tried[best])
        for t in tried:                                     # each try's own verdict, before the choice
            if "why_not_accepted" not in t:
                t["status"], t["accepted"], t["why_not_accepted"] = final_status(t, self.max_api_breaks,
                                                                                 self.allow_untested)
        rec["tried"] = [{"plan": t["plan"], "compiles": t.get("compiles"), "kept": t.get("kept"),
                         "operations": t.get("operations"), "target_removed": t.get("target_removed"),
                         "detector_removed": t.get("detector_removed"), "status": t.get("status"),
                         "accepted": t.get("accepted"), "why_not_accepted": t.get("why_not_accepted"),
                         "api_measured": (t.get("api_measured") or {}).get("count")}
                        for t in tried]
        rec["recommended_plan"] = g["recommended"]
        if best:
            rec["fallback_from"] = g["recommended"]
            top = self.vdir / g["group_id"]
            src = top / f"try_{rec['plan']}"
            for f in src.iterdir():
                if f.is_file():
                    shutil.copy2(f, top / f.name)
        rec["status"], rec["accepted"], rec["why_not_accepted"] = final_status(rec, self.max_api_breaks,
                                                                               self.allow_untested)
        rec["level"] = evidence_level(rec)
        (self.vdir / g["group_id"] / "verification.json").write_text(
            json.dumps(rec, indent=1, default=str))
        return rec

    def run(self, groups: int | None = None, only: set[str] | None = None) -> list[dict]:
        from ..freeze import freeze, plans_sha
        if self.learn and (not self.shard or self.shard[0] == 0):   # plans are frozen before anything is tested
            freeze(self.results)
        self.plans_sha = plans_sha(self.results)
        plans = json.loads(self.plans_file.read_text())
        self.baseline()
        out = []
        todo = [g for g in plans["groups"] if g.get("recommended") and (not only or g["group_id"] in only)]
        todo = todo[:groups] if groups else todo
        if self.shard:
            todo = todo[self.shard[0]::self.shard[1]]
        for g in todo:
            rec = self.verify_group(g)
            rec["plans_sha256"] = self.plans_sha
            from ..freeze import is_frozen
            rec["frozen"] = is_frozen(self.results)
            (self.vdir / g["group_id"] / "result.json").write_text(json.dumps(rec, indent=1, default=str))
            if self.learn:
                self.lessons.save()
            yn = {True: "yes", False: "no", None: "-"}
            self.log(f"{g['group_id']}: plan {rec['plan']}"
                     + (f" (fallback from {rec['fallback_from']})" if rec.get("fallback_from") else "")
                     + f": {rec['kept']}/{rec['operations']} operations compile "
                     f"({rec['reduction']}, {rec['compile_runs']} compiles); smell removed: "
                     f"{yn[rec.get('target_removed')]}; result equals simulation: {yn[rec.get('prediction_matches')]}"
                     + f"; {rec.get('build', {}).get('status', 'not built')}"
                     + f"; status {rec['status']}" + (" (accepted fix)" if rec.get("accepted") else "")
                     + f" [{rec['seconds']:.0f} s]")
            out.append(rec)
        if self.shard:          # the shards are merged afterwards (dsarp verify --merge)
            (self.vdir / f"verification{self.tag}.json").write_text(json.dumps(out, indent=1, default=str))
            return out
        # keep earlier results of groups that were not verified in this run
        prev_file = self.vdir / "verification.json"
        if only and prev_file.exists():
            done = {r["group_id"] for r in out}
            out = [r for r in json.loads(prev_file.read_text()) if r["group_id"] not in done] + out
        summary = self.vdir / "summary.csv"
        pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in out]).to_csv(
            summary, index=False)
        (self.vdir / "verification.json").write_text(json.dumps(out, indent=1, default=str))
        return out


def merge_shards(results: str | Path) -> list[dict]:
    """Collect the results of every verified group (``verify/<group>/result.json``, written by every run and
    shard) into ``verify/verification.json`` and ``verify/summary.csv``, in the order of the plans."""
    results = Path(results)
    plans = json.loads((results / "plans" / "plans.json").read_text())
    out = []
    for g in plans["groups"]:
        f = results / "verify" / g["group_id"] / "result.json"
        if g.get("recommended") and f.exists():
            out.append(json.loads(f.read_text()))
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in out]).to_csv(
        results / "verify" / "summary.csv", index=False)
    (results / "verify" / "verification.json").write_text(json.dumps(out, indent=1, default=str))
    return out


FALLBACK_PLANS = 3       # further plans verified when the recommended one does not fully work


def _acceptable(p: dict) -> bool:
    if p.get("conditional") or p.get("guided"):
        return False                                  # needs a rule relaxed, or a manual design change
    if not p.get("operations") or (p.get("checks") or {}).get("status") == "blocked":
        return False
    if (p.get("detector") or {}).get("removed") and not p.get("new_smell_count"):
        return True                                   # removes a detector smell completely (as the planner)
    return (p.get("benefit") or 0) > 0 and (p.get("score") or 0) > 0


REFLECTIVE = re.compile(r"(?:\bClass\.forName|\.loadClass|\.getDeclared(?:Method|Field|Constructor)s?|"
                        r"\.get(?:Method|Field|Constructor)s?|\bServiceLoader\.load|\bMethodHandles\.(?:lookup|"
                        r"privateLookupIn))\s*\(")


def reflection_gate(path: Path, res, ops: list[dict]) -> dict:
    """Hidden breakage through reflection: a plan must not add reflective lookups to a file (each changed Java
    file is compared with its own original), and no string may still name a moved class by its old name
    (``Class.forName("old.Name")`` would fail at run time)."""
    import subprocess
    added = []
    moved_back = {new: old for old, new in res.moved.items()}
    for f in sorted(set(res.changed) | set(res.moved.values()) | set(res.created)):
        if not f.endswith(".java") or not (path / f).exists():
            continue
        orig = subprocess.run(["git", "-C", str(path), "show", f"HEAD:{moved_back.get(f, f)}"],
                              capture_output=True, text=True)
        before = len(REFLECTIVE.findall(orig.stdout)) if orig.returncode == 0 else 0
        after = len(REFLECTIVE.findall((path / f).read_text(errors="replace")))
        if after > before:
            added.append(f"{f} (+{after - before})")
    stale = []
    for old in _renamed(ops):
        r = subprocess.run(["git", "-C", str(path), "grep", "--untracked", "-l", "-F", f'"{old}"', "--", "*.java"],
                           capture_output=True, text=True)
        if r.stdout.strip():
            stale.append(f"{old} in {r.stdout.split()[0]}")
    return {"ok": not added and not stale, "added_lookups": added[:20], "old_names_in_strings": stale[:20]}


def _write_stub(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _complete(r: dict) -> bool:
    """The plan works on the code as planned: an accepted fix with every step kept."""
    return bool(r.get("accepted")) and r.get("kept") == r.get("operations")


BUILD_FAILURES = ("breaks the build", "breaks tests", "tests did not finish")


def _improved(r: dict) -> bool:
    """The group's measure went down, or a detector smell of the group is gone (removed or smaller)."""
    tb, ta = r.get("target_before") or {}, r.get("target_after") or {}
    return any(isinstance(v, (int, float)) and isinstance(ta.get(k), (int, float)) and ta[k] < v
               for k, v in tb.items() if k != "present") or bool(r.get("detector_removed") or r.get("detector_smaller"))


def _all_detector_smells_removed(r: dict) -> bool:
    g = ((r.get("detector_smells") or {}).get("in_group")) or {}
    return bool(g.get("checked")) and g.get("removed") == g.get("checked")


LEVELS = {
    "0": "no plan",
    "1": "the change does not build (or could not be built)",
    "2": "builds, but tests fail, do not finish, or no test runs it",
    "3": "builds and tests pass, but no improvement or unsafe (new smells, API limit, patch, reflection)",
    "4a": "accepted fix: smell reduced",
    "4b": "accepted fix: smell removed (DSARP's measurement on the compiled code)",
    "4c": "accepted fix: smell removed, and the original detectors agree",
}


def evidence_level(r: dict | None) -> str:
    """How far a verified plan got (see ``LEVELS``)."""
    if not r:
        return "0"
    if r.get("accepted"):
        if r.get("status") == "removed":
            return "4c" if r.get("confirmed_by") and not r.get("still_reported_by") else "4b"
        return "4a"
    st, b = r.get("status"), (r.get("build") or {})
    if st in ("not_applicable", "breaks the build") or b.get("status") in (None, "not built"):
        return "1"
    if st in ("breaks tests", "tests did not finish") or b.get("status") == "builds" or \
            (r.get("coverage") or {}).get("mean") == 0:
        return "2"
    return "3"


def final_status(r: dict, max_api_breaks: int | None = None, allow_untested: bool = False) -> tuple[str, bool, str]:
    """(status, accepted, why not accepted) of a verified plan.

    Status: ``not_applicable`` (no step could be applied), a build failure (``breaks the build``,
    ``breaks tests``, ``tests did not finish``), ``made_worse`` (new smells on the compiled code),
    ``removed``, ``reduced`` or ``no_effect``. A plan is an **accepted fix** only if it removed or reduced the
    smell, the project's own build compiled it, the selected tests that passed before still pass, it created no
    new smell, its patch applies to a clean checkout, and it breaks at most ``max_api_breaks`` public types and
    members."""
    if not r.get("kept"):
        return "not_applicable", False, "no step of the plan could be applied without compile errors"
    b = r.get("build") or {}
    if b.get("status") in BUILD_FAILURES:
        return b["status"], False, b.get("reason", "")
    if r.get("new_smells_count"):
        kinds = ", ".join(f"{len(n['elements'])} {n['level']} {n['type'].replace('_', ' ')}"
                          for n in r.get("new_smells", []))
        return "made_worse", False, f"new smells on the compiled code: {kinds}"
    st = "removed" if r.get("target_removed") or _all_detector_smells_removed(r) else \
        "reduced" if _improved(r) else "no_effect"
    if st == "no_effect":
        return st, False, "the smell is unchanged on the compiled code"
    why = []
    if b.get("status") in (None, "not built"):
        why.append(b.get("reason") or "not built with the project's build")
    elif b.get("status") == "builds" and not allow_untested:
        why.append("no test runs the changed code (" + (r.get("test_scope") or b.get("reason") or "no tests") + ")")
    cov = r.get("coverage") or {}
    if cov and cov.get("mean") == 0 and not allow_untested:
        why.append(f"the tests do not run any line of the {cov.get('classes')} changed classes (coverage 0)")
    if r.get("patch_applies") is False:
        why.append("the patch does not apply to a clean checkout")
    refl = r.get("reflection") or {}
    if refl and not refl.get("ok", True):
        why.append("reflection: " + "; ".join(
            ([f"adds reflective lookups ({', '.join(refl['added_lookups'][:2])})"] if refl.get("added_lookups") else [])
            + ([f"old class name still in a string ({refl['old_names_in_strings'][0]})"]
               if refl.get("old_names_in_strings") else [])))
    m = r.get("api_measured") or {}
    api = m["count"] if m.get("measured") else (r.get("api_breaks") or {}).get("count", 0)
    if max_api_breaks is not None and api > max_api_breaks:
        how = "measured with japicmp" if m.get("measured") else "counted on the sources"
        why.append(f"it changes {api} public types and members ({how}; limit {max_api_breaks})")
    return st, not why, "; ".join(why)


def _renamed(ops: list[dict]) -> dict[str, str]:
    """Old -> new fully qualified names of the classes a plan moves (tests moved along included)."""
    out = {}
    for o in ops:
        if o["op"] == "move_class":
            for c in [o["class"]] + list(o.get("tests", [])):
                out[c] = f"{o['to_package']}.{c.rsplit('.', 1)[-1]}"
    return out


def _rename_member(m: str, renamed: dict[str, str]) -> str:
    owner, _, rest = m.partition("#")
    for old in sorted(renamed, key=len, reverse=True):
        if owner == old or owner.startswith(old + "."):
            return renamed[old] + owner[len(old):] + ("#" + rest if rest else "")
    return m


def _small(t: dict) -> dict:
    keep = ("present", "core_packages_on_cycle", "dependencies_to_cut", "fan_in", "fan_out", "classes", "sets",
            "lcc", "methods", "core_classes_on_cycle")
    out = {k: t[k] for k in keep if k in t}
    if "less_stable" in t:
        out["less_stable"] = len(t["less_stable"])
    return out
