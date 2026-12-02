"""Build the affected modules with the project's build tool and run the selected tests.

Regression test selection: test classes that use a changed class directly
or through one other class (from the program model, tests included) are run;
nothing else. Maven runs offline (``-o``) so that it works on compute nodes
after the dependencies were downloaded once on a login node
(``mvn dependency:go-offline``); Gradle uses ``--offline``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from contextlib import contextmanager
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..program import ProgramModel


@dataclass
class BuildResult:
    tool: str
    ok: bool                       # compiled, and every selected test that ran passed
    command: list[str]
    seconds: float
    log_tail: str = ""
    tests: list[str] = field(default_factory=list)
    compiled: bool = False         # main and test code compiled with the real build (libraries included)
    tests_finished: bool = True    # False: the test run hit the time limit
    tests_run: int = 0
    failing: list[str] = field(default_factory=list)   # failing tests, as Class#method (or Class)
    error: str = ""                # why the build could not run at all
    errors: list[str] = field(default_factory=list)    # the build's error lines (compiler messages first)
    log_full: str = ""             # the end of the build output (verify writes it to build.log)

    def as_dict(self) -> dict:
        return {"tool": self.tool, "ok": self.ok, "compiled": self.compiled, "tests_selected": len(self.tests),
                "tests_run": self.tests_run, "tests_finished": self.tests_finished, "failing": self.failing[:50],
                "seconds": self.seconds, "command": " ".join(self.command), "error": self.error,
                "errors": self.errors[:30], "log_tail": self.log_tail[-3000:]}


MAX_TESTS = 2000


def select_tests(model: ProgramModel, changed: set[str], hops: int = 2) -> list[str]:
    """Test classes that depend on a changed class (directly or through ``hops`` other classes)."""
    return select_tests_scoped(model, changed, hops)[0]


def select_tests_scoped(model: ProgramModel, changed: set[str], hops: int = 2) -> tuple[list[str], str]:
    """Tests to run for a change, and why they were chosen.

    * ``uses the changed classes``: test classes that depend on a changed class, directly or through up to
      ``hops`` other classes;
    * plus, when a changed class is named in configuration (wiring) files, every test of its module, since
      such behaviour is reached through configuration, not through code references;
    * when no test depends on the changed classes: every test of the affected modules
      (``whole module (no test uses the changed classes)``);
    * ``none``: the affected modules have no tests at all."""
    t = model.types
    flag = lambda col: dict(zip(t["type"], t[col].astype(str).str.lower().isin(["true", "1"])))
    top = dict(zip(t["type"], t["top_level"]))
    is_test = flag("is_test")
    module = dict(zip(t["type"], t["build_module"].fillna("").astype(str))) if "build_module" in t else {}
    wired = dict(zip(t["type"], pd.to_numeric(t.get("wiring_refs", 0), errors="coerce").fillna(0)))
    d = model.deps
    pairs = pd.DataFrame({"s": d["source_type"].map(top), "t": d["target_type"].map(top)}).dropna().drop_duplicates()
    users: dict[str, set[str]] = {}
    for s_, tt in zip(pairs["s"], pairs["t"]):
        users.setdefault(tt, set()).add(s_)
    frontier, seen = set(changed), set(changed)
    for _ in range(hops + 1):
        nxt = set()
        for c in frontier:
            nxt |= users.get(c, set())
        nxt -= seen
        seen |= nxt
        frontier = nxt
    direct = {c for c in seen if is_test.get(c) and top.get(c, c) == c}
    mods = {module.get(c, "") for c in changed}
    module_tests = {c for c, m in module.items() if m in mods and is_test.get(c) and top.get(c) == c}
    scope = "uses the changed classes"
    if any(wired.get(c, 0) > 0 for c in changed):
        direct |= module_tests
        scope = "uses the changed classes + module tests (classes named in configuration)"
    if not direct:
        direct, scope = module_tests, "whole module (no test uses the changed classes)"
    if not direct:
        return [], "none"
    return sorted(direct)[:MAX_TESTS], scope


def detect_tool(repo: Path, tool: str = "auto") -> str | None:
    if tool != "auto":
        return tool
    if (repo / "pom.xml").exists():
        return "maven"
    if any((repo / f).exists() for f in ("build.gradle", "build.gradle.kts", "settings.gradle", "settings.gradle.kts")):
        return "gradle"
    return None


REPORT_DIRS = ("target/surefire-reports", "target/failsafe-reports", "build/test-results")
SKIP_CHECKS = ["-Drat.skip=true", "-Dcheckstyle.skip=true", "-Denforcer.skip=true", "-Djacoco.skip=true",
               "-Dspotbugs.skip=true", "-Dforbiddenapis.skip=true", "-Dmaven.javadoc.skip=true",
               "-Dlicense.skip=true", "-Danimal.sniffer.skip=true", "-Dspotless.check.skip=true",
               "-Dmaven.source.skip=true", "-Dgpg.skip=true", "-Dassembly.skipAssembly=true", "-Dcyclonedx.skip=true"]
ARCHIVE_TYPES = ("zip", "tar.gz", "tgz", "tar", "tar.bz2")


def skip_checks(repo: str | Path) -> list[str]:
    """``SKIP_CHECKS`` for this project. Skipping the assembly plugin saves time and avoids packaging steps that
    download things, but some projects use an archive one module assembles as a dependency of another module
    (Apache Tika: ``tika-pipes-file-system`` as a zip); then the assembly must run, or Maven cannot resolve it."""
    return [x for x in SKIP_CHECKS if not (x.startswith("-Dassembly.skipAssembly") and uses_assembled_archives(repo))]


def uses_assembled_archives(repo: str | Path) -> bool:
    """A module needs an archive (zip, tar.gz, ...) that a module of the same build assembles."""
    return bool(archive_modules(repo))


def _module_graph(repo: Path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """For every module folder: the module folders it depends on (any ``<dependency>`` on a module of the build),
    and the folders of the modules whose archive (zip, tar.gz, ...) it uses (``<dependency>`` or
    ``<artifactItem>``)."""
    key = ("graph", str(repo))
    if key in _CACHE:
        return _CACHE[key]
    poms = [p for p in repo.rglob("pom.xml") if not (set(p.relative_to(repo).parts[:-1]) & SKIP_PARTS)]
    texts = {p.parent.relative_to(repo).as_posix() or ".": _read(p) for p in poms}
    own: dict[str, str] = {}
    for d, t in texts.items():
        body = re.sub(r"<parent>.*?</parent>", "", t, flags=re.S)
        m = re.search(r"<artifactId>\s*([^<\s]+)\s*</artifactId>", body)
        if m:
            own[m.group(1)] = d
    deps: dict[str, set[str]] = {}
    archives: dict[str, set[str]] = {}
    for d, t in texts.items():
        deps[d], archives[d] = set(), set()
        for kind, block in re.findall(r"<(dependency|artifactItem)>(.*?)</(?:dependency|artifactItem)>", t, flags=re.S):
            a = re.search(r"<artifactId>\s*([^<\s]+)\s*</artifactId>", block)
            if not a or a.group(1) not in own:
                continue
            ty = re.search(r"<type>\s*([^<\s]+)\s*</type>", block)
            if ty and ty.group(1) in ARCHIVE_TYPES:
                archives[d].add(own[a.group(1)])
            elif kind == "dependency":
                deps[d].add(own[a.group(1)])
    _CACHE[key] = (deps, archives)
    return deps, archives


def archive_modules(repo: str | Path, modules: list[str] | None = None) -> set[str]:
    """Folders of the modules whose assembled archive (zip, tar.gz, ...) a module uses, as a ``<dependency>`` or
    as an ``<artifactItem>`` that maven-dependency-plugin copies (Apache Tika: tika-server-core copies the zip of
    tika-pipes-file-system). ``-am`` does not follow an artifactItem, so a build of selected modules has to add
    them, and the assembly plugin must run. With ``modules``: only those the build of these modules (and the
    modules they depend on) needs; without: all."""
    deps, archives = _module_graph(Path(repo))
    if modules is None:
        return set().union(*archives.values()) if archives else set()
    todo, seen = [m for m in modules if m in deps], set()
    while todo:                                    # the modules -am builds
        m = todo.pop()
        if m not in seen:
            seen.add(m)
            todo += list(deps.get(m, ()))
    return set().union(*(archives.get(m, set()) for m in seen)) if seen else set()


_CACHE: dict = {}

# Maven phase for building: ``package`` (not ``test-compile``/``test``), because some modules produce their jar only
# when packaging (e.g. a jar transformed or shaded by a plugin, with no sources of its own); modules that depend on
# it in the same build would not compile otherwise. ``-DskipTests`` still compiles the tests.
MAVEN_BUILD = "package"


OUTPUT_DIRS = ("target/classes", "target/test-classes", "build/classes")
SKIP_PARTS = {".git", "target", "build", "node_modules", ".gradle"}


def offline_default() -> bool:
    return os.environ.get("DSARP_BUILD_OFFLINE", "1").lower() not in ("0", "false", "no")


def _clear_reports(repo: Path, outputs: bool = True) -> None:
    """Remove test reports, and compiled classes: a class file of a moved or deleted source would otherwise
    still be on the class path and hide a broken reference."""
    for d in REPORT_DIRS + (OUTPUT_DIRS if outputs else ()):
        for p in repo.glob(f"**/{d}"):
            if ".git" not in p.parts:
                shutil.rmtree(p, ignore_errors=True)


def test_results(repo: str | Path) -> dict[str, bool]:
    """Every test case in the JUnit XML reports of Maven and Gradle: ``Class#method`` -> passed."""
    import xml.etree.ElementTree as ET
    repo = Path(repo)
    out: dict[str, bool] = {}
    for d in REPORT_DIRS:
        for f in repo.glob(f"**/{d}/**/TEST-*.xml"):
            try:
                root = ET.parse(f).getroot()
            except ET.ParseError:
                out[f"{f.stem[5:]} (unreadable report)"] = False
                continue
            suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
            for su in suites:
                for tc in su.findall("testcase"):
                    if tc.find("skipped") is not None:
                        continue
                    key = f"{tc.get('classname') or su.get('name')}#{tc.get('name')}"
                    ok = tc.find("failure") is None and tc.find("error") is None
                    out[key] = out.get(key, True) and ok          # a re-run of the same test: both must pass
    return out


def test_reports(repo: str | Path) -> tuple[int, list[str]]:
    """Tests run and failing tests (``Class#method``) from the JUnit XML reports of Maven and Gradle."""
    r = test_results(repo)
    return len(r), sorted(k for k, ok in r.items() if not ok)


def _run(cmd: list[str], repo: Path, timeout: int, env: dict | None = None) -> tuple[bool, str, bool]:
    """(success, output, finished in time)."""
    try:
        with maven_config_without_comments(Path(repo)):
            r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=timeout, env=env)
        return r.returncode == 0, r.stdout + r.stderr, True
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return False, out + f"\n[dsarp] stopped after {timeout} s", False
    except FileNotFoundError as e:
        return False, str(e), True


@contextmanager
def maven_config_without_comments(repo: Path):
    """``.mvn/maven.config`` with comment and blank lines removed while Maven runs, then restored.

    Maven before 3.9 reads the file as one list of options split at white space, so a comment line
    (``# fix for nlp module``, as in Apache Tika) becomes unknown options and Maven stops ("Unrecognized
    maven.config entries"). Without the comments the options are the same for every Maven version. The file is
    restored afterwards, so it never shows up in a plan's patch."""
    f = repo / ".mvn" / "maven.config"
    try:
        text = f.read_text() if f.is_file() else None
    except OSError:
        text = None
    lines = text.splitlines() if text is not None else []
    keep = [ln for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    if text is None or keep == lines:
        yield
        return
    try:
        f.write_text("\n".join(keep) + ("\n" if keep else ""))
        yield
    finally:
        try:
            f.write_text(text)
        except OSError:
            pass


def _maven(repo: Path, offline: bool, whole: bool = False) -> list[str]:
    """Maven command; ``whole``: a build of the whole project, without its packaging-only modules."""
    exe = "./mvnw" if (repo / "mvnw").exists() else (shutil.which("mvn") or "mvn")
    cmd = [exe, "-B", "-q"] + (["-o"] if offline else [])
    if os.environ.get("DSARP_MAVEN_REPO"):
        cmd.append(f"-Dmaven.repo.local={os.environ['DSARP_MAVEN_REPO']}")
    if whole:
        skip = packaging_only_modules(repo)
        if skip:
            cmd += ["-pl", ",".join("!" + m for m in skip)]
    return cmd


def packaging_only_modules(repo: Path) -> list[str]:
    """Maven modules that only package or distribute the project: no Java code of their own, no sub-modules,
    and no other module refers to them (as dependency, parent or import). Such modules (distributions,
    assemblies, documentation bundles) often download things or need tools while packaging; a build that
    checks the code does not need them, so whole-project builds leave them out (``-pl !module``)."""
    repo = Path(repo)
    poms = [p for p in repo.rglob("pom.xml") if not (set(p.relative_to(repo).parts[:-1]) & SKIP_PARTS)]
    texts = {p: _read(p) for p in poms}
    out = []
    for p, text in texts.items():
        d = p.parent
        if d == repo or re.search(r"<modules>", text):
            continue
        body = re.sub(r"<parent>.*?</parent>", "", text, flags=re.S)
        m = re.search(r"<artifactId>\s*([^<\s]+)\s*</artifactId>", body)
        if not m:
            continue
        art = m.group(1)
        if any(True for f in d.rglob("*.java") if not (set(f.relative_to(d).parts) & SKIP_PARTS)):
            continue
        tag = re.compile(r"<artifactId>\s*" + re.escape(art) + r"\s*</artifactId>")
        if any(q != p and tag.search(t) for q, t in texts.items()):
            continue
        if not _in_default_reactor(texts.get(d.parent / "pom.xml", ""), d.name):
            continue                       # excluding a module that is not built would make Maven 3 fail
        out.append(d.relative_to(repo).as_posix())
    return sorted(out)


def _in_default_reactor(parent_pom: str, name: str) -> bool:
    """Is module ``name`` built by default: listed in ``<modules>`` outside profiles, or in a profile that is
    active by default (``activeByDefault`` or activated by the absence of a property)?"""
    mod = re.compile(r"<module>\s*" + re.escape(name) + r"\s*</module>")
    outside = re.sub(r"<profiles>.*?</profiles>", "", parent_pom, flags=re.S)
    if mod.search(outside):
        return True
    for prof in re.findall(r"<profile>(.*?)</profile>", parent_pom, flags=re.S):
        if mod.search(prof) and (re.search(r"<activeByDefault>\s*true", prof)
                                 or re.search(r"<property>\s*<name>\s*!", prof)):
            return True
    return False


def default_reactor(repo: str | Path) -> set[str] | None:
    """Folders (relative, "." for the root) of the modules Maven builds by default, following ``<modules>``
    from the root ``pom.xml`` (outside profiles, or in profiles active by default). None without a root pom.
    A module folder outside this set (Apache Tika: ``tika-e2e-tests``, built only on its own) is never built or
    tested by a normal build, so it is not counted as missing."""
    repo = Path(repo).resolve()
    if not (repo / "pom.xml").is_file():
        return None
    seen, todo = set(), ["."]
    while todo:
        d = todo.pop()
        if d in seen:
            continue
        seen.add(d)
        text = _read(repo / d / "pom.xml")
        outside = re.sub(r"<profiles>.*?</profiles>", "", text, flags=re.S)
        blocks = [outside] + [p for p in re.findall(r"<profile>(.*?)</profile>", text, flags=re.S)
                              if re.search(r"<activeByDefault>\s*true", p) or re.search(r"<property>\s*<name>\s*!", p)]
        for b in blocks:
            for name in re.findall(r"<module>\s*([^<]+?)\s*</module>", b):
                target = (repo / d / name).resolve()
                if target.suffix == ".xml":
                    target = target.parent
                try:
                    rel = target.relative_to(repo).as_posix() or "."
                except ValueError:
                    continue
                if (repo / rel / "pom.xml").is_file():
                    todo.append(rel)
    return seen


def _read(p: Path) -> str:
    try:
        return p.read_text(errors="replace")
    except OSError:
        return ""


def _gradle(repo: Path, offline: bool) -> list[str]:
    exe = "./gradlew" if (repo / "gradlew").exists() else (shutil.which("gradle") or "gradle")
    return [exe, "--console=plain", "-q"] + (["--offline"] if offline else [])


def build(repo: str | Path, modules: list[str], tests: list[str], tool: str = "auto", timeout: int | None = None,
          offline: bool | None = None, test_timeout: int | None = None) -> BuildResult:
    """Compile the affected modules (main and test code) with the project's own build, then run the selected tests.

    The real build compiles against the libraries, which the compiler check of the verification leaves out. The
    test run has its own time limit; a run that hits it is reported as not finished, not as passed.
    ``offline`` (default ``DSARP_BUILD_OFFLINE``, else yes) uses only downloaded dependencies (compute nodes have
    no internet; see ``dsarp prepare-build``); ``DSARP_MAVEN_REPO`` sets Maven's local repository."""
    repo = Path(repo)
    timeout = timeout or int(os.environ.get("DSARP_BUILD_TIMEOUT", "3600"))
    test_timeout = test_timeout or int(os.environ.get("DSARP_TEST_TIMEOUT", "1800"))
    if offline is None:
        offline = offline_default()
    from .baseline import build_env
    env = build_env(repo)
    tool = detect_tool(repo, tool)
    if tool is None:
        return BuildResult("none", False, [], 0.0, error="no pom.xml or Gradle build found", tests=tests)
    simple = sorted({t.rsplit(".", 1)[-1] for t in tests})
    mods = sorted({m for m in modules if m and m != "."})
    if tool == "maven":
        if mods:                                    # modules whose archive another module copies: built too
            mods = sorted(set(mods) | archive_modules(repo, mods))
        base = _maven(repo, offline) + (["-pl", ",".join(mods), "-am"] if mods else [])
        compile_cmd = base + [MAVEN_BUILD, "-DskipTests"] + skip_checks(repo)
        test_cmd = base + [MAVEN_BUILD, "-Dtest=" + ",".join(simple), "-Dsurefire.failIfNoSpecifiedTests=false",
                           "-DfailIfNoTests=false", "-Dsurefire.timeout=600"] + skip_checks(repo)
    else:
        g = _gradle(repo, offline)
        tasks = [f":{m.replace('/', ':')}:" for m in mods] or [":"]
        compile_cmd = g + [tk + "testClasses" for tk in tasks]
        test_cmd = g + ["--continue"] + [x for tk in tasks for x in [tk + "test"] + [y for s in simple
                                                                                       for y in ("--tests", f"*{s}")]]
    t0 = time.time()
    _clear_reports(repo)
    ok, log, finished = _run(compile_cmd, repo, timeout, env)
    res = BuildResult(tool, False, compile_cmd, 0.0, "\n".join(log.splitlines()[-40:]), tests, compiled=ok)
    res.log_full = "\n".join(log.splitlines()[-400:])
    if not ok:
        res.error = "the build did not finish in time" if not finished else "compilation failed"
        res.errors = error_lines(log)
    elif simple:
        ok_t, log_t, finished = _run(test_cmd, repo, test_timeout, env)
        res.command = test_cmd
        res.log_tail = "\n".join(log_t.splitlines()[-40:])
        res.log_full = "\n".join(log_t.splitlines()[-400:])
        if not ok_t:
            res.errors = error_lines(log_t)
        res.tests_finished = finished
        res.tests_run, res.failing = test_reports(repo)
        if not finished:
            res.error = f"the tests did not finish within {test_timeout} s"
        elif not ok_t and not res.failing:
            res.error = "the test run failed without a test report (see the log)"
        res.ok = finished and ok_t and not res.failing
    else:
        res.ok = True
    res.seconds = round(time.time() - t0, 1)
    return res


def prepare(repo: str | Path, tool: str = "auto", timeout: int = 7200) -> BuildResult:
    """Download everything the build and the test runner need (online, e.g. on a login node), so that the
    verification can build offline on compute nodes: compiles main and test code of all modules and starts the
    test runner without running a test. ``DSARP_MAVEN_REPO`` sets Maven's local repository."""
    repo = Path(repo)
    tool = detect_tool(repo, tool)
    if tool is None:
        return BuildResult("none", False, [], 0.0, error="no pom.xml or Gradle build found")
    if tool == "maven":
        base = _maven(repo, offline=False, whole=True)
        from .baseline import jacoco_goals
        agent, report = jacoco_goals()
        # run one real test per module: Surefire downloads its test provider (JUnit 4/5, TestNG) and the JUnit
        # platform launcher only when a test actually runs; a pattern that matches nothing leaves them missing and
        # the offline baseline then stops in the first module ("surefire-junit-platform has not been downloaded")
        samples = sample_tests(repo)
        steps = [base + [MAVEN_BUILD, "-DskipTests"] + skip_checks(repo),
                 base + ["-fae", agent, MAVEN_BUILD, report,
                         f"-Dtest={','.join(samples) if samples else 'DsarpNoSuchTest'}",
                         "-Dsurefire.failIfNoSpecifiedTests=false", "-DfailIfNoTests=false",
                         "-Dmaven.test.failure.ignore=true", "-Dsurefire.timeout=300"] + skip_checks(repo)]
    else:
        exe = "./gradlew" if (repo / "gradlew").exists() else (shutil.which("gradle") or "gradle")
        steps = [[exe, "--console=plain", "testClasses"], [exe, "--console=plain", "test", "--tests", "DsarpNoSuchTest",
                                                           "--continue"]]
    from .baseline import build_env
    env = build_env(repo)
    t0, ok, log = time.time(), True, ""
    for i, cmd in enumerate(steps):
        ok_i, log, finished = _run(cmd, repo, timeout, env)
        if i == 0 and not ok_i:
            ok = False
            break
    if ok and tool == "maven":                      # test providers of every Surefire/Failsafe version used
        for cmd in provider_fetch_commands(repo):
            _run(cmd, repo, 600, env)
    if ok:                                          # japicmp, for the API check of accepted fixes (optional)
        from . import apicheck
        if apicheck.japicmp_jar() is None:
            _run(apicheck.fetch_command(_maven(repo, offline=False)), repo, 900, env)
    _clear_reports(repo)
    return BuildResult(tool, ok, steps[0], round(time.time() - t0, 1), "\n".join(log.splitlines()[-40:]),
                       compiled=ok, error="" if ok else "the build failed (see the log)")


TEST_NAME = re.compile(r"^(Test\w*|\w*Test|\w*Tests|\w*TestCase)\.java$")
PROVIDERS = ("surefire-junit-platform", "surefire-junit4", "surefire-junit47", "surefire-testng", "surefire-junit3")


def sample_tests(repo: str | Path) -> list[str]:
    """One small test class per module (by Surefire's default name patterns, not abstract): running these makes
    Surefire download everything a full test run needs, in a few minutes."""
    from .baseline import modules_with_tests
    repo = Path(repo)
    out = []
    for m in modules_with_tests(repo):
        files = []
        for f in (repo / m / "src" / "test" / "java").rglob("*.java"):
            if TEST_NAME.match(f.name) and not (set(f.relative_to(repo).parts) & SKIP_PARTS):
                text = _read(f)
                if re.search(r"\babstract\s+class\b", text) or not re.search(r"@Test\b|extends\s+\w*TestCase", text):
                    continue
                files.append((len(text), f.stem))
        if files:
            out.append(min(files)[1])
    return sorted(set(out))


def provider_fetch_commands(repo: str | Path) -> list[list[str]]:
    """Maven calls that download Surefire's test providers for every Surefire/Failsafe version in the local
    repository, and the JUnit platform launcher for every JUnit platform version (both are resolved only when
    tests run, so a build alone does not download them)."""
    local = Path(os.environ.get("DSARP_MAVEN_REPO") or Path.home() / ".m2" / "repository")
    arts = set()
    for plugin in ("maven-surefire-plugin", "maven-failsafe-plugin"):
        for v in (local / "org" / "apache" / "maven" / "plugins" / plugin).glob("*"):
            if v.is_dir() and any(v.glob("*.jar")):
                arts |= {f"org.apache.maven.surefire:{p}:{v.name}" for p in PROVIDERS}
    for v in (local / "org" / "junit" / "platform" / "junit-platform-commons").glob("*"):
        if v.is_dir() and any(v.glob("*.jar")):
            arts.add(f"org.junit.platform:junit-platform-launcher:{v.name}")
    mvn = _maven(Path(repo), offline=False)
    return [mvn + ["-N", "org.apache.maven.plugins:maven-dependency-plugin:3.6.1:get", f"-Dartifact={a}",
                   "-Dtransitive=true"] for a in sorted(arts)]


def error_lines(log: str) -> list[str]:
    """The error lines of a build log, compiler messages (``File.java:[line,col] ...``) first, without Maven's
    generic help text."""
    noise = ("[Help 1] http", "re-run maven", "-e switch", "-x switch", "for more information about the errors",
             "after correcting the problems", "mvn <args>", "to see the full stack trace")
    errs = []
    for ln in log.splitlines():
        if not ("[ERROR]" in ln or ": error:" in ln or ln.startswith("e: ")):
            continue
        x = ln.replace(" -> [Help 1]", "").strip()
        if x in ("[ERROR]", "") or any(n in x.lower() for n in (k.lower() for k in noise)):
            continue
        errs.append(x)
    java = [e for e in errs if ".java" in e or ".kt" in e]
    return list(dict.fromkeys(java + [e for e in errs if e not in java]))[:60]


def compare(base: BuildResult, after: BuildResult) -> dict:
    """What a plan did to the build: ``status`` is one of not built, breaks the build, tests did not finish,
    breaks tests, builds (no tests selected) or builds and tests pass."""
    out = {"baseline": base.as_dict(), "after": after.as_dict(), "new_failures": [], "check": "compiler only"}
    if base.tool == "none" or not base.compiled:
        if base.tool == "none":
            why = base.error or "no Maven or Gradle build"
        else:
            why = (f"the original code does not build here with {base.tool} ({base.error or 'build failed'}; "
                   "are the dependencies downloaded? run dsarp prepare-build on a login node)")
        out.update(status="not built", reason=f"{why}: only the compiler check of the sources was done")
        return out
    out["check"] = "build" + (f" and {after.tests_run} tests" if after.tests else "")
    if not after.compiled:
        first = after.errors[0].replace("[ERROR]", "").strip()[:240] if after.errors else ""
        out.update(status="breaks the build", reason=(after.error or "compilation failed") + (f": {first}" if first
                                                                                                else ""))
        return out
    if after.tests and not base.tests_finished:
        out.update(status="builds", check="build",
                   reason=f"the selected tests did not finish on the original code either ({base.error}); "
                          "only the build was compared")
        return out
    if after.tests and not after.tests_finished:
        out.update(status="tests did not finish", reason=after.error)
        return out
    new = sorted(set(after.failing) - set(base.failing))
    out["new_failures"] = new[:50]
    if new:
        out.update(status="breaks tests", reason=f"{len(new)} tests fail that passed before (e.g. {new[0]})")
    elif after.tests and after.tests_run == 0 and base.tests_run > 0:
        out.update(status="breaks tests", reason="the selected tests no longer run")
    elif after.error and not after.failing and after.tests:
        out.update(status="breaks tests", reason=after.error)
    elif after.tests and after.tests_run == 0:
        out.update(status="builds", reason="the selected tests did not run any test case")
    elif after.tests:
        out.update(status="builds and tests pass",
                   reason=f"{after.tests_run} tests ran" + (f"; {len(base.failing)} failed already before"
                                                           if base.failing else ""))
    else:
        out.update(status="builds", reason="no tests use the changed classes")
    return out
