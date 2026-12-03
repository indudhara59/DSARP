"""Pipeline stages as the web interface sees them.

Each stage knows the ``dsarp`` command it runs, the options it offers in the
form, the files that show it has finished, the stages it needs first and the
Slurm resources it asks for. Only the standard library is used, so the web
server runs with a plain ``python3`` (for example on an HPC login node) while
the stages themselves run in the container or in a Slurm job.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Option:
    """One form field, turned into one command-line flag."""

    name: str
    flag: str
    kind: str                      # int, float, choice, bool, text
    default: object = None
    help: str = ""
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None

    def spec(self) -> dict:
        return {"name": self.name, "flag": self.flag, "kind": self.kind, "default": self.default,
                "help": self.help, "choices": list(self.choices), "min": self.minimum, "max": self.maximum}


@dataclass(frozen=True)
class Resources:
    """Slurm request of a stage (can be changed in the form)."""

    cpus: int = 2
    mem: str = "8G"
    time: str = "01:00:00"


@dataclass(frozen=True)
class Stage:
    id: str
    label: str
    number: str
    summary: str
    outputs: tuple[str, ...]           # relative to the results folder ({work} = checkout)
    requires: tuple[str, ...] = ()
    optional_requires: tuple[str, ...] = ()
    options: tuple[Option, ...] = ()
    resources: Resources = field(default_factory=Resources)
    inner: tuple[str, ...] = ()        # sub-steps shown inside the flowchart node
    network: bool = False              # needs the internet: runs on this machine, never as a Slurm job

    def spec(self) -> dict:
        return {"id": self.id, "label": self.label, "number": self.number, "summary": self.summary,
                "outputs": list(self.outputs), "requires": list(self.requires),
                "optional_requires": list(self.optional_requires), "inner": list(self.inner),
                "network": self.network,
                "options": [o.spec() for o in self.options],
                "resources": {"cpus": self.resources.cpus, "mem": self.resources.mem, "time": self.resources.time}}


STAGES: tuple[Stage, ...] = (
    Stage("check", "Check inputs", "0", "Validate the config and find the Arcan and Designite files",
          outputs=(), resources=Resources(1, "2G", "00:10:00")),
    Stage("checkout", "Checkout", "0", "Clone the repository and check out the commit",
          outputs=("{work}/.git",),
          options=(Option("shallow", "--shallow", "bool", False, "fetch only the commit (no history for co-change "
                                                                   "and learned moves)"),),
          resources=Resources(2, "8G", "02:00:00")),
    Stage("detect", "Run detectors", "0", "Optional: run Arcan/Designite (detectors with a 'command' in the config) "
          "on the checkout at the chosen commit, so their output matches the analysed code",
          outputs=(), requires=("checkout",), resources=Resources(8, "32G", "04:00:00")),
    Stage("ingest", "Ingest", "1", "Import detector output into one smell table",
          outputs=("smells.csv", "manifest.json"), resources=Resources(2, "8G", "01:00:00")),
    Stage("model", "Program model", "2", "javac extracts classes, members, dependencies; git history",
          outputs=("model/model.json",), requires=("checkout", "ingest"),
          options=(Option("memory", "--memory", "text", "8g", "Java heap for the extractor"),
                   Option("history", "--history", "int", 3000, "commits of history for co-change (0 = off)", minimum=0),
                   Option("no_tests", "--no-tests", "bool", False, "leave test code out")),
          resources=Resources(8, "32G", "04:00:00")),
    Stage("triage", "Triage", "3", "Confirm smells on the model, group, prioritise, scope",
          outputs=("triage/triage.json", "triage/groups.csv"), requires=("ingest", "model"),
          options=(Option("top", "--top", "int", 10, "groups printed in the log", minimum=1),),
          resources=Resources(4, "16G", "01:00:00")),
    Stage("learn", "Learn affinity", "4", "Learn where classes belong from current code and history moves",
          outputs=("learn/affinity.json",), requires=("model",), optional_requires=("checkout",),
          options=(Option("max_commits", "--max-commits", "int", 20000, "history commits to mine", minimum=0),
                   Option("max_classes", "--max-classes", "int", 3000, "classes sampled", minimum=50),
                   Option("remine", "--remine", "bool", False, "mine the history again")),
          resources=Resources(4, "16G", "04:00:00")),
    Stage("plan", "Plan", "5-6", "Solver plans, whole-repo simulation, tree search, score and checks",
          outputs=("plans/plans.json", "plans/summary.csv"), requires=("triage",), optional_requires=("learn", "baseline", "align"),
          inner=("5a solver", "5b simulate", "5c search", "6 score + checks"),
          options=(Option("groups", "--groups", "int", 40, "groups to plan, in the order below", minimum=1),
                   Option("order", "--order", "choice", "smells", "which groups first: cycle groups with the most "
                          "detector smells, or triage priority", ("smells", "priority")),
                   Option("breaker", "--breaker", "choice", "auto", "cycle breaker: plans that remove the detectors' "
                          "cycle smells one by one", ("auto", "never")),
                   Option("time_limit", "--time-limit", "float", 300.0, "solver seconds per plan", minimum=1),
                   Option("backend", "--backend", "choice", "auto", "solver", ("auto", "cpsat", "highs")),
                   Option("search", "--search", "choice", "auto", "tree search after the solver",
                          ("auto", "always", "never")),
                   Option("search_time", "--search-time", "float", 120.0, "seconds of tree search per group", minimum=1),
                   Option("types", "--types", "text", "", "only these smell types (comma-separated)"),
                   Option("api_policy", "--api-policy", "choice", "balanced",
                          "public API that must not move", ("balanced", "strict", "off")),
                   Option("max_api_breaks", "--max-api-breaks", "int", None, "public types and members a plan may "
                          "change (empty = 10 strict, 30 balanced, no limit off; -1 = no limit)"),
                   Option("no_widening", "--no-widening", "bool", False, "never make non-public elements public "
                          "to allow a move"),
                   Option("pareto", "--pareto", "choice", "auto", "Pareto planner: CP-SAT + simulation, new smells "
                          "become constraints (auto: when no plan removes the smell cleanly)", ("auto", "always", "never")),
                   Option("pareto_evals", "--pareto-evals", "int", 60, "simulations per group for the Pareto planner",
                          minimum=5),
                   Option("min_benefit", "--min-benefit", "float", 0.05, "share of its smell a recommended plan "
                          "removes at least (or one whole element of a large smell)"),
                   Option("relax", "--relax", "choice", "auto", "for groups without a plan: the smallest set of "
                          "rules that would have to be relaxed", ("auto", "never")),
                   Option("joint", "--joint", "choice", "auto", "plan groups that share elements together",
                          ("auto", "never")),
                   Option("compat", "--compat", "choice", "stubs", "deprecated stubs keep moved public classes "
                          "compiling for users (compat.patch)", ("stubs", "none")),
                   Option("explain", "--explain", "bool", True, "also write plans/report.md"),
                   Option("llm", "--llm", "choice", "none", "language model for suggestions", ("none", "openai"))),
          resources=Resources(16, "32G", "12:00:00")),
    Stage("review", "Design review", "6b", "Optional: a language model judges whether every step puts the code "
          "where a developer would accept it; rejected plans are replaced by the next acceptable one. Needs "
          "DSARP_LLM_URL, DSARP_LLM_MODEL and DSARP_LLM_KEY in the environment of the web server (for a model "
          "on a GPU node: source ~/.dsarp/llm.env before starting the web server)",
          outputs=("plans/review_cache.json",), requires=("plan",), network=True,
          options=(Option("groups", "--groups", "int", None, "only the first N groups with a plan (empty = all)",
                          minimum=1),
                   Option("dry_run", "--dry-run", "bool", False, "only record the review, keep the plans"),
                   Option("workers", "--workers", "int", None, "groups at the same time (empty = DSARP_LLM_WORKERS "
                          "or 1; about 8 for a model on a GPU node)", minimum=1)),
          resources=Resources(1, "4G", "04:00:00")),
    Stage("advise", "Design advice", "7b", "Optional: a language model suggests design directions for groups "
          "without a verified plan (marked as not verified, never counted). Needs DSARP_LLM_URL, DSARP_LLM_MODEL "
          "and DSARP_LLM_KEY in the environment of the web server (for a model on a GPU node: source "
          "~/.dsarp/llm.env before starting the web server)",
          outputs=("plans/advice_cache.json",), requires=("plan",), network=True,
          options=(Option("groups", "--groups", "int", None, "only the first N groups (empty = all)", minimum=1),
                   Option("workers", "--workers", "int", None, "groups at the same time (empty = DSARP_LLM_WORKERS "
                          "or 1; about 8 for a model on a GPU node)", minimum=1)),
          resources=Resources(1, "4G", "04:00:00")),
    Stage("explain", "Explain", "7", "Step-by-step report of the recommended plans",
          outputs=("plans/report.md",), requires=("plan",),
          options=(Option("llm", "--llm", "choice", "none", "language model for the summary", ("none", "openai")),),
          resources=Resources(1, "4G", "00:30:00")),
    Stage("stats", "Statistics", "E3", "Accepted fixes with 95 % confidence intervals, evidence levels, calibration "
          "of the simulation; with a placebo, random plans of the same size through the same gate and McNemar's test",
          outputs=("evaluation/stats.md",), requires=("verify",),
          options=(Option("placebo", "--placebo", "int", 0, "groups to verify random plans for (0 = none)",
                          minimum=0),),
          resources=Resources(8, "32G", "12:00:00")),
    Stage("sensitivity", "Sensitivity", "E2", "How much the recommendations depend on the score weights (all "
          "groups) and on the thresholds (a sample of groups planned again)",
          outputs=("evaluation/sensitivity.md",), requires=("plan",),
          options=(Option("replan", "--replan", "int", 20, "groups to plan again for the thresholds (0 = weights "
                          "only)", minimum=0),),
          resources=Resources(8, "32G", "08:00:00")),
    Stage("prepare_build", "Prepare build", "8a", "Download the project's build dependencies once (runs on the "
          "login node, which has the internet), so that Verify and Combined plan can build and run tests offline",
          outputs=("verify/build_ready.json",), requires=("checkout",), network=True,
          resources=Resources(4, "16G", "02:00:00")),
    Stage("baseline", "Baseline", "8b", "Build the original code and run its full test suite once; failing "
          "tests are re-run to find flaky ones. A partial baseline (build fails, run does not finish, a module's "
          "tests do not run) means no plan can be proven",
          outputs=("baseline/baseline.json",), requires=("prepare_build",),
          options=(Option("reruns", "--reruns", "int", 3, "re-runs of failing tests", minimum=0),),
          resources=Resources(8, "32G", "08:00:00")),
    Stage("align", "Align with bytecode", "8c", "jdeps on the classes the baseline compiled: smells are then "
          "measured on the dependencies the bytecode shows (what Arcan sees); a partial graph is not used. Run Triage "
          "and Plan again afterwards",
          outputs=("model/alignment.json",), requires=("baseline",), resources=Resources(4, "16G", "01:00:00")),
    Stage("loop", "Repair loop", "8r", "Verify, learn from every failure (banned steps, risky classes), plan the "
          "groups without an accepted fix again and verify again, until a round teaches nothing new",
          outputs=("lessons/loop.json",), requires=("plan", "baseline"),
          options=(Option("rounds", "--rounds", "int", 3, "rounds at most", minimum=1),),
          resources=Resources(8, "32G", "24:00:00")),
    Stage("verify", "Verify", "8", "Apply plans to the code, compile, delta-debug, build and run the tests before "
          "and after, re-detect, check new smells and broken public API, write patches",
          outputs=("verify/verification.json", "verify/summary.csv"), requires=("plan", "checkout"),
          optional_requires=("review",),
          options=(Option("groups", "--groups", "int", None, "only the first N groups (empty = all)", minimum=1),
                   Option("only", "--group", "text", None, "only these group ids, separated by spaces or commas "
                          "(e.g. G-pac-8ad8143b F-pac-e721a6c6); the other groups keep their earlier results"),
                   Option("workers", "--workers", "int", 1, "groups verified at the same time (give the job about 8 "
                          "CPUs and 16G of memory per worker)", minimum=1),
                   Option("build", "--build", "choice", "auto", "build with the project's build and run the tests "
                          "that use a changed class (none = compiler check only: no accepted fixes)",
                          ("none", "auto", "maven", "gradle")),
                   Option("max_compiles", "--max-compiles", "int", 30, "compiler runs for delta debugging", minimum=1),
                   Option("memory", "--memory", "text", "4g", "Java heap"),
                   Option("no_control_runs", "--no-control-runs", "bool", False, "do not run failing tests on the "
                          "unchanged code (control run) to check that the change broke them"),
                   Option("detectors", "@config", "bool", True, "run the configured detectors (Arcan, Designite) "
                          "on accepted fixes to confirm them")),
          resources=Resources(8, "32G", "12:00:00")),
    Stage("combine", "Combined plan", "8b", "Non-conflicting verified plans applied together, compiled once; "
          "smells of the whole repository before and after",
          outputs=("combined/combined.json",), requires=("verify", "checkout"),
          options=(Option("max_compiles", "--max-compiles", "int", 12, "compiler runs for dropping plans", minimum=1),
                   Option("memory", "--memory", "text", "4g", "Java heap"),
                   Option("build", "--build", "choice", "auto", "build the affected modules and run their tests",
                          ("none", "auto", "maven", "gradle")),
                   Option("detectors", "@config", "bool", True, "run the configured detectors on the original and "
                          "the combined code")),
          resources=Resources(8, "32G", "04:00:00")),
    Stage("evaluate", "Compare", "9", "Optional, for the thesis: run baselines (solver only, search only, "
          "NSGA-II, random, fixed affinity) on the same groups to compare with DSARP",
          outputs=("evaluation/summary.csv",), requires=("triage",), optional_requires=("learn",),
          options=(Option("groups", "--groups", "int", 20, "groups to compare", minimum=1),
                   Option("time_limit", "--time-limit", "float", 300.0, "solver seconds", minimum=1),
                   Option("search_time", "--search-time", "float", 120.0, "search seconds", minimum=1),
                   Option("budget", "--budget", "int", 600, "evaluations for NSGA-II and random", minimum=10),
                   Option("ablation", "--ablation", "bool", True, "hybrid with fixed affinity weights too"),
                   Option("seed", "--seed", "int", 0, "random seed", minimum=0)),
          resources=Resources(16, "64G", "24:00:00")),
    Stage("report", "HTML report", "9", "Self-contained report with triage, plans and verification",
          outputs=("report.html",), requires=("plan",), optional_requires=("verify", "combine"),
          resources=Resources(1, "4G", "00:20:00")),
)

BY_ID = {s.id: s for s in STAGES}
ORDER = [s.id for s in STAGES]
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


GROUP_ID = re.compile(r"^[A-Za-z]{1,3}-[a-z]{3}-[0-9a-f]{6,16}$")


class StageError(ValueError):
    """Bad stage id or option value."""


def _value(opt: Option, raw) -> object:
    if raw is None or raw == "":
        return None
    if opt.kind == "bool":
        if isinstance(raw, bool):
            return raw
        return str(raw).lower() in ("1", "true", "yes", "on")
    if opt.kind in ("int", "float"):
        try:
            v = int(raw) if opt.kind == "int" else float(raw)
        except (TypeError, ValueError) as exc:
            raise StageError(f"{opt.name}: not a number: {raw!r}") from exc
        if opt.minimum is not None and v < opt.minimum:
            raise StageError(f"{opt.name}: must be at least {opt.minimum}")
        if opt.maximum is not None and v > opt.maximum:
            raise StageError(f"{opt.name}: must be at most {opt.maximum}")
        return v
    if opt.kind == "choice":
        if str(raw) not in opt.choices:
            raise StageError(f"{opt.name}: must be one of {', '.join(opt.choices)}")
        return str(raw)
    text = str(raw).strip()
    if len(text) > (2000 if opt.flag == "--group" else 200) or any(c in text for c in "\n\r\0"):
        raise StageError(f"{opt.name}: invalid text")
    return text


def option_args(stage: Stage, values: dict | None) -> list[str]:
    """Command-line flags for the chosen option values (defaults filled in)."""
    values = values or {}
    unknown = set(values) - {o.name for o in stage.options}
    if unknown:
        raise StageError(f"unknown options for {stage.id}: {', '.join(sorted(unknown))}")
    args: list[str] = []
    for opt in stage.options:
        v = _value(opt, values.get(opt.name, opt.default))
        if v is None:
            continue
        if opt.kind == "bool":
            if v:
                args.append(opt.flag)
        elif opt.kind == "choice" and opt.name == "llm" and v == "none":
            continue
        elif opt.flag == "--group":                  # several group ids: one flag each
            ids = [x for x in re.split(r"[\s,]+", str(v)) if x]
            bad = [x for x in ids if not GROUP_ID.match(x)]
            if bad:
                raise StageError(f"{opt.name}: not a group id: {', '.join(bad)}")
            for x in ids:
                args += [opt.flag, x]
        else:
            if isinstance(v, float) and v.is_integer():
                v = int(v)
            args += [opt.flag, str(v)]
    return args


@dataclass
class Paths:
    """Where one project's files are (all may be relative to the server's folder)."""

    config: Path
    name: str
    results: Path
    workdir: Path
    data_root: Path | None

    @property
    def checkout(self) -> Path:
        return self.workdir / self.name


def command(stage_id: str, p: Paths, values: dict | None = None) -> list[str]:
    """Arguments after ``dsarp`` for one stage of one project."""
    if stage_id not in BY_ID:
        raise StageError(f"unknown stage: {stage_id}")
    stage = BY_ID[stage_id]
    if not NAME_RE.match(p.name):
        raise StageError(f"invalid project name: {p.name}")
    cfg, res, work = str(p.config), str(p.results), str(p.workdir)
    data = ["--data-root", str(p.data_root)] if p.data_root else []
    base: dict[str, list[str]] = {
        "check": ["check", cfg, *data],
        "checkout": ["checkout", cfg, "--workdir", work, *data],
        "detect": ["detect", cfg, "--workdir", work, *data],
        "ingest": ["ingest", cfg, *data, "--out", res],
        "model": ["model", cfg, "--workdir", work, "--out", str(p.results / "model"), "--ingest", res, *data],
        "triage": ["triage", res],
        "learn": ["learn", res, "--workdir", work],
        "plan": ["plan", res],
        "review": ["review", res],
        "advise": ["advise", res],
        "explain": ["explain", res],
        "prepare_build": ["prepare-build", res, "--workdir", work],
        "baseline": ["baseline", res, "--workdir", work],
        "loop": ["loop", res, "--workdir", work],
        "align": ["align", res, "--workdir", work],
        "sensitivity": ["sensitivity", res],
        "stats": ["stats", res, "--workdir", work],
        "verify": ["verify", res, "--workdir", work],
        "combine": ["combine", res, "--workdir", work],
        "evaluate": ["evaluate", res],
        "report": ["report", res],
    }
    args = option_args(stage, values)
    if "@config" in args:                      # use the detector commands of the project's configuration
        args = [a for a in args if a != "@config"] + ["--config", cfg, *data]
    return base[stage_id] + args


def output_state(stage: Stage, p: Paths) -> dict:
    """Whether the stage's outputs exist, and when they were last written."""
    if not stage.outputs:
        return {"exists": False, "mtime": None, "files": []}
    files, mtimes = [], []
    for o in stage.outputs:
        f = p.checkout / o[len("{work}/"):] if o.startswith("{work}/") else p.results / o
        if f.exists():
            mtimes.append(f.stat().st_mtime)
            files.append(o)
    ok = len(files) == len(stage.outputs)
    return {"exists": ok, "mtime": max(mtimes) if ok and mtimes else None, "files": files}
