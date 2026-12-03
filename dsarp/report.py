"""Stage 9 (users): one self-contained HTML report per repository.

Brings together the triage (what was found, what was dropped and why), the
recommended plans with their step-by-step explanation (``plans/report.md``),
the verification on the real code (``verify/``: compiles, operations dropped,
smell before and after, patch) and, if present, the evaluation of the
generators (``evaluation/``). The page has no external resources, so it can be
attached to an issue or opened offline.
"""

from __future__ import annotations

import html

from . import __version__
import json
from collections import Counter
import re
from pathlib import Path

import pandas as pd

from .outcome import accepted, outcome

CSS = """
body{font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1d2125}
h1{font-size:1.7rem}h2{font-size:1.3rem;margin-top:2.2rem;border-bottom:1px solid #ddd;padding-bottom:.3rem}
h3{font-size:1.05rem;margin-top:1.4rem}code{background:#f3f4f6;padding:0 .25rem;border-radius:3px;font-size:.9em}
table{border-collapse:collapse;margin:.8rem 0;font-size:.9rem}td,th{border:1px solid #ddd;padding:.3rem .6rem;text-align:left}
th{background:#f6f7f9}.ok{color:#11743b;font-weight:600}.bad{color:#b42318;font-weight:600}
.cards{display:flex;gap:1rem;flex-wrap:wrap}.card{border:1px solid #ddd;border-radius:6px;padding:.7rem 1rem;min-width:150px}
.card b{display:block;font-size:1.5rem}blockquote{border-left:3px solid #ccc;margin:0;padding-left:1rem;color:#444}
details{margin:.5rem 0}pre{background:#f6f7f9;padding:.7rem;overflow:auto;font-size:.8rem;max-height:30rem}
"""


def _inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)


def markdown(md: str) -> str:
    """Small Markdown subset used by the explanations: headings, lists, tables, quotes, paragraphs."""
    out, lines, i = [], md.split("\n"), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            level = min(len(ln) - len(ln.lstrip("#")) + 1, 4)
            out.append(f"<h{level}>{_inline(ln.lstrip('#').strip())}</h{level}>")
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[-| ]+\|$", lines[i]):
                    rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            out.append("<table>" + "".join(
                "<tr>" + "".join(f"<{'th' if k == 0 else 'td'}>{_inline(c)}</{'th' if k == 0 else 'td'}>" for c in r)
                + "</tr>" for k, r in enumerate(rows)) + "</table>")
            continue
        elif ln.lstrip().startswith("- "):
            items = []
            while i < len(lines) and lines[i].lstrip().startswith("- "):
                depth = len(lines[i]) - len(lines[i].lstrip())
                items.append((depth, lines[i].lstrip()[2:]))
                i += 1
            html_items, cur = [], 0
            for depth, txt in items:
                d = 1 if depth else 0
                while cur < d:
                    html_items.append("<ul>")
                    cur += 1
                while cur > d:
                    html_items.append("</ul>")
                    cur -= 1
                html_items.append(f"<li>{_inline(txt)}</li>")
            html_items += ["</ul>"] * cur
            out.append("<ul>" + "".join(html_items) + "</ul>")
            continue
        elif ln.startswith(">"):
            out.append(f"<blockquote>{_inline(ln[1:].strip())}</blockquote>")
        elif ln.strip():
            out.append(f"<p>{_inline(ln)}</p>")
        i += 1
    return "\n".join(out)


def _table(df: pd.DataFrame, cols: list[str] | None = None) -> str:
    if df is None or df.empty:
        return "<p>none</p>"
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{_inline(str(v))}</td>" for v in row) + "</tr>"
                   for row in df.itertuples(index=False))
    return f"<table><tr>{head}</tr>{body}</table>"


def _read(path: Path):
    if not path.exists():
        return None
    if path.suffix == ".json":
        return json.loads(path.read_text())
    if path.suffix == ".csv":
        return pd.read_csv(path, keep_default_na=False)
    return path.read_text()


def _brief(t) -> str:
    if not isinstance(t, dict):
        return ""
    return ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in t.items() if k != "present") or \
        ("present" if t.get("present") else "absent")


def build(results: str | Path) -> str:
    r = Path(results)
    model = _read(r / "model" / "model.json") or {}
    triage = _read(r / "triage" / "triage.json") or {}
    plans = _read(r / "plans" / "plans.json") or {"groups": []}
    report_md = _read(r / "plans" / "report.md")
    verify = _read(r / "verify" / "verification.json") or []
    evaluation = _read(r / "evaluation" / "summary.csv")
    name = model.get("repo") or r.name
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>DSARP report: {html.escape(name)}"
             f"</title><style>{CSS}</style></head><body>",
             f"<h1>Architectural refactoring report: {html.escape(name)}</h1>",
             f"<p>Commit <code>{html.escape(str(model.get('commit', '')))}</code>, "
             f"report by DSARP {html.escape(__version__)}"
             + (f" (program model built with {html.escape(str(model['dsarp_version']))})"
                if model.get("dsarp_version") and str(model["dsarp_version"]) != __version__ else "") + ".</p>"]
    groups = plans.get("groups", [])
    vmap = {v["group_id"]: v for v in verify}
    outc = {g["group_id"]: outcome(g, vmap.get(g["group_id"])) for g in groups}
    counts = Counter(outc.values())
    decisions = triage.get("decisions", {}) if isinstance(triage, dict) else {}
    real = len(groups) - counts["not a smell at this commit"]
    usable = sum(1 for g in groups if g.get("recommended") and outc[g["group_id"]] != "not applicable")
    cards = [("smells reported", triage.get("smells", "") if isinstance(triage, dict) else ""),
             ("kept after triage", decisions.get("keep", "")), ("groups planned", len(groups)),
             ("not a smell at this commit", counts["not a smell at this commit"]),
             ("with a usable plan", f"{usable}/{real}")]
    planned = planned_detector(groups)
    if planned["targets"]:
        cards.append(("detector cycle smells the recommended plans remove (simulated)",
                      f"{planned['removed']}/{planned['targets']}"))
    if verify:
        acc = sum(1 for g in groups if accepted(vmap.get(g["group_id"])))
        built = sum(1 for v in verify if (v.get("build") or {}).get("status") not in (None, "not built"))
        from .verify.run import LEVELS
        lv = Counter(v.get("level") or "?" for v in verify)
        cards += [("evidence levels", " · ".join(f"{k}: {lv[k]}" for k in ("4c", "4b", "4a", "3", "2", "1")
                                                 if lv.get(k)) or "none")]
        cards += [("accepted fixes", f"{acc}/{len(verify)}"),
                  ("removed (verified)", counts["removed"]), ("reduced (verified)", counts["reduced"]),
                  ("break the build or tests", counts["breaks the build"] + counts["breaks tests"]
                   + counts["tests did not finish"]),
                  ("make it worse", counts["makes it worse"]),
                  ("not applicable on the code", counts["not applicable"]),
                  ("built with the project's build", f"{built}/{len(verify)}")]
        ds = detector_totals(verify)
        if ds:
            cards.insert(0, ("detector smells removed by accepted fixes (of " + str(ds["checked"]) + " checked)",
                             str(ds["removed"]) + (f" (+{ds['smaller']} smaller)" if ds["smaller"] else "")))
        comb = _read(r / "combined" / "combined.json")
        cds = (comb or {}).get("detector_smells", {}).get("all") if isinstance(comb, dict) else None
        if cds and cds.get("checked"):
            cards.insert(1, ("detector smells removed by the combined plan", f"{cds['removed']}/{cds['checked']}"))
    cards += [("no safe plan", counts["no safe plan"]), ("needs a design change", counts["needs a design change"])]
    tiers = Counter(g.get("tier") for g in groups)
    if any(tiers.get(t) for t in ("A", "B", "C")):
        with_rec = tiers.get("A", 0) + tiers.get("B", 0) + tiers.get("C", 0)
        cards.append(("groups with a recommendation (tier A verifiable plan · B guided refactoring · C design "
                      "advice)", f"{with_rec}/{real} ({tiers.get('A', 0)} · {tiers.get('B', 0)} · "
                                 f"{tiers.get('C', 0)})"))
    parts.append("<div class='cards'>" + "".join(f"<div class='card'><b>{html.escape(str(v))}</b>{k}</div>"
                                                for k, v in cards) + "</div>")
    from .verify.run import LEVELS
    parts.append("<p><b>Evidence levels</b>: " + "; ".join(f"<b>{k}</b> {html.escape(t)}" for k, t in LEVELS.items())
                 + ".</p>")
    parts.append("<p><b>Accepted fix</b>: the smell is removed or reduced on the compiled code, the project's own "
                 "build compiles the change (libraries included), the tests that use a changed class and passed "
                 "before still pass, no new smell appears, the patch applies to a clean checkout and at most "
                 f"{html.escape(str(plans.get('max_api_breaks', 'the limit of')))} public types and members change. "
                 "Outcomes: <b>removed</b> / <b>reduced</b>: on the compiled code (an accepted fix only if all the "
                 "checks above hold); <b>breaks the build</b> / <b>breaks tests</b> / <b>tests did not finish</b>: "
                 "the project's build or tests; <b>makes it worse</b>: new smells on the compiled code; "
                 "<b>not applicable</b>: every step of every plan tried broke the build; <b>no safe plan</b>: candidates exist but each "
                 "would create new smells, be blocked or cost more than it removes; <b>needs a design change</b>: "
                 "the operations DSARP can verify cannot fix it; <b>not a smell at this commit</b>: the detector "
                 "counted tests, generated code, libraries or sub-packages.</p>")
    parts.append("<h2>Overview</h2>")
    ov = []
    for g in groups:
        v = vmap.get(g["group_id"], {})
        name = v.get("plan") or g.get("recommended")
        p = next((x for x in g["plans"] if x["name"] == name), None)
        ov.append({"rank": g["rank"], "group": g["group_id"], "tier": g.get("tier", ""),
                   "smell": g["type"] + (" (class)" if g.get("level") == "class" else ""),
                   "elements": len(g.get("core", [])), "outcome": outc[g["group_id"]],
                   "plan": (name + (f" (instead of {v['fallback_from']})" if v.get("fallback_from") else ""))
                   if name else "",
                   "steps": f"{v['kept']}/{v['operations']} kept" if v else (len(p["operations"]) if p else ""),
                   "score": p.get("score", "") if p else "",
                   "accepted": ("yes" if v.get("accepted") else "no") if v else "",
                   "level": (v.get("level") or "") if v else ("0" if not name else ""),
                   "checked by": (v.get("build") or {}).get("check", "") if v else "",
                   "public API changed": (v.get("api_breaks") or {}).get("count", "") if v else
                   ((p or {}).get("checks") or {}).get("api_breaks", ""),
                   "detector smells removed (planned)": _planned(g, p),
                   "detector smells removed (verified)": _group_detector(v),
                   "smell before → after (verified)": (f"{_brief(v.get('target_before'))} → "
                                                       f"{_brief(v.get('target_after'))}") if v.get("target_after") else "",
                   "reason": (v.get("why_not_accepted", "") if v else "") if name else
                   ((g.get("skipped") or g.get("no_plan_reason") or "")
                    + ("; " + (g.get("relaxation") or {}).get("text", "") if (g.get("relaxation") or {}).get("found")
                       else ""))})
    parts.append(_table(pd.DataFrame(ov)))
    tier_html = guided_section(groups)
    if tier_html:
        parts.append(tier_html)
    if report_md:
        parts.append("<h2>Plans step by step</h2>")
        body = report_md.split("\n", 2)[-1]
        parts.append(markdown(body))
    if verify:
        parts.append("<h2>Verification on the code</h2>")
        parts.append("<p>Each plan was applied to a clean copy of the code and compiled. Steps that caused new "
                     "compiler errors were found by delta debugging and dropped; the smells were then detected "
                     "again on the compiled result and compared with the prediction of the simulation.</p>")
        for v in verify:
            ok = bool(v.get("compiles") and v.get("kept", 0))
            parts.append(f"<h3>{html.escape(v['group_id'])}</h3><ul>"
                         f"<li>compiles: <span class='{'ok' if ok else 'bad'}'>"
                         f"{'yes' if ok else 'no: every step broke the build and was dropped' if v.get('compiles') else 'no'}"
                         f"</span>, kept {v['kept']} of {v['operations']} steps "
                         f"({html.escape(str(v.get('reduction')))}, {v.get('compile_runs')} compiler runs)</li>"
                         f"<li>smell before: <code>{html.escape(json.dumps(v.get('target_before')))}</code>, after: "
                         f"<code>{html.escape(json.dumps(v.get('target_after')))}</code>; simulation predicted "
                         f"<code>{html.escape(json.dumps(v.get('predicted_after')))}</code></li>")
            d = v.get("detector_smells") or {}
            if (d.get("all") or {}).get("checked"):
                from .verify.instances import describe
                g_ = d.get("in_group") or {}
                parts.append("<li>detector smells, checked one by one on the compiled code: <b>"
                             + html.escape(describe(g_) or "none of this group's smells could be checked")
                             + "</b> in this group; " + html.escape(describe(d["all"])) + " in the whole repository"
                             + (f" ({g_['not_reproduced']} of the group not reproduced on the code)"
                                if g_.get("not_reproduced") else "") + "</li>")
            if len(v.get("tried", [])) > 1:
                parts.append("<li>plans tried on the code: " + "; ".join(
                    f"{html.escape(str(t['plan']))}: {t.get('kept')}/{t.get('operations')} steps compile"
                    + (", smell removed" if t.get("target_removed") else "") for t in v["tried"])
                    + f" → kept <b>{html.escape(str(v['plan']))}</b></li>")
            b = v.get("build") or {}
            if b:
                good = b.get("status") in ("builds", "builds and tests pass")
                parts.append(f"<li>project build and tests: <span class='{'ok' if good else 'bad'}'>"
                             f"{html.escape(str(b.get('status')))}</span>: {html.escape(str(b.get('reason', '')))}"
                             + (f" ({b.get('tests_selected')} tests selected)" if b.get("tests_selected") else "")
                             + "</li>")
                c = b.get("control") or {}
                if c:
                    parts.append(f"<li>control run on the unchanged code (same build and tests): "
                                 f"{c.get('tests_run', 0)} tests ran, {len(c.get('failing', []))} failed"
                                 + (f"; {len(c['also_fail_unchanged'])} of the failures after the change also fail "
                                    "there and do not count" if c.get("also_fail_unchanged") else "")
                                 + (f"; {html.escape(c['note'])}" if c.get("note") else "") + "</li>")
            if v.get("new_smells"):
                parts.append("<li>new smells on the compiled code: <span class='bad'>" + "; ".join(
                    f"{html.escape(n['level'])} {html.escape(n['type'].replace('_', ' '))}: "
                    f"{html.escape(', '.join(n['elements'][:5]))}" + (" …" if len(n["elements"]) > 5 else "")
                    for n in v["new_smells"]) + "</span></li>")
            api = v.get("api_breaks") or {}
            if api.get("count"):
                parts.append(f"<li>public API changed for code outside the repository: {api['count']} "
                             f"({api.get('types', 0)} types, {api.get('members', 0)} members)</li>")
            am = v.get("api_measured") or {}
            if am.get("measured"):
                parts.append(f"<li>public API measured with {html.escape(am.get('tool', 'japicmp'))} on the compiled "
                             f"classes: {am['count']} binary-incompatible changes"
                             + (f" ({am['removed_types']} types removed)" if am.get("removed_types") else "")
                             + (": " + html.escape("; ".join(am.get("examples", [])[:5])) if am.get("examples") else "")
                             + "</li>")
            elif am:
                parts.append(f"<li>public API not measured: {html.escape(am.get('reason', ''))}</li>")
            cov = v.get("coverage") or {}
            if cov:
                parts.append(f"<li>line coverage of the {cov.get('classes')} changed classes (baseline tests): "
                             f"{round(100 * cov.get('mean', 0))}%"
                             + (f"; not run by any test: {html.escape(', '.join(cov['uncovered'][:5]))}"
                                if cov.get("uncovered") else "") + "</li>")
            st = v.get("steps") or {}
            if st.get("count"):
                parts.append(f"<li>step-wise patches (<code>verify/{html.escape(v['group_id'])}/steps/</code>): "
                             f"{st['count']} steps"
                             + ("" if st.get("all_compile") is None else
                                ", each compiles on its own" if st["all_compile"] else
                                f"; the code compiles after steps {', '.join(map(str, st['checkpoints']))} "
                                "(apply the steps in between together)") + "</li>")
            cp = v.get("compat") or {}
            if cp.get("stubs") or cp.get("failed"):
                keep = cp.get("target_removed_with_stubs")
                parts.append(f"<li>compatibility stubs (compat.patch, deprecated, for one release): "
                             f"{len(cp.get('stubs', []))} classes keep their old name"
                             + (f", {len(cp['failed'])} could not be stubbed" if cp.get("failed") else "")
                             + f"; public API changed without stubs: {v.get('api_breaks_without_stubs', '?')}"
                             + ("" if keep is None else
                                "; with the stubs in place the smell is " + ("also removed" if keep else
                                                                            "still there until they are removed"))
                             + "</li>")
            if "patch_applies" in v:
                parts.append(f"<li>patch applies to a clean checkout: "
                             f"<span class='{'ok' if v['patch_applies'] else 'bad'}'>"
                             f"{'yes' if v['patch_applies'] else 'no'}</span></li>")
            if v.get("confirmed_by") or v.get("still_reported_by"):
                parts.append("<li>detectors on the changed code: "
                             + (f"<span class='ok'>no longer reported by {', '.join(v.get('confirmed_by', []))}</span>"
                                if v.get("confirmed_by") else "")
                             + (f" <span class='bad'>still reported by {', '.join(v['still_reported_by'])}</span>"
                                if v.get("still_reported_by") else "") + "</li>")
            parts.append(f"<li><b>accepted fix: <span class='{'ok' if v.get('accepted') else 'bad'}'>"
                         f"{'yes' if v.get('accepted') else 'no'}</span></b>"
                         + (f" ({html.escape(v.get('why_not_accepted', ''))})" if v.get("why_not_accepted") else "")
                         + "</li>")
            parts.append("</ul>")
            if v.get("dropped_operations"):
                parts.append("<p>Dropped steps (they broke the build):</p>" + _table(pd.DataFrame(
                    [{"op": o["op"], "element": o.get("class") or o.get("member") or o.get("client"),
                      "to": o.get("to_package", "")} for o in v["dropped_operations"]])))
            patch = _read(r / "verify" / v["group_id"] / "plan.patch")
            if patch:
                parts.append(f"<details><summary>Patch ({patch.count(chr(10))} lines, "
                             f"<code>verify/{html.escape(v['group_id'])}/plan.patch</code>)</summary>"
                             f"<pre>{html.escape(patch[:60000])}</pre></details>")
    combined = _read(r / "combined" / "combined.json")
    if combined and combined.get("whole_repository"):
        parts.append("<h2>Combined plan for the whole repository</h2>")
        parts.append(f"<p>{len(combined['plans_applied'])} verified plans that do not touch the same classes and do "
                     f"not undo each other were applied together ({combined['operations']} operations, "
                     f"{combined['files_changed']} files). The result "
                     f"<span class='{'ok' if combined['compiles'] else 'bad'}'>"
                     f"{'compiles' if combined['compiles'] else 'does not compile'}</span>; "
                     f"{combined['removed']} of the groups' smells are removed on the combined code. "
                     f"Patch: <code>combined/plan.patch</code>.</p>")
        wb, wa = combined["whole_repository"]["before"], combined["whole_repository"]["after"]
        parts.append(_table(pd.DataFrame([{"smell": k.replace("_", " "), "before": wb.get(k, 0), "after": wa.get(k, 0),
                                           "change": wa.get(k, 0) - wb.get(k, 0)}
                                          for k in sorted(set(wb) | set(wa))])))
        if combined.get("conflicts") or combined.get("interfering") or combined.get("plans_dropped_by_compiler"):
            rows = [{"group": c["group_id"], "not applied because": f"changes the same classes as {', '.join(c['with'])}"}
                    for c in combined.get("conflicts", [])]
            rows += [{"group": c["group_id"], "not applied because": c["reason"]} for c in combined.get("interfering", [])]
            rows += [{"group": g, "not applied because": "breaks the build together with the others"}
                     for g in combined.get("plans_dropped_by_compiler", [])]
            parts.append("<details><summary>Plans left out of the combination</summary>"
                         + _table(pd.DataFrame(rows)) + "</details>")
    hist = _read(r / "evaluation" / "history.json")
    if hist:
        parts.append("<h2>Compared with what the developers did later</h2>")
        parts.append(f"<p>{hist['later_commits']} commits after the analysed one (up to <code>{html.escape(str(hist['until']))}"
                     f"</code>), with {hist['later_class_moves']} class moves. Of the {hist['checked']} recommended steps "
                     "that can be checked, the developers later made the <b>same</b> change, moved the class into a "
                     "<b>new package</b> too, moved it somewhere <b>other</b>, <b>deleted</b> it, or left it "
                     "<b>unchanged</b> (not done yet; not necessarily wrong).</p>")
        parts.append(_table(pd.DataFrame([{"result": k, "steps": v} for k, v in hist["results"].items()])))
    if evaluation is not None and not evaluation.empty:
        parts.append("<h2>Evaluation of the plan generators</h2>")
        parts.append(_table(evaluation))
    parts.append("<p style='color:#666;margin-top:3rem'>Generated by DSARP.</p></body></html>")
    return "\n".join(parts)


def write(results: str | Path) -> Path:
    p = Path(results) / "report.html"
    p.write_text(build(results), encoding="utf-8")
    return p


def detector_totals(verify: list[dict]) -> dict:
    """Detector smells removed by at least one accepted fix (each smell counted once)."""
    checked, removed, smaller = 0, set(), set()
    for v in verify:
        d = (v.get("detector_smells") or {})
        a = d.get("all") or {}
        checked = max(checked, a.get("checked", 0))
        if v.get("accepted"):
            removed |= set(d.get("removed_ids", []))
            smaller |= set(d.get("smaller_ids", []))
    return {"checked": checked, "removed": len(removed), "smaller": len(smaller - removed)} if checked else {}


def _group_detector(v: dict) -> str:
    g = ((v or {}).get("detector_smells") or {}).get("in_group") or {}
    if not g.get("checked"):
        return ""
    return f"{g['removed']}/{g['checked']}" + (f" (+{g['smaller']} smaller)" if g.get("smaller") else "")


def planned_detector(groups: list[dict]) -> dict:
    """Detector cycle smells of the planned groups and how many the recommended plans remove (simulated)."""
    targets = removed = 0
    for g in groups:
        rec = next((p for p in g.get("plans", []) if p["name"] == g.get("recommended")), None)
        d = (rec or {}).get("detector") or {}
        t = d.get("targets") or (g.get("breaker") or {}).get("targets") or 0
        targets += t
        removed += d.get("removed") or 0
    return {"targets": targets, "removed": removed}


def _planned(g: dict, p: dict | None) -> str:
    d = (p or {}).get("detector") or {}
    if not d.get("targets"):
        return ""
    return f"{d['removed']}/{d['targets']}" + (f" (+{d['smaller']} smaller)" if d.get("smaller") else "")


def guided_section(groups: list[dict]) -> str:
    """Tier B (guided refactorings) and tier C (design advice): recommendations that are not verified fixes."""
    rows = [g for g in groups if g.get("guided") or g.get("advice")]
    if not rows:
        return ""
    out = ["<h2>Guided refactorings and design advice</h2>",
           "<p>Groups for which no automatically verifiable plan removes the smell. <b>Tier B</b>: an exact "
           "refactoring (what, from where, to where) with its effect measured on the program model; it needs a "
           "manual design change and is not applied or tested automatically. <b>Tier C</b>: advice from the "
           "catalogue of refactorings for the smell type, filled in with the group's elements. Neither counts as "
           "a fix.</p>"]
    for g in rows:
        out.append(f"<h3>{html.escape(g['group_id'])}: {html.escape(g['type'].replace('_', ' '))}"
                   f"{' (class)' if g.get('level') == 'class' else ''} · tier {html.escape(str(g.get('tier', '')))}"
                   "</h3>")
        for p in g.get("guided", []):
            out.append(f"<p><b>{html.escape(p.get('refactoring', p['name']))}</b>: {html.escape(p.get('effect', ''))}"
                       "</p><ol>" + "".join(f"<li>{html.escape(st)}</li>" for st in p.get("manual_steps", []))
                       + "</ol>")
        a = g.get("advice")
        if a:
            out.append(f"<p><b>{html.escape(a['title'])}</b>: {html.escape(a['text'])}</p><ul>"
                       + (f"<li>elements: {html.escape(', '.join(a['elements']))}</li>" if a.get("elements") else "")
                       + (f"<li>measured: {html.escape(', '.join(a['facts']))}</li>" if a.get("facts") else "")
                       + (f"<li>why DSARP cannot apply it automatically: {html.escape(a['why_not_automatic'])}</li>"
                          if a.get("why_not_automatic") else "") + "</ul>")
    return "\n".join(out)
