"""Apply a plan to a working copy of the source code.

The built-in engine edits the Java sources directly, using the positions
recorded in the program model:

* **move_class**: move the file to the new package folder, change the
  ``package`` line, rewrite imports and fully qualified names in all Java files
  and in framework wiring files (``META-INF/services``, Spring, XML), add
  imports where classes of the old package used the class without one, and
  add imports to the moved class for the classes of its old package it uses;
* **make public** (from the checks): widen the visibility of the members and
  classes listed by the checks;
* **delete_member**: remove the declaration with its annotations and Javadoc;
* **remove_unused_import**: remove the import line;
* **extract_interface**: create the interface with the signatures of the
  used methods, let the provider implement it and change the client to use it.

Edits are made in an order that keeps the recorded line numbers valid:
line-based edits first (bottom-up per file), then moves, then name rewrites.
The result is checked by compiling (:mod:`.compile`); operations that break
the build are found and dropped by :mod:`.debug`.

An OpenRewrite recipe (``org.openrewrite.java.ChangeType``) for the moves can
be written as well, for teams that prefer to apply the moves with their build
tool (:func:`openrewrite_recipe`).
"""

from __future__ import annotations

import posixpath
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..plan.simulate import interface_name
from ..program import ProgramModel

TEXT_SUFFIXES = {".xml", ".properties", ".factories", ".imports", ".yaml", ".yml", ".json", ""}


@dataclass
class ApplyResult:
    changed: set[str] = field(default_factory=set)          # repository-relative paths (after the plan)
    moved: dict[str, str] = field(default_factory=dict)     # old file -> new file
    created: list[str] = field(default_factory=list)
    created_types: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class Rewriter:
    def __init__(self, model: ProgramModel):
        self.model = model
        t = model.types
        self.type_file = dict(zip(t["type"], t["file"]))
        self.type_line = dict(zip(t["type"], pd.to_numeric(t["line"], errors="coerce")))
        self.type_pkg = dict(zip(t["type"], t["package"]))
        self.top = dict(zip(t["type"], t["top_level"]))
        m = model.members
        self.member_file = {mid: self.type_file.get(o, "") for mid, o in zip(m["member"], m["owner"])}
        self.member_lines = dict(zip(m["member"], zip(pd.to_numeric(m["line"], errors="coerce"),
                                                       pd.to_numeric(m["end_line"], errors="coerce"))))
        self.member_name = dict(zip(m["member"], m["name"]))
        self.member_kind = dict(zip(m["member"], m["kind"]))
        f = model.files
        f = f[~f["excluded"].astype(str).str.lower().isin(["true", "1"])]
        self.java_files = list(f["file"])
        self.file_root = dict(zip(f["file"], f["source_root"]))
        self.file_pkg = dict(zip(f["file"], f["package"]))
        w = model.wiring
        self.wiring_files = sorted(set(w["file"])) if len(w) else []
        d = model.deps
        ext = d[d["kind"].isin(["extends", "implements"])]
        self.subtypes: dict[str, set[str]] = defaultdict(set)
        for a, b in zip(ext["source_type"], ext["target_type"]):
            if a != b:
                self.subtypes[b].add(a)

    def overrides(self, member: str) -> list[str]:
        """Members that override ``member`` in subtypes (they must be widened together)."""
        owner, sig = member.split("#", 1)
        if sig.startswith("<init>") or "(" not in sig:
            return []
        out, todo, seen = [], [owner], {owner}
        while todo:
            t = todo.pop()
            for sub in self.subtypes.get(t, ()):
                if sub in seen:
                    continue
                seen.add(sub)
                todo.append(sub)
                mid = f"{sub}#{sig}"
                if mid in self.member_lines:
                    out.append(mid)
        return out

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _read(path: Path) -> list[str]:
        return _read_text(path).split("\n")

    @staticmethod
    def _write(path: Path, lines: list[str]) -> None:
        _write_text(path, "\n".join(lines))

    def new_file(self, cls: str, new_pkg: str) -> str:
        old = self.type_file[cls]
        root = self.file_root.get(old) or posixpath.dirname(old)[: -len(self.type_pkg[cls].replace(".", "/"))].rstrip("/")
        return posixpath.join(root, new_pkg.replace(".", "/"), posixpath.basename(old)) if root else \
            posixpath.join(new_pkg.replace(".", "/"), posixpath.basename(old))

    # ------------------------------------------------------------------ line edits

    def _decl_line(self, lines: list[str], start: int, name: str, kind: str) -> int | None:
        """Index of the line that declares ``name`` at or after ``start`` (0-based)."""
        if kind in ("class", "interface", "enum", "record", "annotation", "type"):
            pat = re.compile(r"\b(class|interface|enum|record|@interface)\s+" + re.escape(name) + r"\b")
        elif kind == "constructor":
            pat = re.compile(r"\b" + re.escape(name) + r"\s*\(")
        elif kind == "field":
            pat = re.compile(r"\b" + re.escape(name) + r"\s*(=|;|,)")
        else:
            pat = re.compile(r"\b" + re.escape(name) + r"\s*\(")
        for i in range(max(start, 0), min(start + 8, len(lines))):
            if pat.search(lines[i]):
                return i
        return None

    @staticmethod
    def _make_public(line: str) -> str:
        if re.search(r"\bpublic\b", line):
            return line
        if re.search(r"\b(private|protected)\b", line):
            return re.sub(r"\b(private|protected)\b", "public", line, count=1)
        m = re.match(r"^(\s*(?:@[\w.]+(?:\([^)]*\))?\s+)*)", line)
        head = m.group(1) if m else ""
        return head + "public " + line[len(head):]

    def widen(self, element: str, edits: dict[str, list]) -> None:
        if "#" in element:
            owner = element.split("#")[0]
            name = self.member_name.get(element, "")
            kind = self.member_kind.get(element, "method")
            if name == "<init>":
                name, kind = owner.rsplit(".", 1)[-1].split("$")[-1], "constructor"
            line = self.member_lines.get(element, (None, None))[0]
            file = self.member_file.get(element)
        else:
            owner, name, kind = element, element.rsplit(".", 1)[-1].split("$")[-1], "type"
            line, file = self.type_line.get(element), self.type_file.get(element)
        if file and line == line and line is not None and name and name != "<clinit>":
            if ("public", int(line) - 1, name, kind) not in edits[file]:
                edits[file].append(("public", int(line) - 1, name, kind))
        if "#" in element and not getattr(self, "_widening", False):
            self._widening = True
            try:
                for o in self.overrides(element):
                    self.widen(o, edits)
            finally:
                self._widening = False

    def delete(self, member: str, edits: dict[str, list]) -> None:
        file = self.member_file.get(member)
        start, end = self.member_lines.get(member, (None, None))
        if file and start == start and end == end and start is not None:
            edits[file].append(("delete", int(start) - 1, int(end) - 1, ""))

    def _apply_line_edits(self, repo: Path, file: str, ops: list[tuple], res: ApplyResult) -> None:
        path = repo / file
        if not path.exists():
            res.notes.append(f"file not found: {file}")
            return
        lines = self._read(path)
        for op in sorted(ops, key=lambda o: -o[1]):          # bottom-up keeps earlier line numbers valid
            if op[0] == "delete":
                s, e = op[1], op[2]
                while s > 0 and (lines[s - 1].strip().startswith(("*", "/**", "@")) or lines[s - 1].strip() == "*/"):
                    s -= 1
                del lines[s: e + 1]
            elif op[0] == "public":
                i = self._decl_line(lines, op[1], op[2], op[3])
                if i is None:
                    res.notes.append(f"declaration of {op[2]} not found in {file}")
                    continue
                lines[i] = self._make_public(lines[i])
            elif op[0] == "remove_import":
                lines = [ln for ln in lines if not re.match(r"\s*import\s+" + re.escape(op[2]) + r"\s*;", ln)]
                lines = _qualify_doc_references(lines, op[2])
        if any(op[0] == "delete" for op in ops):
            lines = _drop_unused_imports(lines)       # the deleted code may have been the only user
        self._write(path, lines)
        res.changed.add(file)

    # ------------------------------------------------------------------ interface

    def _signature(self, member: str, repo: Path) -> str | None:
        file = self.member_file.get(member)
        start = self.member_lines.get(member, (None, None))[0]
        if not file or start is None or start != start:
            return None
        lines = self._read(repo / file)
        name = self.member_name.get(member, "")
        i = self._decl_line(lines, int(start) - 1, name, "method")
        if i is None:
            return None
        text = ""
        for ln in lines[i: i + 10]:
            text += " " + ln.strip()
            if "{" in ln or ";" in ln:
                break
        text = text.split("{")[0].split(";")[0]
        text = re.sub(r"@\w+(\([^)]*\))?", "", text)
        text = re.sub(r"\b(public|protected|private|final|synchronized|native|abstract|default|static)\b", "", text)
        return re.sub(r"\s+", " ", text).strip() + ";"

    def _extract_interface(self, op: dict, repo: Path, res: ApplyResult, clients: list[str] | None = None) -> None:
        iface = interface_name(op)
        pkg, simple = iface.rsplit(".", 1)
        client_file = self.type_file[op["client"]]
        provider_file = self.type_file[op["provider"]]
        sigs = [s for s in (self._signature(m, repo) for m in op.get("methods", [])) if s]
        root = self.file_root.get(client_file, "")
        path = posixpath.join(root, pkg.replace(".", "/"), simple + ".java")
        # imports: those of the provider (unused ones are harmless) and classes of the provider's
        # package named in the signatures (these keep a dependency; re-detection will show it)
        ptext = _read_text(repo / provider_file)
        ppkg = op["provider"].rsplit(".", 1)[0]
        same_pkg = {t.rsplit(".", 1)[-1] for t, q in self.type_pkg.items() if q == ppkg and self.top.get(t) == t}
        used = set(re.findall(r"\b[A-Z]\w*", " ".join(sigs)))
        imports = []
        for ln in ptext.split("\n"):
            m = re.match(r"\s*import\s+(?!static)([\w.]+?)(\.\*)?\s*;", ln)
            if not m:
                continue
            if m.group(2):                                  # wildcard: keep, it may provide a used name
                imports.append(ln.strip())
            elif m.group(1).rsplit(".", 1)[-1] in used:     # only types the signatures name
                imports.append(ln.strip())
        imports += [f"import {ppkg}.{n};" for n in sorted(used & same_pkg) if ppkg != pkg]
        imports = [i for i in dict.fromkeys(imports) if not i.startswith(f"import {pkg}.{simple};")]
        body = [f"package {pkg};", ""] + imports + ([""] if imports else []) + [
                f"/** Operations of {op['provider'].rsplit('.', 1)[-1]} used by "
                f"{op['client'].rsplit('.', 1)[-1]} (extracted to invert the dependency). */",
                f"public interface {simple} {{"] + [f"    {s}" for s in sigs] + ["}", ""]
        self._write(repo / path, body)
        res.created.append(path)
        res.created_types.append(iface)
        # provider implements the interface (with the provider's type parameters, if it has any)
        p = repo / provider_file
        lines = self._read(p)
        pname = op["provider"].rsplit(".", 1)[-1]
        i = self._decl_line(lines, int(self.type_line.get(op["provider"], 1)) - 1, pname, "type")
        tp_full, tp_names = "", ""
        if i is not None:
            j0 = i
            while j0 < len(lines) and "{" not in lines[j0]:
                j0 += 1
            tp_full, tp_names = self._type_params(" ".join(lines[i: j0 + 1]), pname)
        if tp_full:
            body_text = "\n".join(body).replace(f"public interface {simple} {{", f"public interface {simple}{tp_full} {{")
            _write_text(repo / path, body_text)
        iface_ref = iface + tp_names
        if i is not None:
            j = i
            while j < len(lines) and "{" not in lines[j]:
                j += 1
            if j < len(lines):
                head = " ".join(lines[i: j + 1])
                if re.search(r"\bimplements\b", head):
                    k = next(x for x in range(i, j + 1) if "implements" in lines[x])
                    lines[k] = re.sub(r"\bimplements\b", f"implements {iface_ref},", lines[k], count=1)
                else:
                    lines[j] = lines[j].replace("{", f"implements {iface_ref} {{", 1)
            self._write(p, lines)
            res.changed.add(provider_file)
        # clients use the interface instead of the provider
        for client in clients or [op["client"]]:
            self._use_interface(repo, self.type_file[client], client, op, pname, simple, res)

    def _use_interface(self, repo: Path, client_file: str, client: str, op: dict, pname: str, simple: str,
                       res: ApplyResult) -> None:
        c = repo / client_file
        text = _read_text(c)
        text = re.sub(r"(?<![\w.])(?<!new )" + re.escape(pname) + r"\b(?!\s*\.)", simple, text)
        code = _strip_comments_and_strings(text)
        if not re.search(r"(?<![\w.])" + re.escape(pname) + r"\b", code):      # no static uses left
            text = re.sub(r"^[ \t]*import\s+" + re.escape(op["provider"]) + r"[ \t]*;[ \t]*\n", "", text, flags=re.M)
        else:
            res.notes.append(f"{client} still uses {op['provider']} statically; import kept")
        _write_text(c, text)
        res.changed.add(client_file)

    # ------------------------------------------------------------------ apply

    def apply(self, repo: str | Path, ops: list[dict], checks: list[dict] | None = None) -> ApplyResult:
        """Apply the plan; the rewriter's view of the code is restored afterwards (new classes a plan
        creates belong to that working copy only)."""
        saved = (dict(self.type_file), dict(self.type_pkg), dict(self.top), dict(self.file_root),
                 dict(self.file_pkg), list(self.java_files))
        try:
            return self._apply(repo, ops, checks)
        finally:
            (self.type_file, self.type_pkg, self.top, self.file_root, self.file_pkg, self.java_files) = saved

    def _apply(self, repo: str | Path, ops: list[dict], checks: list[dict] | None = None) -> ApplyResult:
        repo = Path(repo)
        res = ApplyResult()
        edits: dict[str, list] = defaultdict(list)
        checks = checks or [o.get("check", {}) for o in ops]
        for op, chk in zip(ops, checks):
            for e in (chk or {}).get("edits", []):
                if e["edit"] == "make_public":
                    for el in e.get("elements", []):
                        if not str(el).startswith("..."):
                            self.widen(el, edits)
            if op["op"] == "delete_member":
                self.delete(op["member"], edits)
            elif op["op"] == "remove_unused_import":
                f = self.type_file.get(op["class"])
                if f:
                    edits[f].append(("remove_import", 10 ** 9, op["import"], ""))
        # methods behind an extracted interface implement a public interface method: they must be public
        for op in ops:
            if op["op"] == "extract_interface":
                for m in op.get("methods", []):
                    if self.member_lines.get(m) and self._member_visibility(m) != "public":
                        self.widen(m, edits)
        # moved classes used from other packages must be public
        for op in ops:
            if op["op"] == "move_class" and self._type_visibility(op["class"]) != "public":
                self.widen(op["class"], edits)
        for file, fe in edits.items():
            self._apply_line_edits(repo, file, fe, res)
        # one interface per provider and client package: merge the methods of all its clients
        merged: dict[str, dict] = {}
        clients: dict[str, list[str]] = defaultdict(list)
        for op in ops:
            if op["op"] == "extract_interface":
                k = interface_name(op)
                if k in merged:
                    merged[k]["methods"] = sorted(set(merged[k]["methods"]) | set(op.get("methods", [])))
                else:
                    merged[k] = {**op, "methods": list(op.get("methods", []))}
                clients[k].append(op["client"])
        for k, op in merged.items():
            self._extract_interface(op, repo, res, clients[k])
        for op in ops:                         # static members move after the line edits (found by declaration)
            if op["op"] == "move_member" and op.get("instance"):
                self._move_instance_methods(repo, op, res)
            elif op["op"] == "move_member":
                self._move_members(repo, op, res)
        moves = [o for o in ops if o["op"] == "move_class"]
        for o in list(moves):                  # test classes move with the class they test
            for t in o.get("tests", []):
                if t in self.type_file and self.type_pkg.get(t) == o["from_package"]:
                    moves.append({"op": "move_class", "class": t, "from_package": o["from_package"],
                                  "to_package": o["to_package"]})
        if moves:
            self._apply_moves(repo, moves, res)
        return res

    # ------------------------------------------------------------------ move static members

    def _statics_of(self, cls: str) -> set[str]:
        if not hasattr(self, "_statics"):
            m = self.model.members
            st = m[m["static"].astype(str).str.lower().isin(["true", "1"]) & m["kind"].isin(["method", "field"])]
            self._statics: dict[str, set[str]] = defaultdict(set)
            for owner, name in zip(st["owner"], st["name"]):
                self._statics[owner].add(name)
        return self._statics.get(cls, set())

    @staticmethod
    def _member_span(text: str, lines: list[str], decl: int, kind: str) -> tuple[int, int]:
        """First and last line (0-based) of the member declared on line ``decl`` (comments and annotations above
        included); the end is found by matching braces outside strings and comments."""
        offs = [0]
        for ln in lines:
            offs.append(offs[-1] + len(ln) + 1)
        i, n, depth, opened = offs[decl], len(text), 0, False
        end = n - 1
        while i < n:
            c = text[i]
            if text.startswith("//", i):
                j = text.find("\n", i)
                i = n if j == -1 else j
                continue
            if text.startswith("/*", i):
                j = text.find("*/", i + 2)
                i = n if j == -1 else j + 2
                continue
            if text.startswith('"""', i):
                j = text.find('"""', i + 3)
                i = n if j == -1 else j + 3
                continue
            if c in "\"'":
                j = i + 1
                while j < n and text[j] != c and text[j] != "\n":
                    j += 2 if text[j] == "\\" else 1
                i = j + 1
                continue
            if c == "{":
                depth += 1
                opened = True
            elif c == "}":
                depth -= 1
                if depth == 0 and opened and kind == "method":
                    end = i
                    break
            elif c == ";" and depth == 0 and (kind == "field" or not opened):
                end = i
                break
            i += 1
        last = next(k for k in range(len(offs) - 1) if offs[k + 1] > end)
        first = decl
        while first > 0 and (lines[first - 1].strip().startswith(("*", "/**", "@", "//")) or
                             lines[first - 1].strip() == "*/"):
            first -= 1
        return first, last

    def _new_holder(self, repo: Path, op: dict, res: ApplyResult) -> None:
        """Create the (empty) constants class a ``new_class`` member move pastes into."""
        src, dst = op["from_class"], op["to_class"]
        sf = self.type_file.get(src)
        if not sf or (dst in self.type_file and (repo / self.type_file[dst]).exists()):
            return
        pkg, simple = dst.rsplit(".", 1)
        path = posixpath.join(posixpath.dirname(sf), simple + ".java")
        body = [f"package {pkg};", "", f"/** Constants shared by {src.rsplit('.', 1)[-1]} and its users "
                f"(moved here so that they no longer depend on each other). */",
                f"public final class {simple} {{", "", f"    private {simple}() {{", "    }", "}", ""]
        self._write(repo / path, body)
        res.created.append(path)
        res.created_types.append(dst)
        self.type_file[dst], self.type_pkg[dst], self.top[dst] = path, pkg, dst
        self.file_root[path] = self.file_root.get(sf, "")
        self.file_pkg[path] = pkg
        if path not in self.java_files:
            self.java_files = list(self.java_files) + [path]

    def _aliases(self, repo: Path, op: dict, decl_blocks: list[list[str]]) -> None:
        """Deprecated aliases in the old owner for public constants that moved to a holder class."""
        src, dst = op["from_class"], op["to_class"]
        sf = self.type_file.get(src)
        d_simple = dst.rsplit(".", 1)[-1]
        alias = []
        for blk in decl_blocks:
            for ln in blk:
                m = re.match(r"\s*((?:public|protected)\s+(?:static\s+final|final\s+static)\s+)([\w<>\[\],.? ]+?)\s+(\w+)\s*=", ln)
                if m:
                    alias += ["", "    /** @deprecated moved to {@link " + d_simple + "#" + m.group(3) + "}. */",
                              "    @Deprecated", f"    {m.group(1)}{m.group(2)} {m.group(3)} = {d_simple}.{m.group(3)};"]
        if not alias or not sf:
            return
        lines = _read_text(repo / sf).split("\n")
        close = max(i for i, ln in enumerate(lines) if ln.strip().startswith("}"))
        lines[close:close] = alias
        _write_text(repo / sf, "\n".join(lines))

    def _move_members(self, repo: Path, op: dict, res: ApplyResult) -> None:
        if op.get("new_class"):
            self._new_holder(repo, op, res)
        src, dst = op["from_class"], op["to_class"]
        members = op.get("members", [op["member"]])
        sf, df = self.type_file.get(src), self.type_file.get(dst)
        if not sf or not df or not (repo / sf).exists() or not (repo / df).exists():
            res.notes.append(f"move_member: file of {src} or {dst} not found")
            return
        src_pkg, dst_pkg = self.type_pkg[src], self.type_pkg[dst]
        s_simple, d_simple = src.rsplit(".", 1)[-1], dst.rsplit(".", 1)[-1]
        same_pkg = src_pkg == dst_pkg
        names = {self.member_name[m] for m in members if m in self.member_name}
        fields = {self.member_name[m] for m in members if self.member_kind.get(m) == "field"}
        text = _read_text(repo / sf)
        lines = text.split("\n")
        spans = []
        for m in members:
            name, kind = self.member_name.get(m), self.member_kind.get(m, "method")
            line = self.member_lines.get(m, (None, None))[0]
            pat = re.compile(r"\bstatic\b[^;={]*\b" + re.escape(name) + (r"\s*\(" if kind == "method" else r"\s*(=|;|,)"))
            hits = [i for i, ln in enumerate(lines) if pat.search(ln)]
            if not hits:
                res.notes.append(f"move_member: declaration of {m} not found")
                return
            decl = min(hits, key=lambda i: abs(i - (int(line) - 1 if line == line and line else 0)))
            spans.append(self._member_span(text, lines, decl, kind))
        spans = sorted(set(spans))
        merged = []
        for a_, b_ in spans:
            if merged and a_ <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b_))
            else:
                merged.append((a_, b_))
        blocks = [lines[a_: b_ + 1] for a_, b_ in merged]
        for a_, b_ in reversed(merged):
            del lines[a_: b_ + 1]
        # visibility of the moved members and qualification of what stays behind
        stay = self._statics_of(src) - names
        moved_lines = []
        for blk in blocks:
            out = []
            for ln in blk:
                if any(re.search(r"\b" + re.escape(nm) + r"\b", ln) for nm in names) and re.search(r"\bstatic\b", ln) \
                        and not ln.strip().startswith(("*", "/", "@")):
                    if re.search(r"\bprivate\b", ln):
                        ln = re.sub(r"\bprivate\s+", "" if same_pkg else "public ", ln, count=1)
                    elif not same_pkg and not re.search(r"\bpublic\b", ln):
                        ln = self._make_public(ln)
                for nm in stay:
                    ln = re.sub(r"(?<![\w.$])" + re.escape(nm) + r"(?=\s*\(|\b)", f"{s_simple}.{nm}", ln) \
                        if not ln.strip().startswith(("*", "/")) else ln
                out.append(ln)
            moved_lines += [""] + out
        moved_lines = self._redirect("\n".join(moved_lines), src, dst, names, inside_src=False).split("\n")
        moved_code = _strip_comments_and_strings("\n".join(moved_lines))
        # write the source class (callers inside it now call the destination)
        src_text = "\n".join(lines)
        src_text = self._redirect(src_text, src, dst, names, inside_src=True, fields=fields)
        if not same_pkg and re.search(r"(?<![\w.$])" + re.escape(d_simple) + r"\.", _strip_comments_and_strings(src_text)) \
                and not _imports(src_text, dst) and not _imports_simple(src_text, d_simple):
            src_text = _add_imports(src_text, [dst])
        _write_text(repo / sf, "\n".join(_drop_unused_imports(src_text.split("\n"))))
        res.changed.add(sf)
        # paste into the destination class with the imports the moved code needs
        dtext = self._redirect(_read_text(repo / df), src, dst, names, inside_src=False)
        dtext = re.sub(r"(?<![\w.$])" + re.escape(d_simple) + r"\.(?=(" + "|".join(map(re.escape, names)) + r")\b)",
                       "", dtext) if names else dtext
        dl = dtext.split("\n")
        close = max(i for i, ln in enumerate(dl) if ln.strip().startswith("}"))
        dl[close:close] = moved_lines
        dtext = "\n".join(dl)
        need = []
        for m_ in re.finditer(r"^\s*import\s+(static\s+)?([\w.]+)\.(\w+|\*)\s*;", text, re.M):
            simple = m_.group(3)
            fq = f"{'static ' if m_.group(1) else ''}{m_.group(2)}.{simple}"
            if simple != "*" and re.search(r"(?<![\w$])" + re.escape(simple) + r"\b", moved_code) \
                    and not re.search(r"^\s*import\s+" + re.escape(fq) + r"\s*;", dtext, re.M):
                if m_.group(1) or not _imports_simple(dtext, simple):
                    need.append(fq)
        if not same_pkg:
            for t_, p_ in self.type_pkg.items():
                if p_ == src_pkg and self.top.get(t_) == t_:
                    simple = t_.rsplit(".", 1)[-1]
                    if re.search(r"(?<![\w.$])" + re.escape(simple) + r"\b", moved_code) and not _imports(dtext, t_) \
                            and not _imports_simple(dtext, simple):
                        need.append(t_)
        if need:
            dtext = _add_imports(dtext, sorted(set(need)))
        _write_text(repo / df, dtext)
        res.changed.add(df)
        # every other file that calls the moved members (subclasses may use them unqualified)
        sub_files = set()
        todo = [src]
        while todo:
            for sub in self.subtypes.get(todo.pop(), ()):
                if self.type_file.get(sub) and self.type_file[sub] not in sub_files:
                    sub_files.add(self.type_file[sub])
                    todo.append(sub)
        for f in self.java_files:
            if f in (sf, df):
                continue
            path = repo / f
            if not path.exists():
                continue
            t0 = _read_text(path)
            if s_simple not in t0 and f not in sub_files:
                continue
            t1 = self._redirect(t0, src, dst, names, inside_src=f in sub_files, fields=fields)
            if t1 != t0:
                pkg = self.file_pkg.get(f, "")
                if pkg != dst_pkg and re.search(r"(?<![\w.$])" + re.escape(d_simple) + r"\.",
                                                _strip_comments_and_strings(t1)) \
                        and not _imports(t1, dst) and not _imports_simple(t1, d_simple):
                    t1 = _add_imports(t1, [dst])
                _write_text(path, "\n".join(_drop_unused_imports(t1.split("\n"))))
                res.changed.add(f)
        if op.get("keep_alias"):
            self._aliases(repo, op, blocks)
        res.notes.append(f"moved {len(members)} static members of {src} to {dst}")

    def _move_instance_methods(self, repo: Path, op: dict, res: ApplyResult) -> None:
        """Move Method: instance methods of ``from_class`` that take a ``to_class`` parameter become instance
        methods of ``to_class``; the parameter becomes ``this`` and callers ``x.m(a, t)`` become ``t.m(a)``.

        A call is rewritten only where the receiver is a plain variable declared with the old class as its type
        in that file; any other call is left unchanged, so the compiler reports it and the verification drops
        the step instead of silently changing behaviour."""
        src, dst = op["from_class"], op["to_class"]
        members = op.get("members", [op["member"]])
        sf, df = self.type_file.get(src), self.type_file.get(dst)
        if not sf or not df or not (repo / sf).exists() or not (repo / df).exists():
            res.notes.append(f"move_method: file of {src} or {dst} not found")
            return
        s_simple, d_simple = src.rsplit(".", 1)[-1], dst.rsplit(".", 1)[-1]
        same_pkg = self.type_pkg[src] == self.type_pkg[dst]
        text = _read_text(repo / sf)
        lines = text.split("\n")
        spans, info = [], {}
        for m in members:
            name = self.member_name.get(m) or m.split("#", 1)[1].split("(")[0]
            line = self.member_lines.get(m, (None, None))[0]
            pat = re.compile(r"^(?!\s*(return|new|throw|else|if|while|for)\b)[^=;.]*[\w>\]]\s+" + re.escape(name) + r"\s*\(")
            hits = [i for i, ln in enumerate(lines) if pat.search(ln) and not ln.strip().startswith(("*", "//"))]
            if not hits:
                res.notes.append(f"move_method: declaration of {m} not found")
                return
            decl = min(hits, key=lambda i: abs(i - (int(line) - 1 if line == line and line else 0)))
            a_, b_ = self._member_span(text, lines, decl, "method")
            spans.append((a_, b_))
            info[(a_, b_)] = (m, name, decl)
        stay = self._statics_of(src)
        blocks = []
        for a_, b_ in sorted(spans, reverse=True):
            m, name, decl = info[(a_, b_)]
            blk = "\n".join(lines[a_: b_ + 1])
            k = op.get("param_index", {}).get(m)
            start = blk.find("(", blk.find(name, sum(len(x) + 1 for x in lines[a_:decl])))
            end = _matching(blk, start)
            if start < 0 or end < 0 or k is None:
                res.notes.append(f"move_method: signature of {m} not understood")
                return
            params = _split_args(blk[start + 1:end])
            if k >= len(params):
                res.notes.append(f"move_method: parameter of {m} not found")
                return
            pname = params[k].split()[-1].replace("...", "").strip()
            rest = [x for i, x in enumerate(params) if i != k]
            head = blk[:start + 1] + ", ".join(x.strip() for x in rest) + blk[end:blk.find("{", end) + 1]
            body = blk[blk.find("{", end) + 1:]
            body = re.sub(r"(?<![\w.$])" + re.escape(pname) + r"\b(?!\s*\()", "this", body)
            for nm in stay:
                body = re.sub(r"(?<![\w.$])" + re.escape(nm) + r"(?=\s*\(|\b)", f"{s_simple}.{nm}", body)
            hl = head.split("\n")
            for j, ln in enumerate(hl):
                if re.search(r"\b" + re.escape(name) + r"\s*\(", ln):
                    if not same_pkg or re.search(r"\bprivate\b", ln):
                        hl[j] = self._make_public(ln)
                    break
            blocks.append("\n".join(hl) + body)
            del lines[a_: b_ + 1]
        src_text = "\n".join(lines)
        _write_text(repo / sf, "\n".join(_drop_unused_imports(src_text.split("\n"))))
        res.changed.add(sf)
        moved = "\n\n".join(reversed(blocks))
        moved_code = _strip_comments_and_strings(moved)
        dtext = _read_text(repo / df)
        dl = dtext.split("\n")
        close = max(i for i, ln in enumerate(dl) if ln.strip().startswith("}"))
        dl[close:close] = [""] + moved.split("\n")
        dtext = "\n".join(dl)
        need = []
        for m_ in re.finditer(r"^\s*import\s+(static\s+)?([\w.]+)\.(\w+|\*)\s*;", text, re.M):
            simple = m_.group(3)
            fq = f"{'static ' if m_.group(1) else ''}{m_.group(2)}.{simple}"
            if simple != "*" and re.search(r"(?<![\w$])" + re.escape(simple) + r"\b", moved_code) \
                    and not _imports_simple(dtext, simple) and fq != dst:
                need.append(fq)
        if not same_pkg:
            for t_, p_ in self.type_pkg.items():
                if p_ == self.type_pkg[src] and self.top.get(t_) == t_ and t_ != dst:
                    simple = t_.rsplit(".", 1)[-1]
                    if re.search(r"(?<![\w.$])" + re.escape(simple) + r"\b", moved_code) and not _imports(dtext, t_) \
                            and not _imports_simple(dtext, simple):
                        need.append(t_)
        if need:
            dtext = _add_imports(dtext, sorted(set(need)))
        _write_text(repo / df, dtext)
        res.changed.add(df)
        # callers: x.m(a, t, b) -> t.m(a, b) where x is declared as the old class
        names = {self.member_name.get(m) or m.split("#", 1)[1].split("(")[0]: op.get("param_index", {}).get(m)
                 for m in members}
        files = {self.type_file.get(c) for c in op.get("callers", [])} - {None, sf}
        left = 0
        for f in sorted(files):
            path = repo / f
            if not path.exists():
                continue
            t0 = _read_text(path)
            t1, n_left = _rewrite_calls(t0, s_simple, names)
            left += n_left
            if t1 != t0:
                _write_text(path, "\n".join(_drop_unused_imports(t1.split("\n"))))
                res.changed.add(f)
        res.notes.append(f"moved {len(members)} instance methods of {src} to {dst}"
                         + (f"; {left} calls left for the compiler to check" if left else ""))

    @staticmethod
    def _redirect(text: str, src: str, dst: str, names: set[str], inside_src: bool,
                  fields: set[str] | None = None) -> str:
        """Point uses of the moved members to the new class (qualified, static imports, and unqualified uses
        inside the old class)."""
        s_simple, d_simple = src.rsplit(".", 1)[-1], dst.rsplit(".", 1)[-1]
        for nm in sorted(names, key=len, reverse=True):
            n_ = re.escape(nm)
            text = re.sub(r"(?<![\w$])" + re.escape(src) + r"\." + n_ + r"\b", f"{dst}.{nm}", text)
            text = re.sub(r"^(\s*import\s+static\s+)" + re.escape(src) + r"\." + n_ + r"\s*;",
                          r"\g<1>" + dst + "." + nm + ";", text, flags=re.M)
            text = re.sub(r"(?<![\w.$])" + re.escape(s_simple) + r"\." + n_ + r"\b", f"{d_simple}.{nm}", text)
            if inside_src:
                out = []
                for ln in text.split("\n"):
                    if not ln.lstrip().startswith(("*", "//", "/*", "import")):
                        ln = re.sub(r"(?<![\w.$])" + n_ + r"(?=\s*\()", f"{d_simple}.{nm}", ln)
                        if nm in (fields or ()):
                            ln = re.sub(r"(?<![\w.$\"])" + n_ + r"\b(?!\s*\()", f"{d_simple}.{nm}", ln)
                    out.append(ln)
                text = "\n".join(out)
            elif re.search(r"^\s*import\s+static\s+" + re.escape(src) + r"\.\*\s*;", text, re.M) and \
                    re.search(r"(?<![\w.$])" + n_ + r"\b", _strip_comments_and_strings(text)):
                text = _add_imports(text, [f"static {dst}.{nm}"])
        return text

    def _member_visibility(self, m: str) -> str:
        if not hasattr(self, "_mvis"):
            mm = self.model.members
            self._mvis = dict(zip(mm["member"], mm["visibility"]))
        return str(self._mvis.get(m, "public"))

    @staticmethod
    def _type_params(head: str, name: str) -> tuple[str, str]:
        """Type parameters declared after ``name`` in a class header: (with bounds, names only)."""
        m = re.search(r"\b" + re.escape(name) + r"\s*<", head)
        if not m:
            return "", ""
        i, depth = m.end() - 1, 0
        for j in range(i, len(head)):
            if head[j] == "<":
                depth += 1
            elif head[j] == ">":
                depth -= 1
                if depth == 0:
                    full = head[i: j + 1]
                    parts, d, cur = [], 0, ""
                    for ch in full[1:-1]:
                        if ch == "<":
                            d += 1
                        elif ch == ">":
                            d -= 1
                        if ch == "," and d == 0:
                            parts.append(cur)
                            cur = ""
                        else:
                            cur += ch
                    parts.append(cur)
                    names = [re.match(r"\s*(\w+)", x_).group(1) for x_ in parts if re.match(r"\s*(\w+)", x_)]
                    return full, "<" + ", ".join(names) + ">"
        return "", ""

    def _type_visibility(self, cls: str) -> str:
        t = self.model.types
        v = t.loc[t["type"] == cls, "visibility"]
        return str(v.iloc[0]) if len(v) else "public"

    def _apply_moves(self, repo: Path, moves: list[dict], res: ApplyResult) -> None:
        rename = {o["class"]: f"{o['to_package']}.{o['class'].rsplit('.', 1)[-1]}" for o in moves}
        old_pkg = {o["class"]: o["from_package"] for o in moves}
        # 1. move files and change the package line
        current = {f: f for f in self.java_files}
        for o in moves:
            src = self.type_file[o["class"]]
            dst = self.new_file(o["class"], o["to_package"])
            sp, dp = repo / src, repo / dst
            if not sp.exists():
                res.notes.append(f"file not found: {src}")
                continue
            text = _read_text(sp)
            text = re.sub(r"^(\s*package\s+)" + re.escape(o["from_package"]) + r"(\s*;)",
                          r"\g<1>" + o["to_package"] + r"\g<2>", text, count=1, flags=re.M)
            dp.parent.mkdir(parents=True, exist_ok=True)
            _write_text(dp, text)
            sp.unlink()
            res.moved[src] = dst
            current[src] = dst
            res.changed.add(dst)
        file_pkg = {current[f]: p for f, p in self.file_pkg.items() if f in current}
        back = {v: k for k, v in current.items()}
        for o in moves:
            file_pkg[current.get(self.type_file[o["class"]], "")] = o["to_package"]
        moved_simple = {c: c.rsplit(".", 1)[-1] for c in rename}
        remaining = defaultdict(set)          # old package -> simple names of classes that stay
        for t, p in self.type_pkg.items():
            if self.top.get(t) == t and t not in rename:
                remaining[p].add(t.rsplit(".", 1)[-1])
        # 2. rewrite every Java file
        fq = sorted(rename, key=len, reverse=True)
        fq_re = re.compile(r"(?<![\w.])(" + "|".join(re.escape(c) for c in fq) + r")(?![\w])")
        for f in set(current.values()) | set(res.created):
            path = repo / f
            if not path.exists():
                continue
            text = _read_text(path)
            new = fq_re.sub(lambda m: rename[m.group(1)], text)
            pkg = file_pkg.get(f, "")
            orig_pkg = self.file_pkg.get(back.get(f, f), pkg)
            body = _strip_comments_and_strings(new)
            add = []
            for c, simple in moved_simple.items():
                wildcard = re.search(r"^\s*import\s+" + re.escape(old_pkg[c]) + r"\.\*\s*;", new, re.M)
                if (old_pkg[c] in (pkg, orig_pkg) or wildcard) and rename[c].rsplit(".", 1)[0] != pkg and \
                        re.search(r"(?<![\w.$])" + re.escape(simple) + r"\b", body) and not _imports(new, rename[c]) \
                        and not _imports_simple(new, simple):
                    add.append(rename[c])
            for c, simple in moved_simple.items():
                if file_pkg.get(current.get(self.type_file[c], ""), "") == pkg and f == current.get(self.type_file[c]):
                    for other in sorted(remaining.get(old_pkg[c], ())):
                        if re.search(r"(?<![\w.$])" + re.escape(other) + r"\b", body) and pkg != old_pkg[c] \
                                and not _imports_simple(new, other):
                            name = f"{old_pkg[c]}.{other}"
                            if not _imports(new, name):
                                add.append(name)
            if add:
                new = _add_imports(new, sorted(set(add)))
            if new != text:
                _write_text(path, new)
                res.changed.add(f)
        # 3. wiring files (service registrations, Spring, XML)
        for wf in self.wiring_files:
            p = repo / wf
            if not p.exists():
                continue
            text = _read_text(p)
            new = fq_re.sub(lambda m: rename[m.group(1)], text)
            if new != text:
                _write_text(p, new)
                res.changed.add(wf)
            base = p.name
            if "/META-INF/services/" in "/" + wf and base in rename:     # service interface file name
                q = p.with_name(rename[base])
                p.rename(q)
                res.moved[wf] = str(Path(wf).with_name(rename[base]))
        # 4. other text resources naming the classes (properties, YAML, templates, ...)
        for rf in self._resource_files(repo):
            if rf in self.wiring_files:
                continue
            p = repo / rf
            try:
                text = _read_text(p)
            except (OSError, UnicodeDecodeError):
                continue
            if not any(c in text for c in rename):
                continue
            new = fq_re.sub(lambda m: rename[m.group(1)], text)
            if new != text:
                _write_text(p, new)
                res.changed.add(rf)
        # 5. OSGi bundles: a new package next to an explicitly exported one is exported too
        self._export_new_packages(repo, moves, res)
        res.notes += [f"moved {c} -> {n}" for c, n in rename.items()]

    RESOURCE_EXT = {".properties", ".yaml", ".yml", ".json", ".conf", ".cfg", ".ftl", ".vm", ".jsp", ".tag",
                    ".xml", ".xsd", ".tld", ".factories", ".imports", ".groovy", ".kts", ".gradle"}
    SKIP_DIRS = {".git", "target", "build", "out", "bin", "node_modules", ".gradle", ".idea", ".mvn"}

    def _resource_files(self, repo: Path) -> list[str]:
        """Text files outside Java code that may name classes (cached per working copy)."""
        cache = self.__dict__.setdefault("_res_cache", {})
        key = str(repo)
        if key not in cache:
            import os
            out = []
            for dp, dns, fns in os.walk(repo):
                dns[:] = [d for d in dns if d not in self.SKIP_DIRS and not d.startswith(".")]
                for fn in fns:
                    if Path(fn).suffix in self.RESOURCE_EXT or fn == "MANIFEST.MF" or fn.endswith(".bnd"):
                        full = Path(dp) / fn
                        if full.stat().st_size < 2_000_000:
                            out.append(full.relative_to(repo).as_posix())
            cache[key] = out
        return cache[key]

    def _export_new_packages(self, repo: Path, moves: list[dict], res: ApplyResult) -> None:
        existing = set(self.type_pkg.values())
        pairs = {(o["from_package"], o["to_package"]) for o in moves if o["to_package"] not in existing}
        if not pairs:
            return
        for rf in self._resource_files(repo):
            name = Path(rf).name
            if not (name in ("pom.xml", "MANIFEST.MF") or name.endswith(".bnd")):
                continue
            p = repo / rf
            text = _read_text(p)
            if "Export-Package" not in text:
                continue
            new = _export_packages(text, pairs, xml=name == "pom.xml")
            if new != text:
                _write_text(p, new)
                res.changed.add(rf)
                res.notes.append(f"exported new packages in {rf}")

    # ------------------------------------------------------------------ compatibility stubs
    def stubbable(self, cls: str) -> bool:
        from ..plan.api import api_index
        return api_index(self.model).stubbable(cls)

    def compat_stubs(self, repo: str | Path, ops: list[dict], res: ApplyResult) -> dict[str, str]:
        """Deprecated stubs at the old place of moved public types (path in the repository -> source).

        A stub keeps the old name: ``@Deprecated public class Old extends new.Old`` with constructors that
        forward to the moved class, or ``@Deprecated public interface Old extends new.Old``. Static members
        and member types stay reachable through the old name; code that implements or extends the old type
        keeps compiling. Not covered: code that assigns an object typed as the new class to a variable of the
        old type. Stubs are meant for one release and are delivered separately (compat.patch)."""
        repo = Path(repo)
        out: dict[str, str] = {}
        for o in ops:
            if o.get("op") != "move_class" or not self.stubbable(o["class"]):
                continue
            old_file = self.type_file.get(o["class"])
            new_file = res.moved.get(old_file)
            if not old_file or not new_file or not (repo / new_file).exists() or (repo / old_file).exists():
                continue
            text = _read_text(repo / new_file)
            stub = _stub_source(text, o["class"], f"{o['to_package']}.{o['class'].rsplit('.', 1)[-1]}",
                                o["from_package"], o["to_package"])
            if stub:
                out[old_file] = stub
        return out

    def files_after(self, res: ApplyResult) -> list[str]:
        out = [res.moved.get(f, f) for f in self.java_files]
        return out + [c for c in res.created if c.endswith(".java")]


_HEAD = re.compile(r"^[ \t]*((?:@[\w.]+(?:\([^)]*\))?\s+)*)((?:(?:public|protected|private|abstract|static|final|"
                   r"sealed|non-sealed|strictfp)\s+)*)(class|interface)\s+(\w+)", re.M)


def _stub_source(text: str, old_fqn: str, new_fqn: str, old_pkg: str, new_pkg: str) -> str | None:
    """Source of a deprecated stub for a moved top-level class or interface, or None when it cannot be made."""
    simple = old_fqn.rsplit(".", 1)[-1]
    body = _strip_comments_and_strings(text)
    m = next((x for x in _HEAD.finditer(body) if x.group(4) == simple), None)
    if not m or "sealed" in m.group(2).split() and "non-sealed" not in m.group(2) or "final" in m.group(2).split():
        return None
    kind = m.group(3)
    brace = body.find("{", m.end())
    if brace < 0:
        return None
    head = body[m.start():brace]
    tp_full, tp_names = Rewriter._type_params(head, simple)
    imports = re.findall(r"^\s*import\s+(?:static\s+)?[\w.*]+\s*;", text, re.M)
    lines = [f"package {old_pkg};", ""]
    lines += [i.strip() for i in imports]
    if new_pkg != old_pkg:
        lines.append(f"import {new_pkg}.*;")
    lines += ["", "/**", f" * Moved to {{@link {new_fqn}}}.", " *",
              f" * @deprecated use {{@link {new_fqn}}}; this stub keeps existing code compiling and will be",
              " *             removed in a later release.", " */", "@Deprecated"]
    if kind == "interface":
        lines.append(f"public interface {simple}{tp_full} extends {new_fqn}{tp_names} {{")
    else:
        abstract = "abstract " if "abstract" in m.group(2).split() else ""
        lines.append(f"public {abstract}class {simple}{tp_full} extends {new_fqn}{tp_names} {{")
        end = _close(body, brace, "{", "}")
        inner = body[brace + 1:end]
        depth, i, ctors = 0, 0, []
        while i < len(inner):                       # constructors at the top level of the class body
            ch = inner[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif depth == 0:
                cm = re.match(r"((?:public|protected)\s+)(?:<[^>]*>\s*)?" + re.escape(simple) + r"\s*\(", inner[i:])
                if cm and (i == 0 or not (inner[i - 1].isalnum() or inner[i - 1] in "_$.")):
                    p0 = i + cm.end() - 1
                    p1 = _close(inner, p0, "(", ")")
                    params = inner[p0 + 1:p1]
                    rest = inner[p1 + 1:]
                    th = re.match(r"\s*(throws\s+[\w.,\s<>]+?)\s*\{", rest)
                    names = []
                    for prm in _split_args(params):
                        prm = prm.strip()
                        if prm:
                            names.append(re.findall(r"[\w$]+", prm)[-1])
                    ctors.append(f"    {cm.group(1).strip()} {simple}({' '.join(params.split())})"
                                 f"{' ' + th.group(1).strip() if th else ''} {{\n        super({', '.join(names)});\n    }}")
                    i = p1
            i += 1
        lines += ctors
    lines.append("}")
    return "\n".join(lines) + "\n"


def _export_packages(text: str, pairs: set[tuple[str, str]], xml: bool) -> str:
    """Add each new package before its old package in Export-Package lists that name the old one explicitly
    (a wildcard such as ``org.a.*`` already covers sub-packages)."""
    if xml:
        blocks = [(m.start(1), m.end(1)) for m in re.finditer(r"<Export-Package>(.*?)</Export-Package>", text, re.S)]
    else:
        blocks = [(m.start(1), m.end(1)) for m in
                  re.finditer(r"^Export-Package:(.*?)(?=^\S|\Z)", text, re.S | re.M)]
    for a, b in reversed(blocks):
        block = text[a:b]
        flat = re.sub(r"\\\n|\n ", "", block)
        for old, new in sorted(pairs):
            if re.search(r"(?<![\w.])" + re.escape(new) + r"(?![\w])", flat):
                continue
            if any(new.startswith(w[:-1]) for w in re.findall(r"[\w.]+\.\*", flat)):
                continue
            block = re.sub(r"(?<![\w.!])(" + re.escape(old) + r")(?![\w.])", new + r",\1", block, count=1)
        text = text[:a] + block + text[b:]
    return text


def _close(text: str, start: int, op: str, cl: str) -> int:
    """Index of the bracket that closes the one at ``start`` in code without comments and strings."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == op:
            depth += 1
        elif text[i] == cl:
            depth -= 1
            if depth == 0:
                return i
    return len(text)


def _imports(text: str, fqn: str) -> bool:
    return re.search(r"^\s*import\s+" + re.escape(fqn) + r"\s*;", text, re.M) is not None


def _read_text(path: Path) -> str:
    """File content with its line endings unchanged (CRLF files stay CRLF)."""
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        return f.read()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if "\r\n" in text:                       # keep CRLF files consistent (new lines are added with \n)
        text = text.replace("\r\n", "\n").replace("\n", "\r\n")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


DOC_TAGS = r"(\{@link(?:plain)?\s+|@see\s+|@throws\s+|@exception\s+|\{@value\s+)"


def _qualify_doc_references(lines: list[str], fqn: str) -> list[str]:
    """Javadoc references to a class whose import was removed (``{@link Name}``, ``@see Name``, ...) are
    written with the qualified name: the import was only used by the documentation, which must still
    resolve (javadoc and doclint fail on unknown names)."""
    simple = fqn.rsplit(".", 1)[-1]
    pat = re.compile(DOC_TAGS + re.escape(simple) + r"(?=[\s#}(.,]|$)")
    out, in_doc = [], False
    for ln in lines:
        s = ln.strip()
        if s.startswith("/*"):
            in_doc = True
        if in_doc or s.startswith("*") or s.startswith("//"):
            ln = pat.sub(lambda m: m.group(1) + fqn, ln)
        if "*/" in s:
            in_doc = False
        out.append(ln)
    return out


def _drop_unused_imports(lines: list[str]) -> list[str]:
    """Remove single-type imports whose simple name is no longer used in the code."""
    code = _strip_comments_and_strings("\n".join(lines))
    out = []
    for ln in lines:
        m = re.match(r"\s*import\s+(?!static\b)[\w.]+\.(\w+)\s*;\s*$", ln)
        if m and not re.search(r"(?<![\w$])" + re.escape(m.group(1)) + r"\b", code):
            continue
        out.append(ln)
    return out


def _imports_simple(text: str, simple: str) -> bool:
    """The file already imports a type with this simple name (that import shadows same-package types)."""
    return re.search(r"^\s*import\s+(?!static\b)[\w.]+\." + re.escape(simple) + r"\s*;", text, re.M) is not None


def _add_imports(text: str, names: list[str]) -> str:
    lines = text.split("\n")
    idx = None
    for i, ln in enumerate(lines):
        if re.match(r"\s*import\s", ln):
            idx = i
    if idx is None:
        for i, ln in enumerate(lines):
            if re.match(r"\s*package\s", ln):
                idx = i
                lines.insert(i + 1, "")
                idx = i + 1
                break
    ins = [f"import {n};" for n in names]
    if idx is None:
        return "\n".join(ins + lines)
    lines[idx + 1: idx + 1] = ins
    return "\n".join(lines)


def _strip_comments_and_strings(text: str) -> str:
    """Code without comments, string/char literals, and package/import lines (one pass, text blocks too)."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j == -1 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j == -1 else j + 2
            out.append(" ")
        elif text.startswith('"""', i):
            j = text.find('"""', i + 3)
            i = n if j == -1 else j + 3
            out.append('""')
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            out.append(c + c)
        else:
            out.append(c)
            i += 1
    return re.sub(r"^\s*(package|import)\s[^;]*;", " ", "".join(out), flags=re.M)


def openrewrite_recipe(ops: list[dict], name: str = "dsarp.Plan") -> str:
    """OpenRewrite recipe (rewrite.yml) that applies the class moves of a plan."""
    lines = ["---", "type: specs.openrewrite.org/v1beta/recipe", f"name: {name}",
             "displayName: DSARP refactoring plan (class moves)", "recipeList:"]
    for o in ops:
        if o["op"] == "move_class":
            new = f"{o['to_package']}.{o['class'].rsplit('.', 1)[-1]}"
            lines += ["  - org.openrewrite.java.ChangeType:",
                      f"      oldFullyQualifiedTypeName: {o['class']}",
                      f"      newFullyQualifiedTypeName: {new}"]
    return "\n".join(lines) + "\n"


def _matching(text: str, start: int) -> int:
    """Index of the parenthesis that closes the one at ``start`` (-1 if none)."""
    if start < 0 or start >= len(text) or text[start] != "(":
        return -1
    depth, i = 0, start
    while i < len(text):
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < len(text) and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _split_args(s: str) -> list[str]:
    """Split an argument or parameter list at top-level commas."""
    out, cur, depth = [], "", 0
    i = 0
    while i < len(s):
        c = s[i]
        if c in "\"'":
            j = i + 1
            while j < len(s) and s[j] != c:
                j += 2 if s[j] == "\\" else 1
            cur += s[i:j + 1]
            i = j + 1
            continue
        if c in "(<[{":
            depth += 1
        elif c in ")>]}":
            depth -= 1
        if c == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += c
        i += 1
    if cur.strip():
        out.append(cur)
    return [x.strip() for x in out]


def _rewrite_calls(text: str, cls_simple: str, names: dict[str, int]) -> tuple[str, int]:
    """Rewrite ``x.m(a, t, b)`` to ``t.m(a, b)`` for variables ``x`` declared as ``cls_simple`` in ``text``.

    Returns the new text and the number of calls of these names that were not rewritten."""
    declared = set(re.findall(r"\b" + re.escape(cls_simple) + r"(?:<[^;(){}]*?>)?\s+(\w+)\s*[;=,)]", text))
    left = 0
    for name, k in names.items():
        if k is None:
            continue
        pos = 0
        pat = re.compile(r"(?<![\w$.])(\w+)\s*\.\s*" + re.escape(name) + r"\s*\(")
        while True:
            m = pat.search(text, pos)
            if not m:
                break
            start = text.find("(", m.end() - 1)
            end = _matching(text, start)
            if m.group(1) not in declared or end < 0:
                left += 1
                pos = m.end()
                continue
            args = _split_args(text[start + 1:end])
            if k >= len(args):
                left += 1
                pos = m.end()
                continue
            t_expr = args[k]
            if not re.fullmatch(r"[\w.$]+", t_expr):
                t_expr = f"({t_expr})"
            rest = [a for i, a in enumerate(args) if i != k]
            new = f"{t_expr}.{name}({', '.join(rest)})"
            text = text[:m.start()] + new + text[end + 1:]
            pos = m.start() + len(new)
    return text, left

