"""Generate the API reference (``docs/api/*.md``) from the package docstrings with griffe.

Run from the repository root::

    uv run python docs/scripts/gen_api.py

Every public module listed in ``PAGES`` becomes one page. Objects are taken from
the module's ``__all__`` and rendered with their signature and their numpydoc
sections: classes first, in that order, then the functions and the constants.

The page outline names classes and groups of members, never the members
themselves. A class's members are grouped by the ``# -- <group> ---`` comments
in its source, or into *Properties* and *Methods* when it has none. Members get
headings (and anchors) one level below their group; module-level functions and
constants are marked ``.ignore-header`` so that VitePress leaves them out.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import griffe

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "api"

PAGES = {
    "imzdesk.image": "Images",
    "imzdesk.sidecar": "Sidecar files",
    "imzdesk.optical": "Optical images",
    "imzdesk.spatial": "Transforms",
    "imzdesk.imzml": "Low-level imzML reading",
}


def rst_to_md(text: str) -> str:
    """Convert the reStructuredText roles used in docstrings to Markdown."""
    text = re.sub(r":(?:class|func|meth|attr|mod|data|exc):`~?([^`]+)`", _role, text)
    text = re.sub(r"``([^`]+)``", r"`\1`", text)
    return text


def _role(match: re.Match[str]) -> str:
    target = match.group(1)
    whole = match.group(0)
    shown = target.rsplit(".", 1)[-1] if "~" in whole else target
    return f"`{shown}`"


def anchor(name: str) -> str:
    return name.lower().replace(".", "-")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def heading(level: int, text: str, anchor_id: str, *, outline: bool = True) -> str:
    attrs = f"#{anchor_id}" + ("" if outline else " .ignore-header")
    return f"{'#' * level} {text} {{{attrs}}}"


def signature(obj: griffe.Object) -> str:
    params = []
    star_done = False
    for p in obj.parameters:
        if p.name == "self" or p.name == "cls":
            continue
        kind = p.kind.value if p.kind else ""
        if kind == "keyword-only" and not star_done:
            params.append("*")
            star_done = True
        if kind == "variadic positional":
            star_done = True
            params.append(f"*{p.name}")
            continue
        if kind == "variadic keyword":
            params.append(f"**{p.name}")
            continue
        text = p.name
        if p.annotation is not None:
            text += f": {p.annotation}"
        if p.default is not None:
            text += f" = {p.default}"
        params.append(text)
    returns = f" -> {obj.returns}" if obj.returns is not None else ""
    one_line = f"{obj.name}({', '.join(params)}){returns}"
    if len(one_line) <= 88:
        return one_line
    body = "".join(f"\n    {p}," for p in params)
    return f"{obj.name}({body}\n){returns}"


def render_docstring(obj: griffe.Object, level: int) -> list[str]:
    if obj.docstring is None:
        return []
    out: list[str] = []
    for section in obj.docstring.parsed:
        kind = section.kind.value
        if kind == "text":
            out += [rst_to_md(section.value), ""]
        elif kind in ("parameters", "other parameters", "attributes"):
            title = {"parameters": "Parameters", "other parameters": "Other parameters"}.get(
                kind, "Attributes"
            )
            out += [f"**{title}**", ""]
            for item in section.value:
                ann = f" : `{_type(item.annotation)}`" if item.annotation else ""
                out.append(f"- **`{item.name}`**{ann} — {_flat(item.description)}")
            out.append("")
        elif kind in ("returns", "yields", "receives"):
            out += [f"**{kind.capitalize()}**", ""]
            for item in section.value:
                name = f"**`{item.name}`** : " if item.name else ""
                ann = f"`{_type(item.annotation)}`" if item.annotation else ""
                desc = f" — {_flat(item.description)}" if item.description else ""
                out.append(f"- {name}{ann}{desc}")
            out.append("")
        elif kind in ("raises", "warns"):
            out += [f"**{kind.capitalize()}**", ""]
            for item in section.value:
                out.append(f"- `{_type(item.annotation)}` — {_flat(item.description)}")
            out.append("")
        elif kind == "examples":
            out += ["**Examples**", ""]
            for sub_kind, text in section.value:
                if sub_kind.value == "examples":
                    code = re.sub(r"\s*# doctest: \+SKIP", "", text)
                    out += ["```python", code, "```", ""]
                else:
                    out += [rst_to_md(text), ""]
        elif kind == "notes":
            out += ["::: info Notes", rst_to_md(section.value), ":::", ""]
        elif kind == "admonition":
            out += [f"**{section.title}**", "", rst_to_md(section.value.description), ""]
        elif kind == "see also":
            out += ["**See also**", ""]
            for item in section.value:
                out.append(f"- `{item.name}` — {_flat(item.description)}")
            out.append("")
    return out


def _type(ann: object) -> str:
    """Docstring types are parsed as expressions by griffe; undo its spacing of ``path-like``."""
    return str(ann).replace(" - ", "-")


def _flat(text: str) -> str:
    return rst_to_md(" ".join(text.split()))


def render_function(
    fn: griffe.Function, level: int, owner: str = "", *, outline: bool = True
) -> list[str]:
    labels = set(fn.labels)
    qual = f"{owner}.{fn.name}" if owner else fn.name
    tag = " <Badge type='info' text='classmethod' />" if "classmethod" in labels else ""
    tag += " <Badge type='info' text='staticmethod' />" if "staticmethod" in labels else ""
    out = [heading(level, f"`{qual}()`{tag}", anchor(qual), outline=outline), ""]
    out += ["```python", signature(fn), "```", ""]
    out += render_docstring(fn, level)
    return out


def render_attribute(
    attr: griffe.Attribute, level: int, owner: str = "", *, outline: bool = True
) -> list[str]:
    qual = f"{owner}.{attr.name}" if owner else attr.name
    labels = set(attr.labels)
    tag = " <Badge type='info' text='property' />" if "property" in labels else ""
    out = [heading(level, f"`{qual}`{tag}", anchor(qual), outline=outline), ""]
    ann = attr.annotation if attr.annotation is not None else getattr(attr, "returns", None)
    if ann is not None:
        out += [f"Type: `{ann}`", ""]
    elif attr.value is not None and "property" not in labels:
        out += [f"Value: `{attr.value}`", ""]
    out += render_docstring(attr, level)
    return out


def public_members(cls: griffe.Class) -> list[griffe.Object]:
    members = []
    for name, member in cls.members.items():
        if name.startswith("_") or member.is_alias:
            continue
        if member.is_attribute and "property" not in member.labels and member.docstring is None:
            # pydantic fields and plain attributes are documented in the class docstring
            continue
        members.append(member)
    return members


GROUP_RE = re.compile(r"^\s*# -- (.+?) -+\s*$")


def source_groups(cls: griffe.Class) -> list[tuple[int, str]]:
    """``(line, title)`` of the ``# -- <group> ---`` comments in the class body."""
    lines = cls.lines_collection[cls.filepath] if cls.filepath else []
    out = []
    for no in range(cls.lineno or 0, (cls.endlineno or 0) + 1):
        if 0 < no <= len(lines) and (m := GROUP_RE.match(lines[no - 1])):
            title = m.group(1).strip()
            out.append((no, title[:1].upper() + title[1:]))
    return out


def kind_group(member: griffe.Object) -> str:
    return "Methods" if member.is_function else "Properties"


def grouped_members(cls: griffe.Class) -> list[tuple[str, list[griffe.Object]]]:
    """Public members by group.

    Source groups come in source order, after *Properties* and *Methods* for the
    members above the first group comment.
    """
    marks = source_groups(cls)
    groups: dict[str, list[griffe.Object]] = {"Properties": [], "Methods": []}
    for member in public_members(cls):
        line = member.lineno or 0
        before = [title for no, title in marks if no < line]
        groups.setdefault(before[-1] if before else kind_group(member), []).append(member)
    return [(title, members) for title, members in groups.items() if members]


def public_bases(cls: griffe.Class) -> list[str]:
    """Base classes, with private ones replaced by their own bases."""
    out = []
    for base in cls.bases:
        name = str(base)
        if name.rsplit(".", 1)[-1].startswith("_"):
            try:
                out += public_bases(cls.parent[name])  # type: ignore[index]
            except (KeyError, TypeError):
                out.append(name)
        else:
            out.append(name)
    return out


def is_model(cls: griffe.Class) -> bool:
    return any("BaseModel" in b for b in public_bases(cls))


def _field_default(value: str) -> str:
    """`` = default`` for a pydantic field value, or ``""`` when it is required."""
    if not value.startswith("Field("):
        return f" = {value}"
    if "default_factory=" in value:
        return " = ..."
    m = re.search(r"default=([^,)]+)", value)
    return f" = {m.group(1)}" if m else ""


def model_signature(cls: griffe.Class) -> str:
    fields = []
    for name, member in cls.members.items():
        if name.startswith("_") or not member.is_attribute or "property" in member.labels:
            continue
        if member.annotation is None or name == "model_config":
            continue
        default = _field_default(str(member.value)) if member.value is not None else ""
        fields.append(f"{name}: {member.annotation}{default}")
    body = "".join(f"\n    {f}," for f in fields)
    return f"{cls.name}(*,{body}\n)" if fields else f"{cls.name}()"


def render_class(cls: griffe.Class, level: int) -> list[str]:
    bases = ", ".join(public_bases(cls))
    out = [f"{'#' * level} `{cls.name}` {{#{anchor(cls.name)}}}", ""]
    init = cls.members.get("__init__")
    sig_src = init if isinstance(init, griffe.Function) else None
    if is_model(cls):
        sig = model_signature(cls)
    elif sig_src:
        sig = signature(sig_src).replace("__init__", cls.name)
    else:
        sig = f"{cls.name}()"
    sig = sig.replace(" -> None", "")
    out += ["```python", f"class {sig}" + (f"  # bases: {bases}" if bases else ""), "```", ""]
    out += render_docstring(cls, level)
    for title, members in grouped_members(cls):
        out += [heading(level + 1, title, f"{anchor(cls.name)}--{slug(title)}"), ""]
        for member in members:
            if member.is_function:
                out += render_function(member, level + 2, cls.name)
            elif member.is_attribute:
                out += render_attribute(member, level + 2, cls.name)
    return out


def render_module(path: str, title: str, package: griffe.Module) -> str:
    module = package[path.removeprefix("imzdesk.")]
    names = [str(n) for n in module.exports] if module.exports else []
    lines = [f"# {title}", "", f"`{path}`", ""]
    lines += render_docstring(module, 1)
    objs = [module[name] for name in names]
    objs = [obj.final_target if obj.is_alias else obj for obj in objs]
    for obj in objs:
        if obj.is_class:
            lines += render_class(obj, 2)
    for title, kind in (("Functions", "is_function"), ("Constants", "is_attribute")):
        members = [obj for obj in objs if getattr(obj, kind)]
        if not members:
            continue
        lines += [heading(2, title, slug(title)), ""]
        for obj in members:
            render = render_function if obj.is_function else render_attribute
            lines += render(obj, 3, outline=False)
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    package = griffe.load("imzdesk", search_paths=[str(ROOT / "src")], docstring_parser="numpy")
    OUT.mkdir(parents=True, exist_ok=True)
    for path, title in PAGES.items():
        page = OUT / f"{path.rsplit('.', 1)[-1]}.md"
        page.write_text(render_module(path, title, package), encoding="utf-8")
        print(f"wrote {page.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
