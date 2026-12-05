"""Generate the API reference (``docs/api/*.md``) from the package docstrings with griffe.

Run from the repository root::

    uv run python docs/scripts/gen_api.py

Every public module listed in ``PAGES`` becomes one page. Objects are taken from
the module's ``__all__``, in that order, and rendered with their signature and
their numpydoc sections.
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


def render_function(fn: griffe.Function, level: int, owner: str = "") -> list[str]:
    labels = set(fn.labels)
    qual = f"{owner}.{fn.name}" if owner else fn.name
    tag = " <Badge type='info' text='classmethod' />" if "classmethod" in labels else ""
    tag += " <Badge type='info' text='staticmethod' />" if "staticmethod" in labels else ""
    out = [f"{'#' * level} `{qual}()`{tag} {{#{anchor(qual)}}}", ""]
    out += ["```python", signature(fn), "```", ""]
    out += render_docstring(fn, level)
    return out


def render_attribute(attr: griffe.Attribute, level: int, owner: str = "") -> list[str]:
    qual = f"{owner}.{attr.name}" if owner else attr.name
    labels = set(attr.labels)
    tag = " <Badge type='info' text='property' />" if "property" in labels else ""
    out = [f"{'#' * level} `{qual}`{tag} {{#{anchor(qual)}}}", ""]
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
    for member in public_members(cls):
        if member.is_function:
            out += render_function(member, level + 1, cls.name)
        elif member.is_attribute:
            out += render_attribute(member, level + 1, cls.name)
    return out


def render_module(path: str, title: str, package: griffe.Module) -> str:
    module = package[path.removeprefix("imzdesk.")]
    names = [str(n) for n in module.exports] if module.exports else []
    lines = [f"# {title}", "", f"`{path}`", ""]
    lines += render_docstring(module, 1)
    for name in names:
        obj = module[name]
        if obj.is_alias:
            obj = obj.final_target
        if obj.is_class:
            lines += render_class(obj, 2)
        elif obj.is_function:
            lines += render_function(obj, 2)
        elif obj.is_attribute:
            lines += render_attribute(obj, 2)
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
