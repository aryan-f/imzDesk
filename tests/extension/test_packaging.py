"""The extension's CMake lists every file of the module, or the packaged extension misses it."""

import re
from pathlib import Path

MODULE = Path(__file__).resolve().parents[2] / "slicer" / "ImzDesk"


def cmake_list(name: str) -> set[str]:
    text = (MODULE / "CMakeLists.txt").read_text()
    body = re.search(rf"set\({name}\s+(.*?)\)", text, re.S)
    assert body, name
    return {item.replace("${MODULE_NAME}", "ImzDesk") for item in body.group(1).split()}


def module_files() -> set[str]:
    return {
        p.relative_to(MODULE).as_posix()
        for p in MODULE.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and not p.name.startswith(".")
        and p.name != "CMakeLists.txt"
    }


def test_cmake_lists_every_script():
    scripts = {f for f in module_files() if f.endswith(".py")}
    assert cmake_list("MODULE_PYTHON_SCRIPTS") == scripts


def test_cmake_lists_every_resource():
    resources = {f for f in module_files() if not f.endswith(".py")}
    assert cmake_list("MODULE_PYTHON_RESOURCES") == resources
