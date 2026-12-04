"""Write one pinned legacy composition source for the Development replay loader.

Auditing or replaying a static-assists composition loads its pinned Development
training receipts. Leave the optional Historical Filter source unset in Development.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from hashlib import sha256
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from commands.run_stage_a_and_b import REPO
from compose_development_model import _HOOK_ORDER
from run_development_shortlist import SHORTLIST, TOPIC
from run_s1_replay import champion_factory


def freeze_development_composition(name: str, members: Sequence[str], destination: Path) -> str:
    """Install one reviewed-grid source and return its exact SHA-256."""
    included = set(members)
    if len(included) != len(members) or len(included) < 2 or included.difference(_HOOK_ORDER):
        raise ValueError("Composition requires distinct frozen component-eligible levers")
    reserved = {champion_factory()[0], *(arm.variant for arm in SHORTLIST)}
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in reserved:
        raise ValueError("Composition requires a distinct lowercase model name")

    helper = TOPIC / "compose_development_model.py"
    helper_hash = sha256(helper.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    adapter = {arm.variant: arm for arm in SHORTLIST}
    pins = []
    for variant in _HOOK_ORDER:
        if variant in included:
            arm = adapter[variant]
            relative_path = f"prototypes/{arm.lane}/prototypes.py"
            source = (TOPIC / relative_path).read_bytes().replace(b"\r\n", b"\n")
            if sha256(source).hexdigest() != arm.reviewed_source_lf_sha256:
                raise ValueError(f"Frozen composition member source changed: {variant}")
            pins.append(f"    {(variant, relative_path, arm.reviewed_source_lf_sha256)!r},")

    topic_path = TOPIC.relative_to(REPO).as_posix()
    pin_lines = "\n".join(pins)
    payload = f'''"""Frozen component composition for the historical replay loader."""

from hashlib import sha256
from pathlib import Path
from types import ModuleType

from commands.run_stage_a_and_b import REPO


_NAME = {name!r}
_TOPIC = REPO / {topic_path!r}
_HELPER = _TOPIC / "compose_development_model.py"
_HELPER_SHA256 = {helper_hash!r}
_MEMBERS = (
{pin_lines}
)


def _load_pinned_module(path: Path, expected: str, name: str) -> ModuleType:
    source = path.read_bytes()
    if sha256(source.replace(b"\\r\\n", b"\\n")).hexdigest() != expected:
        raise ValueError(f"Frozen composition dependency changed: {{path}}")
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), vars(module))
    return module


_helper = _load_pinned_module(_HELPER, _HELPER_SHA256, "reviewed_compose_development_model")
_constructors = {{}}
_features: list[str] = []
for _variant, _relative_path, _expected in _MEMBERS:
    _path = _TOPIC / _relative_path
    _member = _load_pinned_module(_path, _expected, f"reviewed_composition_member_{{_variant}}")
    _constructors[_variant] = _member.PROTOTYPES[_variant]
    _features.extend(_member.FEATURES[_variant])

PROTOTYPES = {{_NAME: _helper.compose_development_model(_NAME, _constructors)}}
FEATURES = {{_NAME: tuple(dict.fromkeys(_features))}}
'''.encode()

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="freeze-composition-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "prototypes.py"
        staged.write_bytes(payload)
        try:
            if os.name == "nt":
                staged.rename(destination)
            else:
                os.link(staged, destination)
        except FileExistsError:
            if destination.is_symlink() or destination.read_bytes() != payload:
                raise FileExistsError(f"Different composition source already exists at {destination}") from None
    return sha256(payload).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--member", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(freeze_development_composition(args.name, args.member, args.out))


if __name__ == "__main__":
    main()
