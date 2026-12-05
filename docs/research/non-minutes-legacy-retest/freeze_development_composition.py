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
from compose_development_model import _HOOK_ORDER, valid_composition_members
from run_development_shortlist import SHORTLIST, TOPIC
from run_s1_replay import champion_factory


MEMBER_PINS = {
    **{arm.variant: (f"prototypes/{arm.lane}/prototypes.py", arm.reviewed_source_lf_sha256) for arm in SHORTLIST},
    "ext_23_a24_k6": (
        "../candidate-ideation/prototypes/ext_23/prototypes.py",
        "fffa8571ce84d5f3902e5f49f5346e2c3446857094aa29e007a1fa58d6067bde",
    ),
    "hdecay_070": (
        "../candidate-ideation/prototypes/e1_layer1_minutes/prototypes.py",
        "6b3f866dfff51ca963e41865fbd88477629bd9dc1d39ec138e7f2edbc354d400",
    ),
}


def freeze_development_composition(
    name: str, members: Sequence[str], destination: Path, *, standalone: bool = False,
) -> str:
    """Install one reviewed-grid source and return its exact SHA-256."""
    included = set(members)
    valid = tuple(members) == (name,) and name in _HOOK_ORDER if standalone else valid_composition_members(included)
    if len(included) != len(members) or not valid:
        raise ValueError("Composition requires distinct frozen component-eligible levers")
    reserved = {champion_factory()[0], *MEMBER_PINS}
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or (name in reserved and not standalone):
        raise ValueError("Composition requires a distinct lowercase model name")

    helper = TOPIC / "compose_development_model.py"
    helper_hash = sha256(helper.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    pins = []
    for variant in _HOOK_ORDER:
        if variant in included:
            relative_path, expected = MEMBER_PINS[variant]
            source = (TOPIC / relative_path).read_bytes().replace(b"\r\n", b"\n")
            if sha256(source).hexdigest() != expected:
                raise ValueError(f"Frozen composition member source changed: {variant}")
            pins.append(f"    {(variant, relative_path, expected)!r},")

    topic_path = TOPIC.relative_to(REPO).as_posix()
    pin_lines = "\n".join(pins)
    constructor = "_constructors[_NAME]" if standalone else "_helper.compose_development_model(_NAME, _constructors)"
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

PROTOTYPES = {{_NAME: {constructor}}}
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
