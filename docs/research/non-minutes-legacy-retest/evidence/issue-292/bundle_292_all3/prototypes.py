"""Frozen component composition for the historical replay loader."""

from hashlib import sha256
from pathlib import Path
from types import ModuleType

from commands.run_stage_a_and_b import REPO


_NAME = 'bundle_292_all3'
_TOPIC = REPO / 'docs/research/non-minutes-legacy-retest'
_HELPER = _TOPIC / "compose_development_model.py"
_HELPER_SHA256 = 'b060505057a9e1045ae77a6924b16743eed8f937c745b48b325d4dcc201243a2'
_MEMBERS = (
    ('ext_23_a24_k6', '../candidate-ideation/prototypes/ext_23/prototypes.py', 'fffa8571ce84d5f3902e5f49f5346e2c3446857094aa29e007a1fa58d6067bde'),
    ('hdecay_070', '../candidate-ideation/prototypes/e1_layer1_minutes/prototypes.py', '6b3f866dfff51ca963e41865fbd88477629bd9dc1d39ec138e7f2edbc354d400'),
    ('ext_38_k08_d16', 'prototypes/two_part_goals/prototypes.py', '6c7059b14245c418ba70796370d3e3fd11a4156642fd82330381dce80309c735'),
)


def _load_pinned_module(path: Path, expected: str, name: str) -> ModuleType:
    source = path.read_bytes()
    if sha256(source.replace(b"\r\n", b"\n")).hexdigest() != expected:
        raise ValueError(f"Frozen composition dependency changed: {path}")
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), vars(module))
    return module


_helper = _load_pinned_module(_HELPER, _HELPER_SHA256, "reviewed_compose_development_model")
_constructors = {}
_features: list[str] = []
for _variant, _relative_path, _expected in _MEMBERS:
    _path = _TOPIC / _relative_path
    _member = _load_pinned_module(_path, _expected, f"reviewed_composition_member_{_variant}")
    _constructors[_variant] = _member.PROTOTYPES[_variant]
    _features.extend(_member.FEATURES[_variant])

PROTOTYPES = {_NAME: _helper.compose_development_model(_NAME, _constructors)}
FEATURES = {_NAME: tuple(dict.fromkeys(_features))}
