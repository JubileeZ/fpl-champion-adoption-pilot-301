"""Exact EXT-20 defender goal lever, including its inherited minutes and bonus effects."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_VARIANT = "ext_20_t15_k800"
_REPO = Path(__file__).resolve().parents[5]
_SOURCE = _REPO / "docs/research/candidate-ideation/prototypes/ext_20/prototypes.py"
_SOURCE_SHA256 = "9371f31c8fd0e703439f30ad9c873b50214b65b74db7661f1b294c0f38b5cdd3"

# Rate shrinkage and the inherited attack-ceiling hook define this lever's boundary.
# The historical model version separately binds the remaining core closure.
_DEPENDENCIES = {
    _REPO / "models/def_xg_shrink_challenger.py": "9d56247b67d8fce507a3a945cd71d15e0539ff03bce92cc60bf4c7bc4986264d",
    _REPO / "models/hold_chase_challenger.py": "8870f206ad5693521a0c58acbc472f3f11e434f0e030d7020b1362fbf503782d",
}
for _path, _expected in _DEPENDENCIES.items():
    if sha256(_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != _expected:
        raise ValueError(f"Reviewed EXT-20 dependency changed: {_path.name}")

_source = _SOURCE.read_bytes()
if sha256(_source.replace(b"\r\n", b"\n")).hexdigest() != _SOURCE_SHA256:
    raise ValueError("Reviewed EXT-20 prototype changed")

_spec = spec_from_file_location("reviewed_ext_20", _SOURCE)
if _spec is None:
    raise ImportError(f"Cannot import reviewed EXT-20 from {_SOURCE}")
_legacy = module_from_spec(_spec)
exec(compile(_source, str(_SOURCE), "exec"), _legacy.__dict__)

PROTOTYPES = {_VARIANT: _legacy.PROTOTYPES[_VARIANT]}
FEATURES = {_VARIANT: _legacy.FEATURES[_VARIANT]}
COMPONENTS = {_VARIANT: "xp_goals"}
