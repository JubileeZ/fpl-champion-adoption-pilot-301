"""Re-export the reviewed static assists lever unchanged for the current evaluator."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_SOURCE = (
    Path(__file__).resolve().parents[3]
    / "candidate-ideation/prototypes/static_assists_a/prototypes.py"
)
_SOURCE_SHA256 = "8c18cf1b313ae044e1c62cd4ebc5e7baf34a8958f0e9a50ea61f921828ab5d7a"
_source = _SOURCE.read_bytes()
if sha256(_source.replace(b"\r\n", b"\n")).hexdigest() != _SOURCE_SHA256:
    raise ValueError("Reviewed static assists prototype changed")

_spec = spec_from_file_location("reviewed_static_assists_a", _SOURCE)
if _spec is None:
    raise ImportError(f"Cannot import reviewed static assists from {_SOURCE}")
_legacy = module_from_spec(_spec)
exec(compile(_source, str(_SOURCE), "exec"), _legacy.__dict__)

PROTOTYPES = _legacy.PROTOTYPES
FEATURES = _legacy.FEATURES
COMPONENTS = {"static_assists_a": "xp_assists"}
