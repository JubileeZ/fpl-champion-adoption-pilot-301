"""Re-export the exact EXT-38 goal arm reviewed in the deadline backtest."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


_VARIANT = "ext_38_k08_d16"
_SOURCE = Path(__file__).resolve().parents[3] / "candidate-ideation/prototypes/ext_38/prototypes.py"
# Published in candidate-ideation/ext38-deadline-backtest.md. Normalize checkout line endings.
_SOURCE_SHA256 = "44096462e95c2f0e28570b4ecbbfb8251291a60883f64430d152bc9e3a4cde9d"
_source = _SOURCE.read_bytes().replace(b"\r\n", b"\n")
if sha256(_source).hexdigest() != _SOURCE_SHA256:
    raise ValueError("Reviewed EXT-38 prototype changed")

_spec = spec_from_file_location("reviewed_ext_38", _SOURCE)
if _spec is None:
    raise ImportError(f"Cannot import reviewed EXT-38 from {_SOURCE}")
_legacy = module_from_spec(_spec)
exec(compile(_source, str(_SOURCE), "exec"), _legacy.__dict__)

PROTOTYPES = {_VARIANT: _legacy.PROTOTYPES[_VARIANT]}
FEATURES = {_VARIANT: _legacy.FEATURES[_VARIANT]}
COMPONENTS = {_VARIANT: _legacy.COMPONENTS[_VARIANT]}
