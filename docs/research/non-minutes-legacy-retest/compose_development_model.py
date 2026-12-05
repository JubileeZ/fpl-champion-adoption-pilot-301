"""Compose reviewed legacy levers for Development component additions."""

from collections.abc import Callable, Mapping

from models.base import BaseModel
from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel


# The first matching class sees the original features, and cooperative super()
# visits each selected hook before Champion. Only compose within reviewed sets.
_LEGACY_MEMBERS = ("static_assists_a", "ext_23_a20_k4", "ext_38_k08_d16")
_REGISTERED_MEMBERS = ("ext_23_a24_k6", "hdecay_070", "ext_38_k08_d16")
_HOOK_ORDER = (*_LEGACY_MEMBERS[:-1], *_REGISTERED_MEMBERS)


def valid_composition_members(members: set[str]) -> bool:
    return len(members) >= 2 and (
        members.issubset(_LEGACY_MEMBERS) or members.issubset(_REGISTERED_MEMBERS)
    )


def compose_development_model(
    name: str, members: Mapping[str, Callable[[], BaseModel]],
) -> type[DefXgShrinkChallengerModel]:
    """Combine two or three supplied audited classes after external eligibility checks."""
    if not valid_composition_members(set(members)):
        raise ValueError("Development composition requires two or three component-eligible levers")
    if not name or name in members:
        raise ValueError("Development composition requires its own model name")

    bases: list[type[DefXgShrinkChallengerModel]] = []
    for variant in _HOOK_ORDER:
        if variant in members:
            constructor = members[variant]
            if (
                not isinstance(constructor, type)
                or not issubclass(constructor, DefXgShrinkChallengerModel)
                or constructor().name != variant
            ):
                raise ValueError(f"Expected audited model class for {variant}")
            bases.append(constructor)

    return type(name, tuple(bases), {"name": property(lambda _: name)})
