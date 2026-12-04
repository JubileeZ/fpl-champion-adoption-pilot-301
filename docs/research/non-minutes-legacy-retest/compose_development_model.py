"""Compose reviewed legacy levers for Development component additions."""

from collections.abc import Callable, Mapping

from models.base import BaseModel
from models.def_xg_shrink_challenger import DefXgShrinkChallengerModel


# Static assists' prior-forecast entry point delegates to the other model hooks.
_HOOK_ORDER = ("static_assists_a", "ext_23_a20_k4", "ext_38_k08_d16")


def compose_development_model(
    name: str, members: Mapping[str, Callable[[], BaseModel]],
) -> type[DefXgShrinkChallengerModel]:
    """Combine two or three supplied audited classes after external eligibility checks."""
    if len(members) < 2 or set(members).difference(_HOOK_ORDER):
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
