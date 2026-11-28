from typing import Protocol

from g1.types import Action, Obs


class Policy(Protocol):
    name: str

    def reset(self, obs: Obs) -> None: ...
    def act(self, obs: Obs) -> Action | None: ...
