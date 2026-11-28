from .base import Policy
from .dummy import HoldPolicy, NoopPolicy, WavePolicy
from .walk_to import WalkToPolicy

REGISTRY = {"noop": NoopPolicy, "hold": HoldPolicy, "wave": WavePolicy, "walk_to": WalkToPolicy}
