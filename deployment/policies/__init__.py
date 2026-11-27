from .base import Policy
from .dummy import HoldPolicy, NoopPolicy, WavePolicy

REGISTRY = {"noop": NoopPolicy, "hold": HoldPolicy, "wave": WavePolicy}
