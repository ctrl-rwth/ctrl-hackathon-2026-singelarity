from .base import Policy
from .dummy import HoldPolicy, NoopPolicy, WavePolicy
from .walk_to import WalkToPolicy
from .slab import SlabSweepPolicy          # its heavy imports (mujoco, torch) only happen in reset()

REGISTRY = {
    "noop": NoopPolicy,
    "hold": HoldPolicy,
    "wave": WavePolicy,
    "walk_to": WalkToPolicy,
    "slab": SlabSweepPolicy,
}
