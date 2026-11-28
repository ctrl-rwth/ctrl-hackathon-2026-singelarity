from .base import Policy
from .dummy import HoldPolicy, NoopPolicy, WavePolicy
from .slab import SlabSweepPolicy          # its heavy imports (mujoco, torch) only happen in reset()

REGISTRY = {"noop": NoopPolicy, "hold": HoldPolicy, "wave": WavePolicy, "slab": SlabSweepPolicy}
