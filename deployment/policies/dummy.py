"""Policies that do (almost) nothing. For checking the obs -> policy -> act -> rerun pipeline."""
import math

import numpy as np

from g1.joints import ARM_SDK_NAMES
from g1.types import Action, Obs


class NoopPolicy:
    """Sends nothing. Pure recording."""
    name = "noop"

    def reset(self, obs): ...
    def act(self, obs) -> Action | None:
        return None


class HoldPolicy:
    """Commands the pose seen at reset. Robot should not move. Good first thing to run with --send."""
    name = "hold"

    def reset(self, obs: Obs):
        self.q0 = obs.arm_q.copy()
        self.hand0 = np.where(np.isnan(obs.hand_q), 1.0, obs.hand_q)

    def act(self, obs: Obs) -> Action:
        return Action(arm_q=self.q0, hand_q=self.hand0, info={"policy": self.name})


class WavePolicy:
    """Hold pose, plus slow sinusoid on both elbows and open/close hands. Visible but small."""
    name = "wave"
    amp = 0.25      # rad
    period = 4.0    # s

    def reset(self, obs: Obs):
        self.q0 = obs.arm_q.copy()
        self.t0 = obs.t
        self.i_le = ARM_SDK_NAMES.index("left_elbow")
        self.i_re = ARM_SDK_NAMES.index("right_elbow")

    def act(self, obs: Obs) -> Action:
        ph = 2 * math.pi * (obs.t - self.t0) / self.period
        q = self.q0.copy()
        q[self.i_le] += self.amp * math.sin(ph)
        q[self.i_re] += self.amp * math.sin(ph)
        hand = np.full(12, 0.5 + 0.5 * math.cos(ph), dtype=np.float32)
        return Action(arm_q=q, hand_q=hand, info={"policy": self.name, "phase": round(ph, 2)})
