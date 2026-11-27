"""Evaluate the same two-hand controller and scoring with mjlab's Warp physics."""

import argparse

import mujoco_warp
import torch
from mjlab.sim import Simulation, SimulationCfg

from .raised_edge import ACTIONS, RaisedEdge, build, model_directory


class MjlabRaisedEdge(RaisedEdge):
    def __init__(self, model, action, offset_mm, device):
        self.engine = Simulation(num_envs=1, cfg=SimulationCfg(nconmax=384, njmax=2048),
                                 model=model, device=device)
        super().__init__(model, action, offset_mm)
        self.dofs = torch.as_tensor(self.robot_dofs, device=device)

    def reset(self):
        super().reset()
        engine = self.engine
        engine.reset()
        for name in ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "eq_active"):
            getattr(engine.data, name)[0] = torch.as_tensor(getattr(self.data, name).copy(), device=engine.device)
        engine.forward()

    def advance_physics(self):
        engine = self.engine
        engine.data.ctrl[0] = torch.as_tensor(self.data.ctrl.copy(), device=engine.device)
        engine.data.qfrc_applied[0, self.dofs] = engine.data.qfrc_bias[0, self.dofs]
        for _ in range(5):
            engine.step()
        if (engine.wp_data.nacon.numpy()[0] > engine.wp_data.naconmax
                or engine.wp_data.nefc.numpy()[0] > engine.wp_data.njmax):
            raise RuntimeError("Warp contact or constraint capacity exceeded")
        mujoco_warp.get_data_into(self.data, self.model, engine.wp_data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--action", choices=ACTIONS, default="recover")
    parser.add_argument("--offset-mm", type=int, choices=range(10, 41), default=25, metavar="10..40")
    parser.add_argument("--model-dir")
    parser.add_argument("--ticks", type=int, help="Limit to this many 10 ms control steps for a smoke run")
    args = parser.parse_args()
    if args.ticks is not None and args.ticks < 1:
        parser.error("--ticks must be positive")
    sim = MjlabRaisedEdge(build(model_directory(args.model_dir)), args.action, args.offset_mm, args.device)
    while not sim.done and not sim.failure and (args.ticks is None or sim.tick < args.ticks):
        sim.step()
    if sim.failure:
        raise RuntimeError(sim.failure)
    if sim.done:
        return int(not sim.report())
    print(f"mjlab {args.device} | {sim.tick} control steps | {sim.data.time:.3f} s simulated | "
          f"edge {sim.edge_mm()[1]:.1f} mm above rim")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
