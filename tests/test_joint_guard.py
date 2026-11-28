"""Faults entering through the G1 simulation boundary must latch and stop time."""

import unittest

import numpy as np

from sim.front_alignment import FrontGym
from sim.joint_guard import JointStop


class JointBoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = FrontGym(1.4)

    def setUp(self):
        self.sim.reset_case(np.random.default_rng(31), "along")
        self.arm = self.sim.arm[0][0]

    def assert_stops(self, reason):
        sim = self.sim
        before = sim.data.qpos.copy()
        clock = sim.data.time
        with self.assertRaisesRegex(JointStop, reason):
            sim.advance(1)
        np.testing.assert_array_equal(sim.data.qpos, before)
        self.assertEqual(sim.data.time, clock)
        sim.data.ctrl[:] = sim.park
        with self.assertRaisesRegex(JointStop, reason):
            sim.advance(1)
        self.assertEqual(sim.data.time, clock)

    def test_nonfinite_request(self):
        self.sim.data.ctrl[self.arm] = np.nan
        self.assert_stops("command angle")

    def test_range_before_mujoco_clamps(self):
        self.sim.data.ctrl[self.arm] = 4.
        self.assert_stops("command angle")

    def test_fast_reference(self):
        self.sim.data.ctrl[self.arm] += .01
        self.assert_stops("command speed")

    def test_reference_acceleration(self):
        self.sim.data.ctrl[self.arm] += .001
        self.assert_stops("command acceleration")

    def test_extra_applied_torque(self):
        self.sim.data.qfrc_applied[self.sim.model.jnt_dofadr[self.sim.joints[self.arm]]] = 100.
        with self.assertRaisesRegex(JointStop, "requested torque"):
            self.sim.joint_guard.step(self.sim.data)

    def test_post_step_rollback(self):
        # A disturbance to the hand is external to the position servo. It only
        # becomes a measured overspeed after physics integrates the proposed tick.
        sim = self.sim
        sim.data.xfrc_applied[sim.model.body("L_hand_base_link").id, 0] = 1e5
        self.assert_stops("measured speed|measured angle")


class StandingBoundaryTest(unittest.TestCase):
    def test_weight_supported_by_feet_and_loss_of_support_stops_trial(self):
        sim = FrontGym(1.4, standing=True, gentle=True, stance="left-end", end_distance=.98)
        sim.reset_case(np.random.default_rng(51), "caught-end")
        sim.advance(500)
        monitor = sim.joint_guard.standing
        weight = sim.model.body_subtreemass[monitor.pelvis] * -sim.model.opt.gravity[2]
        self.assertAlmostEqual(sum(monitor.loads), weight, delta=.03*weight)
        self.assertTrue((monitor.loads > .35*weight).all())
        self.assertTrue((sim.data.qfrc_applied[sim.robot_dofs] == 0).all())
        # Remove support from this simulation and check that the stationary
        # benchmark rejects flight even when the pelvis starts level.
        sim.model.geom_contype[monitor.floor] = 0
        sim.model.geom_conaffinity[monitor.floor] = 0
        with self.assertRaisesRegex(JointStop, "standing balance|measured speed"):
            sim.advance(100)


if __name__ == "__main__":
    unittest.main()
