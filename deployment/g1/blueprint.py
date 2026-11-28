"""Default rerun layout: camera rgb | depth | 3D pose on top, joint/hand/act plots below."""
import rerun.blueprint as rrb


def default_blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial2DView(name="rgb", origin="obs/cam", contents=["obs/cam/rgb"]),
                rrb.Spatial2DView(name="depth", origin="obs/cam", contents=["obs/cam/depth"]),
                rrb.Spatial2DView(name="slab height map", origin="slab/heightmap"),
                rrb.Spatial3DView(name="3D (torso frame)", origin="obs", contents=["obs/lidar", "obs/cam/**", "obs/torso", "obs/box/**", "obs/box_depth/**"]),
                rrb.Spatial3DView(name="world (tag frame)", origin="world"),
                rrb.TextLogView(name="log", contents=["log", "act/info"]),
            ),
            rrb.Horizontal(
                rrb.TimeSeriesView(name="arm q (obs)", contents=["obs/joints/q/left_arm", "obs/joints/q/right_arm"]),
                rrb.TimeSeriesView(name="arm target / err", contents=["act/arm_q", "act/arm_err"]),
                rrb.TimeSeriesView(name="hands", contents=["obs/hand/**", "act/hand/**"]),
                rrb.TimeSeriesView(name="walk: pose / vel", contents=["world/robot/xy", "act/vel", "world/fix_fresh"]),
                rrb.TimeSeriesView(name="slab fill", contents=["slab/fill", "slab/z"]),
            ),
            rrb.Horizontal(
                rrb.TimeSeriesView(name="legs + waist q", contents=["obs/joints/q/left_leg", "obs/joints/q/right_leg", "obs/joints/q/waist"]),
                rrb.TimeSeriesView(name="tau", contents=["obs/joints/tau/**"]),
                rrb.TimeSeriesView(name="imu", contents=["obs/imu/rpy", "obs/imu/gyro"]),
                rrb.TimeSeriesView(name="weight / sent / temp", contents=["act/weight", "act/sent", "obs/motor_temp_max"]),
            ),
            row_shares=[3, 2, 2],
        ),
        collapse_panels=True,
    )
