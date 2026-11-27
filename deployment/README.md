# deployment

Code that runs against the real Unitree G1 (+ Inspire RH56DFQ hands). One wrapper, `G1Robot`, sits between a policy and the robot and logs every observation and action to [rerun](https://rerun.io).

```
policy.act(obs) -> Action        G1Robot.observe() -> Obs
        |                                 ^
        v                                 |
   G1Robot.act()  ---> backend (sim | dds) ---> robot
        |                                 |
        +-------- rerun (.rrd) <----------+
```

## Setup (laptop)

```bash
git submodule update --init          # pulls unitree_sdk2_python into third_party/
cd deployment
uv sync                              # python 3.10 venv: unitree_sdk2py (editable), rerun-sdk, cyclonedds 0.10.2
```

Python is pinned to 3.10 because `cyclonedds==0.10.2` (hard dep of unitree_sdk2py) only ships wheels up to 3.10.
The SDK is a submodule installed editable because its `setup.py` forgets to ship the CRC `.so` files.

## Run a policy

```bash
uv run run_policy.py --policy wave --sim --spawn              # no robot, fake backend, opens viewer
uv run run_policy.py --policy hold --iface <nic>              # robot: observe + log, sends NOTHING
uv run run_policy.py --policy hold --iface <nic> --send       # robot: actually commands arms + hands
uv run run_policy.py --policy noop --sim --camera webcam     # laptop webcam frames into the .rrd
uv run run_policy.py --policy noop --iface eth0 --camera realsense   # on PC2: head RealSense rgb+depth
uv run rerun logs/<file>.rrd                                  # open a recording
```

Every run writes `logs/<policy>_<backend>_<timestamp>.rrd`. On the real robot nothing is published unless `--send` is given, and `--send` asks for Enter first. The arm_sdk blend weight ramps 0 to 1 over 2 s on start and back to 0 on exit, so the built-in controller always gets the arms back.

## Layout

| path | what |
|---|---|
| `g1/types.py` | `Obs` and `Action` dataclasses, the policy contract |
| `g1/robot.py` | `G1Robot`: `wait_ready()`, `observe()`, `act()`, `close()`. Logs everything. |
| `g1/backends.py` | `SimBackend` (first-order lag, no robot) and `DdsBackend` (real) |
| `g1/camera.py` | `webcam` (opencv) and `realsense` (pyrealsense2, aligned depth) grabbers, background thread |
| `g1/logger.py` | rerun entity layout |
| `g1/joints.py` | 29-DoF joint names, arm_sdk joint order, hand motor order |
| `policies/` | `noop`, `hold`, `wave`. Add yours to `REGISTRY` in `policies/__init__.py` |
| `run_policy.py` | the loop |
| `scripts/fake_robot.py` | fake G1 over real DDS on loopback: `uv run scripts/fake_robot.py lo`, then `run_policy.py --iface lo [--send]`. Checks CRC of what we send. |
| `scripts/sync_to_robot.sh` | rsync whole repo to PC2 + `uv sync` there |
| `third_party/unitree_sdk2_python` | submodule |

## Policy contract

```python
class MyPolicy:
    name = "mine"
    def reset(self, obs: Obs): ...
    def act(self, obs: Obs) -> Action | None: ...
```

`Obs` (all numpy): `t`, `q/dq/tau` (29), `quat_xyzw`, `gyro`, `accel`, `rpy`, `hand_q` (12, nan until hand service talks), `motor_temp`. `obs.arm_q` gives the 17 arm_sdk joints in action order.

`Action`: `arm_q` (17 target rad, order = `ARM_SDK_JOINTS`: L arm 7, R arm 7, waist yaw/roll/pitch), `arm_kp`/`arm_kd` (default 60/1.5, from Unitree's example), `arm_tau_ff`, `hand_q` (12 in [0,1], 0 closed 1 open, RIGHT 0-5 then LEFT 6-11, each pinky ring middle index thumb_bend thumb_rot), `weight` (arm_sdk blend), `info` (dict, logged as text). `None` fields are not sent. Return `None` from `act()` to send nothing.

## What goes over DDS (real backend)

| direction | topic | type | note |
|---|---|---|---|
| in | `rt/lowstate` | `unitree_hg.LowState_` | ~500 Hz, 29 motors + IMU |
| in | `rt/inspire/state` | `unitree_go.MotorStates_` | 12 finger motors. Needs `inspire_g1` service on PC2 |
| out | `rt/arm_sdk` | `unitree_hg.LowCmd_` | arms + waist targets, motor 29 `.q` = weight. Legs stay with built-in controller |
| out | `rt/inspire/cmd` | `unitree_go.MotorCmds_` | 12 finger targets |

Never publishes `rt/lowcmd` (that would kill balance).

Hand data only flows if the `inspire_g1` binary from [dfx_inspire_service](https://github.com/unitreerobotics/dfx_inspire_service) runs on PC2. It bridges the two USB serial ports (`/dev/ttyUSB1`, `/dev/ttyUSB2`, 115200) to DDS. Written for RH56DFX; DFQ is the same RH56 family and register map, expected to work. If `hand_data=n` stays in the console, the service is not running.

## Rerun entity paths

| path | content |
|---|---|
| `obs/joints/{q,dq,tau}/<limb>` | per limb group |
| `obs/imu/{rpy,gyro,accel,pose}` | |
| `obs/hand/{right,left}` | |
| `obs/cam/rgb`, `obs/cam/depth`, `obs/cam` | JPEG frames at `--cam-hz` (default 15), depth in mm, pinhole intrinsics |
| `act/arm_q`, `act/arm_err` | commanded target and target minus current |
| `act/hand/{right,left}` | |
| `act/weight`, `act/sent` | ramped blend weight, whether it was published |
| `act/info`, `log`, `meta` | text |

Two timelines: `t` (seconds since connect) and `wall` (unix time).

## Network

- Ethernet to the G1. Static IP on your NIC in `192.168.123.0/24`, e.g. `192.168.123.99`. Find NIC: `ip -br a`.
- Robot PC2 (Jetson): `192.168.123.164`, user `unitree`, pw `123`. `ping` it first.
- Remote viewer: on laptop `uv run rerun --port 9876`, on robot add `--connect <laptop-ip>:9876`.

## Deploy to the robot

```bash
scripts/sync_to_robot.sh                       # rsync whole repo + uv sync on PC2
ssh unitree@192.168.123.164
cd ~/hackathon/deployment && uv run run_policy.py --policy hold --iface eth0
```

Pull recordings back: `rsync -av unitree@192.168.123.164:~/hackathon/deployment/logs/ logs/`.

## Camera

Head RealSense is USB on PC2, not on DDS, so `--camera realsense` only works when `run_policy.py` runs on PC2. Needs `uv pip install pyrealsense2` there (aarch64 wheel may not exist, then `sudo apt install librealsense2-dev` + build). On a laptop use `--camera webcam` to test the pipeline.

## Reading recordings back (for offline YOLO etc.)

```bash
uv run rerun server -d runs=logs/          # serves every .rrd in logs/ on port 51234
```
```python
from rerun.catalog import CatalogClient
ds = CatalogClient("rerun+http://localhost:51234").get_dataset(name="runs")
tbl = ds.filter_contents("obs/cam/rgb").reader(index="t").to_arrow_table()   # columns: t, wall, EncodedImage:blob (jpeg bytes)
```
Needs the `rerun-sdk[catalog]` extra, already in `pyproject.toml`.
