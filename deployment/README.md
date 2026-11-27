# deployment

Code that runs against the real Unitree G1 (+ Inspire RH56DFQ hands) and logs everything to [rerun](https://rerun.io).

## Setup (laptop)

```bash
cd deployment
uv sync            # python 3.10 venv, unitree_sdk2py (git), rerun-sdk, cyclonedds 0.10.2
```

Python is pinned to 3.10 because `cyclonedds==0.10.2` (hard dep of unitree_sdk2py) only ships wheels up to 3.10.

## Network

- Ethernet to the G1. Set your NIC to a static IP in `192.168.123.0/24`, e.g. `192.168.123.99`.
- Robot PC2 (Jetson): `192.168.123.164`, user `unitree`, pw `123`.
- Find your NIC name: `ip -br a`.
- Sanity check: `ping 192.168.123.164`.

## Log robot state to rerun

```bash
# live viewer + recording
uv run scripts/log_rerun.py --iface <nic> --spawn --save logs/run.rrd

# no robot available: fake data, same pipeline
uv run scripts/log_rerun.py --sim --spawn

# open a recording later
uv run rerun logs/run.rrd
```

What gets logged (entity paths in rerun):

| path | content | source topic |
|---|---|---|
| `g1/joints/{q,dq,tau_est}/<limb>` | 29 joints, grouped left_leg/right_leg/waist/left_arm/right_arm | `rt/lowstate` (unitree_hg `LowState_`) |
| `g1/imu/{rpy,gyro,accel}` | IMU | `rt/lowstate` |
| `g1/imu/pose` | orientation as 3D frame | `rt/lowstate` |
| `g1/motor_temp_max` | hottest motor | `rt/lowstate` |
| `g1/hand/{left,right}/q` | 6 finger motors per hand | `rt/inspire/state` (unitree_go `MotorStates_`), or `rt/dex3/*/state` if Dex3 |

Joint index map: `scripts/g1_joints.py`.

Hand data only flows if the `inspire_g1` service from [dfx_inspire_service](https://github.com/unitreerobotics/dfx_inspire_service) runs on PC2 (it bridges the hands' serial ports to DDS). Motor order on `rt/inspire/state`: ids 0-5 RIGHT hand, 6-11 LEFT hand, each pinky, ring, middle, index, thumb_bend, thumb_rotation. Values 0..1 (0 closed, 1 open). If `hand msgs: 0` in the console, that service is not running.

Camera not logged yet (G1 head RealSense is on PC2, not on DDS by default).

## Remote viewer (robot headless, viewer on laptop)

```bash
# laptop
uv run rerun --serve-web          # or: rerun --port 9876
# robot
uv run scripts/log_rerun.py --iface eth0 --connect <laptop-ip>:9876
```

## Deploy to the robot

```bash
scripts/sync_to_robot.sh                       # rsync + uv sync on PC2
ssh unitree@192.168.123.164
cd ~/hackathon/deployment && uv run scripts/log_rerun.py --iface eth0 --save logs/run.rrd
```

Pull recordings back: `rsync -av unitree@192.168.123.164:~/hackathon/deployment/logs/ logs/`.

## Safety

Logging only subscribes, it never publishes to `rt/lowcmd`. Any future control script must release the high-level motion service first (`MotionSwitcherClient.ReleaseMode()`), see `unitree_sdk2_python/example/g1/low_level/g1_low_level_example.py`.
