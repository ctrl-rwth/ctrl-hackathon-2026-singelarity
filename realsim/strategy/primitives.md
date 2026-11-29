# Motion primitives from the human demos

31 recordings segmented with `segment.py`; stats are median [IQR] n. cm, s, deg. rel_near: hand y at contact minus the slab near (person-side) edge (positive = on top, inside). Hand dy < 0 = moving towards the person.

## sweep  (45 phases in 26 demos, two-handed 89%)
```
duration_s            0.7 [  0.3,   1.2] n=45
hand_span            61.0 [ 44.8,  74.5] n=40
hand_rel_near_edge   11.9 [  7.9,  21.0] n=85
hand_rel_along        8.7 [-28.3,  34.5] n=85
hand_dy               0.0 [-10.0,   2.0] n=85
slab_d_across         0.0 [ -0.3,   0.1] n=45
slab_d_along          0.0 [ -0.4,   1.0] n=45
slab_d_yaw            0.0 [ -0.2,   0.0] n=45
slab_d_top           -0.2 [ -0.5,   0.1] n=45
start_across         31.9 [ 31.0,  32.4] n=45
start_yaw             0.0 [  0.0,   0.0] n=45
```

## press  (32 phases in 19 demos, two-handed 72%)
```
duration_s            0.6 [  0.4,   1.0] n=32
hand_span            55.0 [ 37.5,  71.5] n=23
hand_rel_near_edge    8.7 [  2.7,  15.4] n=55
hand_rel_along        5.7 [-22.2,  31.4] n=55
hand_dy               1.0 [  0.0,   3.0] n=55
slab_d_across         0.0 [ -0.2,   0.2] n=32
slab_d_along          0.0 [ -0.2,   0.5] n=32
slab_d_yaw            0.0 [ -0.1,   0.1] n=32
slab_d_top           -1.1 [ -1.9,  -0.2] n=32
start_across         31.2 [ 30.9,  32.0] n=32
start_yaw             0.0 [  0.0,   0.3] n=32
```

## pull  (20 phases in 18 demos, two-handed 65%)
```
duration_s            0.9 [  0.5,   1.8] n=20
hand_span            39.0 [ 11.0,  63.0] n=13
hand_rel_near_edge   -0.1 [ -1.1,   8.2] n=33
hand_rel_along       12.5 [ -9.2,  34.2] n=33
hand_dy              -6.0 [-16.0,   0.0] n=33
slab_d_across        -8.9 [-16.4,  -5.7] n=20
slab_d_along          0.1 [ -0.6,   3.6] n=20
slab_d_yaw            0.0 [ -3.8,   2.8] n=20
slab_d_top           -1.2 [ -2.7,   0.0] n=20
start_across         41.5 [ 35.2,  48.7] n=20
start_yaw             0.0 [ -0.5,   2.3] n=20
```

## slide  (17 phases in 13 demos, two-handed 71%)
```
duration_s            0.7 [  0.2,   1.0] n=17
hand_span            46.0 [ 31.0,  62.5] n=12
hand_rel_near_edge    5.0 [  0.2,   9.0] n=29
hand_rel_along       16.8 [-14.5,  37.5] n=29
hand_dy               0.0 [  0.0,   3.0] n=29
slab_d_across         0.0 [ -0.1,   0.4] n=17
slab_d_along          0.0 [ -2.0,   4.4] n=17
slab_d_yaw            0.0 [ -0.4,   0.0] n=17
slab_d_top           -0.5 [ -1.4,  -0.0] n=17
start_across         31.9 [ 31.6,  32.2] n=17
start_yaw             0.0 [  0.0,   0.5] n=17
```

## hold  (10 phases in 10 demos, two-handed 40%)
```
duration_s            0.5 [  0.2,   0.9] n=10
hand_span            40.5 [ 35.0,  45.0] n=4
hand_rel_near_edge   -1.2 [ -1.9,   4.6] n=14
hand_rel_along        9.6 [ -8.0,  21.7] n=14
hand_dy               0.0 [  0.0,   1.0] n=14
slab_d_across         0.1 [ -0.1,   0.3] n=10
slab_d_along          0.0 [ -0.3,   0.3] n=10
slab_d_yaw           -0.2 [ -0.4,   0.0] n=10
slab_d_top            0.1 [  0.0,   0.2] n=10
start_across         35.4 [ 31.8,  54.1] n=10
start_yaw             0.0 [ -0.0,   1.7] n=10
```

## rotate  (5 phases in 4 demos, two-handed 80%)
```
duration_s            1.0 [  0.7,   1.0] n=5
hand_span            64.5 [ 62.2,  65.2] n=4
hand_rel_near_edge    0.8 [ -4.8,   6.1] n=9
hand_rel_along       21.0 [-33.3,  26.6] n=9
hand_dy               0.0 [ -4.0,   4.0] n=9
slab_d_across        -0.5 [ -0.7,   0.7] n=5
slab_d_along          0.5 [ -3.8,   1.6] n=5
slab_d_yaw            8.2 [ -5.9,  10.1] n=5
slab_d_top           -3.8 [ -4.6,  -0.2] n=5
start_across         31.7 [ 30.1,  34.2] n=5
start_yaw            -8.2 [-26.1,   5.9] n=5
```

## push  (5 phases in 4 demos, two-handed 0%)
```
duration_s            0.9 [  0.5,   1.0] n=5
hand_span          -
hand_rel_near_edge    1.2 [  0.2,  15.6] n=5
hand_rel_along       24.2 [ 12.7,  26.2] n=5
hand_dy              11.0 [ 10.0,  14.0] n=5
slab_d_across        13.8 [  9.8,  13.9] n=5
slab_d_along          0.0 [ -0.3,   1.0] n=5
slab_d_yaw            0.0 [ -6.5,   8.8] n=5
slab_d_top           -1.6 [ -1.6,  -1.5] n=5
start_across         19.2 [ 18.6,  22.4] n=5
start_yaw             1.0 [ -8.8,   7.0] n=5
```

## Sequences
```
booth_01  
booth_02  pull > pull > carry > sweep > carry
booth_03  pull > press > press > carry > sweep
booth_04  pull > pull > slide > sweep > carry > sweep
booth_05  pull > pull > carry > sweep > slide
booth_06  rotate > pull > pull > slide > sweep > carry > sweep
booth_07  rotate > push > carry > sweep > carry
booth_08  pull > rotate > rotate > pull > carry
booth_09  rotate > press > sweep > carry
booth_10  pull > slide > press > sweep
booth_11  pull > pull > hold > slide > slide > sweep > sweep
booth_12  pull > slide > press > sweep > press
booth_13  push > slide > press > slide > sweep
booth_14  press > sweep > carry > sweep > slide
booth_15  slide > press > sweep > carry > sweep > carry > sweep
booth_16  pull > press > press > sweep > press > sweep
booth_17  hold > pull > rotate > push > pull > push > sweep > press
booth_18  hold > pull > push > press > sweep
booth_19  
booth_20  pull > push > hold > slide > sweep
booth_21  hold > pull > press > sweep > press > slide > sweep
booth_22  hold > pull > press > press > sweep > sweep > slide > sweep
booth_23  sweep > hold > pull > press > sweep > press > sweep > press > sweep
booth_24  rotate > pull > press > sweep > press > sweep
booth_25  hold > pull > press > sweep
booth_26  pull > pull > press > sweep > press
booth_27  pull > rotate > press > press > sweep > press
booth_28  pull > rotate > hold > slide > sweep > press > sweep > press
booth_29  sweep > rotate > pull > rotate > press > sweep > slide > sweep > slide > sweep > slide > hold > sweep
booth_31  carry
demo1     carry
```
