# Third-party notices

InstantTrack started from [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (mjlab port),
an unofficial reimplementation of SuperMimic by Chong Zhang. Portions of `src/instanttrack/` and
`tools/` are derived from it and are used under its MIT License, reproduced below as that license
requires.

```
MIT License

Copyright (c) 2026 ETH Zurich, Chong Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## BlinkMimic

Since v1.3, InstantTrack includes code from [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) by Fuyi Chen,
itself a derivative of InstantTrack. Portions of `src/instanttrack/`, `tools/` and `scripts/` are derived from it and are
used under its MIT License, reproduced below as that license requires.

```
MIT License

Copyright (c) 2026 Fuyi Chen
Copyright (c) 2026 Huy-Quang-Dao (InstantTrack, from which this software is derived)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Unitree Robotics: unitree_rl_lab, unitree_mujoco

`deploy/` builds on Unitree's public deployment code, cloned from GitHub at pinned commits by `deploy/setup.sh`
(not vendored):

- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) (Apache License 2.0, Copyright (c) 2025
  Unitree Robotics). `deploy/unitree_rl_lab/` holds modified copies of three of its files, each marked with what
  changed (`deploy/include/FSM/FSMState.h`: keyboard transitions; `deploy/include/isaaclab/devices/keyboard/keyboard.h`:
  no key replay on closed input; `deploy/robots/g1_29dof/main.cpp`, `CMakeLists.txt`: the new state, build paths),
  next to new InstantTrack files (`State_InstantTrack`, `InstantTrackObs.h`, the parity test) under this repository's
  MIT License. The Apache License 2.0 text: https://www.apache.org/licenses/LICENSE-2.0.
- [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) (BSD 3-Clause, Copyright (c) 2016-2024
  HangZhou YuShu TECHNOLOGY CO.,LTD.). `deploy/unitree_mujoco.patch` modifies its simulator (G1 scene settings and
  a self-releasing elastic band).
- The nominal joint friction of `src/instanttrack/g1_real` follows the actuator model of unitree_rl_lab
  (`unitree_actuators.py`).
