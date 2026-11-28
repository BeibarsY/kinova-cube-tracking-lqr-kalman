#!/usr/bin/env python3
"""Robot-side Cartesian speed cap (backup for the software limit). No motion.

    show                 print soft limits of CARTESIAN_JOYSTICK / CARTESIAN_TRAJECTORY
    set <m/s>            set CARTESIAN_JOYSTICK linear twist soft limit (API twist runs in it)
    reset                restore factory value (was 0.25 m/s on 2026-11-25)

NOTE: the same limit also slows the Kinova handheld joystick in Cartesian mode.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from google.protobuf import text_format  # noqa: E402
from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient  # noqa: E402
from kortex_api.autogen.messages import ControlConfig_pb2 as CC  # noqa: E402

from robt615.kortex_io import KortexIO  # noqa: E402

MODES = ("CARTESIAN_JOYSTICK", "CARTESIAN_TRAJECTORY")


def show(cc):
    for m in MODES:
        info = CC.ControlModeInformation(control_mode=getattr(CC, m))
        lim = cc.GetKinematicSoftLimits(info)
        print(f"{m:22s} twist_linear={lim.twist_linear:.3f} m/s  twist_angular={lim.twist_angular:.1f} deg/s")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("show", "set", "reset"):
        sys.exit(__doc__)
    with KortexIO() as io:
        cc = ControlConfigClient(io.base.router)
        if sys.argv[1] == "set":
            v = float(sys.argv[2])
            if not 0.01 <= v <= 0.25:
                sys.exit("refused: limit must be in [0.01, 0.25] m/s")
            cc.SetTwistLinearSoftLimit(CC.TwistLinearSoftLimit(
                control_mode=CC.CARTESIAN_JOYSTICK, twist_linear_soft_limit=v))
            print(f"set CARTESIAN_JOYSTICK twist_linear soft limit = {v} m/s")
        elif sys.argv[1] == "reset":
            cc.ResetTwistLinearSoftLimit(CC.ControlModeInformation(control_mode=CC.CARTESIAN_JOYSTICK))
            print("reset CARTESIAN_JOYSTICK twist_linear soft limit to factory")
        show(cc)


if __name__ == "__main__":
    main()
