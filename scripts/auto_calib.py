#!/usr/bin/env python3
"""Stage 1, semi-automatic: the ROBOT visits calibration points, the operator only puts the
cube under the gripper and presses C.

Start: jog the gripper roughly above the middle of the foam, close keyboard_jog.py and
calib_homography.py (they hold the arm / the ZED), then run this. The current tool (x, y) is
the grid centre; the grid is centre + 4 corners + 1 edge point, +-SPREAD m, at z = Z_CAPTURE,
gripper pointing down. Points are clamped into the workspace box.

Flow per point:
    robot moves (checked joint motion: IK + FK path check, peak joint speed <= 8 deg/s,
    watchdog) -> "put the cube under the gripper, press C" -> 0.6 s capture (cube centroid +
    tool xy) -> pair saved, H refitted -> after 1.5 s the robot goes to the next point.
Motion ONLY starts on a key press (Enter at the start, C/S per point): the operator's hands
are at the keyboard, not at the robot.

Keys: Enter start / continue   C capture + next   S skip point   Space STOP motion   Q quit
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import calib_homography as ch  # noqa: E402
from move_to_pose import MoveRefused, move_checked  # noqa: E402
from robt615.kortex_io import KortexIO  # noqa: E402
from robt615.safety import WorkspaceBox  # noqa: E402
from robt615.vision import RedCubeDetector, ZedCamera, apply_h, load_cfg  # noqa: E402

SPREAD = 0.09
Z_CAPTURE = 0.22          # base protection zone top 0.17 + 0.03 check margin + 2 cm
THETA = (180.0, 0.0, 0.0)
JOINT_SPEED = 8.0
BOX_MARGIN = 0.01
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
K = {"enter": {13, 10, 141}, "space": {32}, "c": {ord("c"), ord("C"), 1089, 1057},
     "s": {ord("s"), ord("S"), 1099, 1067}, "q": {ord("q"), ord("Q"), 27, 1081, 1049}}


def grid(cx, cy, box, spread=SPREAD):
    offs = [(0, 0), (-1, -1), (-1, 1), (1, 1), (1, -1), (0, 1)]
    pts = []
    for ox, oy in offs:
        x = min(max(cx + ox * spread, box.lo[0] + BOX_MARGIN), box.hi[0] - BOX_MARGIN)
        y = min(max(cy + oy * spread, box.lo[1] + BOX_MARGIN), box.hi[1] - BOX_MARGIN)
        if all(np.hypot(x - p[0], y - p[1]) > 0.03 for p in pts):
            pts.append((round(x, 4), round(y, 4), Z_CAPTURE))
    return pts


class Overlay:
    def __init__(self):
        self.f = ImageFont.truetype(FONT, 22)
        self.fb = ImageFont.truetype(FONT_B, 30)

    def draw(self, bgr, title, color, lines):
        im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, im.width, 48], fill=color)
        d.text((12, 8), title, font=self.fb, fill=(255, 255, 255))
        y = 56
        for t in lines:
            d.text((12, y), t, font=self.f, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
            y += 28
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="back up and clear existing pairs")
    ap.add_argument("--centre", type=float, nargs=2, default=None, help="grid centre x y (default: current tool)")
    ap.add_argument("--spread", type=float, default=SPREAD)
    ap.add_argument("--wrist", action="store_true",
                    help="measure the cube position with the wrist camera (config/wrist_calib.yaml)")
    ap.add_argument("--points", type=float, nargs="+", default=None,
                    help="explicit points x1 y1 x2 y2 ... (instead of the grid)")
    a = ap.parse_args()
    busy = subprocess.run(["pgrep", "-f", "scripts/(keyboard_jog|calib_homography).py"],
                          capture_output=True, text=True).stdout.split()
    if busy:
        sys.exit(f"refused: close keyboard_jog / calib_homography first (pids {busy})")

    box = WorkspaceBox.from_yaml(os.path.join(ROOT, "config", "workspace.yaml"))
    zcfg = load_cfg(os.path.join(ROOT, "config", "zed.yaml"))
    if a.fresh and os.path.exists(ch.PAIRS):
        os.rename(ch.PAIRS, ch.PAIRS.replace(".csv", time.strftime("_%Y%m%d_%H%M%S.bak.csv")))
    rows = ch.load_pairs()
    os.makedirs(ch.IMG_DIR, exist_ok=True)
    det, cam, ov = RedCubeDetector(zcfg), ZedCamera(zcfg).start(), Overlay()
    wcam = wdet = wcal = None
    if a.wrist:
        wcfg = load_cfg(os.path.join(ROOT, "config", "wrist_cam.yaml"))
        wcal = load_cfg(os.path.join(ROOT, "config", "wrist_calib.yaml"))
        wcam, wdet = ZedCamera(wcfg).start(), RedCubeDetector(wcfg)
        Jinv, p0w = np.linalg.inv(np.array(wcal["J_px_per_m"])), np.array(wcal["p0_px"])
    win = "auto calib"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    log_lines = []

    def log(m):
        print(m, flush=True)
        log_lines.append(m)

    with KortexIO() as io:
        if io.servoing_mode() != "SINGLE_LEVEL_SERVOING":
            sys.exit("refused: servoing mode")
        log("arm state: " + io.clear_faults_if_any())
        fb = io.cyclic.RefreshFeedback()
        cx, cy = a.centre if a.centre else (fb.base.tool_pose_x, fb.base.tool_pose_y)
        pts = []
        cand = ([(a.points[k], a.points[k + 1], Z_CAPTURE) for k in range(0, len(a.points) - 1, 2)]
                if a.points else grid(cx, cy, box, a.spread))
        for p in cand:
            # unreachable (reach ~0.46-0.48 m pointing down) or path problem -> pull towards centre
            for shrink in (1.0, 0.8, 0.6, 0.4):
                q = (round(cx + shrink * (p[0] - cx), 4), round(cy + shrink * (p[1] - cy), 4), p[2])
                try:
                    move_checked(io, box, q, THETA, JOINT_SPEED, False, lambda m: None)
                    pts.append(q)
                    break
                except MoveRefused as e:
                    log(f"point {q} not usable ({str(e)[:60]}), pulling in")
        if len(pts) < (1 if a.points else 4):
            sys.exit(f"refused: only {len(pts)} reachable points around ({cx:.3f}, {cy:.3f}) - jog closer to the base")
        log(f"grid centre ({cx:.3f}, {cy:.3f}); points: {pts}")
        H, fit, loo = (ch.solve(rows, cam.frame()[0].shape, zcfg) if len(rows) >= 4 else (None, None, None))

        state, i, msg = "START", 0, ""
        stop_ev = threading.Event()
        mover = {"thread": None, "result": None, "error": None}
        t_next = None
        pose = (cx, cy, fb.base.tool_pose_z)

        def start_move(k):
            stop_ev.clear()
            mover.update(result=None, error=None)

            def run():
                try:
                    mover["result"] = move_checked(io, box, pts[k], THETA, JOINT_SPEED, True, log, stop_ev)
                except MoveRefused as e:
                    mover["error"] = f"refused: {e}"
                except Exception as e:  # noqa: BLE001
                    mover["error"] = f"error: {e}"
            mover["thread"] = threading.Thread(target=run, daemon=True)
            mover["thread"].start()

        while True:
            img, _, _ = cam.frame()
            d = det.detect(img)
            wd = wdet.detect(wcam.frame()[0]) if wcam else None
            if state != "MOVING":
                f = io.cyclic.RefreshFeedback()
                pose = (f.base.tool_pose_x, f.base.tool_pose_y, f.base.tool_pose_z)
            # ----- state machine -----
            if state == "MOVING" and not mover["thread"].is_alive():
                r, err = mover["result"], mover["error"]
                if err or not r or not r["ok"]:
                    state, msg = "HALTED", (err or (r and (r.get("reason") or r.get("event"))) or "?")
                else:
                    state, msg = "WAIT_CUBE", ""
            if state == "NEXT" and time.perf_counter() >= t_next:
                if i >= len(pts):
                    state = "DONE"
                else:
                    state = "MOVING"
                    start_move(i)
            # ----- drawing -----
            vis = img.copy()
            cv2.polylines(vis, [det.roi_poly], True, (255, 200, 0), 1)
            if d:
                x0, y0, w, h = d.bbox
                cv2.rectangle(vis, (x0, y0), (x0 + w, y0 + h), (0, 255, 0), 2)
                cv2.drawMarker(vis, (int(d.u), int(d.v)), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
            for r_ in rows:
                cv2.circle(vis, (int(float(r_["u"])), int(float(r_["v"]))), 6, (255, 0, 255), 2)
            if H is not None:
                g = np.linalg.inv(H) @ np.array([pose[0], pose[1], 1.0])
                cv2.drawMarker(vis, (int(g[0] / g[2]), int(g[1] / g[2])), (0, 0, 255),
                               cv2.MARKER_TILTED_CROSS, 24, 2)
            n_pt = f"точка {min(i + 1, len(pts))}/{len(pts)}"
            titles = {
                "START": ("Нажмите Enter — робот поедет к первой точке", (46, 125, 50)),
                "MOVING": (f"Робот едет ({n_pt}) — не подходите. Пробел = СТОП", (21, 101, 192)),
                "WAIT_CUBE": (f"{n_pt}: положите кубик ПОД гриппер, затем нажмите C", (199, 119, 0)),
                "NEXT": ("Записано. Робот сейчас поедет дальше…", (21, 101, 192)),
                "HALTED": ("Остановлено. Enter — повторить точку, S — пропустить, Q — выход", (176, 0, 32)),
                "DONE": ("Готово! Все точки пройдены. Q — выход", (46, 125, 50)),
            }
            title, color = titles[state]
            if wcam:
                off = (np.hypot(wd.u - p0w[0], wd.v - p0w[1]) * wcal["mm_per_px"] / 10) if wd else None
                lines_w = (f"камера запястья: кубик {'в ' + format(off, '.0f') + ' см от оси гриппера' if wd else 'НЕ ВИДЕН'}"
                           + ("  (слишком далеко, подвиньте ближе)" if off and off > 7 else ""))
            lines = [f"кубик: {'виден' if d else 'НЕ ВИДЕН'}   пар записано: {len(rows)}   "
                     f"гриппер x={pose[0]:+.3f} y={pose[1]:+.3f} z={pose[2]:+.3f}"]
            if H is not None:
                lines.append(f"гомография: ошибка подгонки {np.sqrt(np.mean(fit**2))*1000:.1f} мм"
                             + (f", проверка без точки {np.sqrt(np.mean(loo**2))*1000:.1f} мм (макс {loo.max()*1000:.1f})"
                                if loo is not None else ""))
            if wcam:
                lines.append(lines_w)
            if msg:
                lines.append(msg)
            lines.append("C записать   S пропустить   Пробел СТОП   Q выход")
            cv2.imshow(win, ov.draw(vis, title, color, lines))
            k = cv2.waitKeyEx(20)
            if k == -1:
                continue
            k &= 0xFFFFF
            if k in K["space"]:
                stop_ev.set()
                if state == "MOVING":
                    msg = "СТОП нажат"
                elif state == "NEXT":
                    state, msg = "HALTED", "СТОП нажат"
            elif k in K["q"]:
                stop_ev.set()
                if mover["thread"] is not None:
                    mover["thread"].join(timeout=15)
                break
            elif k in K["enter"] and state in ("START", "HALTED"):
                state = "MOVING"
                start_move(i)
            elif k in K["s"] and state in ("WAIT_CUBE", "HALTED"):
                i += 1
                state, t_next, msg = "NEXT", time.perf_counter() + 1.5, "точка пропущена"
            elif k in K["c"] and state == "WAIT_CUBE":
                us, vs, areas, ps, ths, last = [], [], [], [], [], -1
                wus, wvs, wlast = [], [], -1
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < ch.CAPTURE_S:
                    fimg, _, sq = cam.frame()
                    if sq != last:
                        last = sq
                        dd = det.detect(fimg)
                        if dd:
                            us.append(dd.u); vs.append(dd.v); areas.append(dd.area)
                        f = io.cyclic.RefreshFeedback()
                        ps.append((f.base.tool_pose_x, f.base.tool_pose_y, f.base.tool_pose_z))
                        ths.append((f.base.tool_pose_theta_x, f.base.tool_pose_theta_y, f.base.tool_pose_theta_z))
                    if wcam:
                        wimg, _, wsq = wcam.frame()
                        if wsq != wlast:
                            wlast = wsq
                            w_ = wdet.detect(wimg)
                            if w_:
                                wus.append(w_.u); wvs.append(w_.v)
                    time.sleep(0.005)
                ps = np.array(ps)
                if len(us) < 8:
                    msg = f"НЕ записано: кубик виден только в {len(us)} кадрах — уберите руку, проверьте кубик"
                elif wcam and len(wus) < 5:
                    msg = "НЕ записано: камера запястья не видит кубик — подвиньте его ближе под гриппер"
                elif wcam and np.hypot(np.median(wus) - p0w[0], np.median(wvs) - p0w[1]) * wcal["mm_per_px"] > 70:
                    msg = "НЕ записано: кубик дальше 7 см от оси гриппера — подвиньте ближе"
                elif max(np.std(us), np.std(vs)) > ch.MAX_PX_STD:
                    msg = "НЕ записано: кубик дрожит/двигается — уберите руку и нажмите C ещё раз"
                else:
                    n = len(rows) + 1
                    name = os.path.join(ch.IMG_DIR, f"auto_{n:02d}_{time.strftime('%H%M%S')}.png")
                    cv2.imwrite(name, fimg)
                    pm, tm = ps.mean(0), np.array(ths).mean(0)
                    tool_xy = pm[:2].copy()
                    wu = wv = ""
                    if wcam:
                        wu, wv = float(np.median(wus)), float(np.median(wvs))
                        a_ = np.radians(THETA[2])
                        Rz = np.array([[np.cos(a_), -np.sin(a_)], [np.sin(a_), np.cos(a_)]])
                        pm = pm.copy()
                        pm[:2] = tool_xy + Rz @ Jinv @ (np.array([wu, wv]) - p0w)
                        cv2.imwrite(os.path.join(ch.IMG_DIR, f"auto_{len(rows) + 1:02d}_wrist.png"), wimg)
                    rows.append({"n": str(n), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "u": f"{np.mean(us):.2f}", "v": f"{np.mean(vs):.2f}",
                                 "u_std": f"{np.std(us):.2f}", "v_std": f"{np.std(vs):.2f}",
                                 "area": str(int(np.mean(areas))), "x": f"{pm[0]:.5f}",
                                 "y": f"{pm[1]:.5f}", "z": f"{pm[2]:.5f}", "theta_x": f"{tm[0]:.2f}",
                                 "theta_y": f"{tm[1]:.2f}", "theta_z": f"{tm[2]:.2f}",
                                 "image": os.path.relpath(name, ROOT),
                                 "tool_x": f"{tool_xy[0]:.5f}", "tool_y": f"{tool_xy[1]:.5f}",
                                 "wrist_u": f"{wu:.2f}" if wu != "" else "",
                                 "wrist_v": f"{wv:.2f}" if wv != "" else "",
                                 "source": "wrist" if wcam else "tool"})
                    ch.write_pairs(rows)
                    if len(rows) >= 4:
                        H, fit, loo = ch.solve(rows, fimg.shape, zcfg)
                    msg = f"пара {n} записана: пиксель ({np.mean(us):.0f}, {np.mean(vs):.0f}) -> ({pm[0]:+.3f}, {pm[1]:+.3f})"
                    log(msg)
                    i += 1
                    state, t_next = "NEXT", time.perf_counter() + 1.5
    cam.stop()
    if wcam:
        wcam.stop()
    cv2.destroyAllWindows()
    if len(rows) >= 4:
        print(f"homography saved to {ch.OUT}")


if __name__ == "__main__":
    main()
