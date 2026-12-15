"""
Draw ignore zones (benches, beds, play areas, prayer areas…) on a camera view
and print them as YAML ready to paste into config.yaml.

    python tools/draw_zones.py 0                 # webcam
    python tools/draw_zones.py rtsp://...        # IP camera
    python tools/draw_zones.py snapshot.jpg      # an image

Controls:
    left click   add a point to the current zone
    n            finish the current zone and start a new one
    z            undo the last point
    c            clear everything
    s            print the YAML
    q / Esc      print the YAML and quit
"""

import sys

import cv2
import numpy as np


def grab(source):
    src = int(source) if source.isdigit() else source
    img = cv2.imread(src) if isinstance(src, str) else None
    if img is not None:
        return img
    cap = cv2.VideoCapture(src)
    frame = None
    for _ in range(10):          # let auto-exposure settle
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    if frame is None:
        sys.exit(f"Could not read a frame from {source!r}")
    return frame


def to_yaml(zones, w, h):
    zones = [z for z in zones if len(z) >= 3]
    if not zones:
        return "    ignore_zones: []"
    lines = ["    ignore_zones:"]
    for z in zones:
        pts = ", ".join(f"[{x / w:.3f}, {y / h:.3f}]" for x, y in z)
        lines.append(f"      - [{pts}]")
    return "\n".join(lines)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    frame = grab(sys.argv[1])
    h, w = frame.shape[:2]
    zones = [[]]

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            zones[-1].append((x, y))

    win = "Draw ignore zones  (click points · n new zone · z undo · s print · q quit)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_click)

    while True:
        view = frame.copy()
        overlay = view.copy()
        for i, z in enumerate(zones):
            if len(z) >= 3:
                cv2.fillPoly(overlay, [np.array(z, np.int32)], (0, 140, 255))
            for p in z:
                cv2.circle(view, p, 4, (0, 255, 255), -1)
            if len(z) >= 2:
                cv2.polylines(view, [np.array(z, np.int32)], i < len(zones) - 1, (0, 200, 255), 2)
        cv2.addWeighted(overlay, 0.3, view, 0.7, 0, view)
        cv2.imshow(win, view)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("n") and len(zones[-1]) >= 3:
            zones.append([])
        elif k == ord("z") and zones[-1]:
            zones[-1].pop()
        elif k == ord("z") and len(zones) > 1:
            zones.pop()
        elif k == ord("c"):
            zones = [[]]
        elif k == ord("s"):
            print(to_yaml(zones, w, h))
        elif k in (ord("q"), 27):
            break

    cv2.destroyAllWindows()
    print("\n# Paste under the camera in config.yaml:\n" + to_yaml(zones, w, h))


if __name__ == "__main__":
    main()
