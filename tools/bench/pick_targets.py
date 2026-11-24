"""Capture the PC UI's Detections window and pick textured ROI targets reachable within pitch travel."""
import json, struct, subprocess, sys
import cv2, numpy as np
out, pitch_now_rad = sys.argv[1], float(sys.argv[2])
import os, re
env = dict(os.environ, DISPLAY=':0')
tree = subprocess.run(['xwininfo', '-root', '-tree'], capture_output=True, text=True, env=env).stdout
wid = re.search(r'(0x[0-9a-f]+) "Detections": \(\)', tree).group(1)        # the client window, not the frame
raw = subprocess.run(['xwd', '-silent', '-id', wid], capture_output=True, env=env).stdout
h = struct.unpack('>25I', raw[:100]); w, hh, bpl, ncol = h[4], h[5], h[12], h[19]
B_PP = h[11] // 8   # 3 (packed 24 bpp) or 4 bytes per pixel, depending on the window's visual
img = np.frombuffer(raw[h[0] + ncol * 12:h[0] + ncol * 12 + bpl * hh], np.uint8).reshape(hh, bpl)[:, :w * B_PP].reshape(hh, w, B_PP)[:, :, :3]
# Video area: rows/columns that are not the window's flat grey background (toolbar rows excluded).
bg = np.abs(img.astype(int) - img[-2, -2].astype(int)).sum(axis=2) > 12
body = bg[70:]
rows = np.where(body.mean(axis=1) > 0.5)[0] + 70; cols = np.where(bg[rows[0]:rows[-1]].mean(axis=0) > 0.5)[0]
top, bottom, left, right = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
vw, vh = right - left, bottom - top
frame = cv2.resize(np.ascontiguousarray(img[top:bottom, left:right]), (1280, 720))
cv2.imwrite(out.replace('.json', '.png'), frame)
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
mask = np.zeros_like(gray); mask[118:575, 20:1165] = 255            # HUD tapes, banner, status bars excluded
mask[60:360, 0:470] = 0                   # the UI menu, when open
pts = cv2.goodFeaturesToTrack(gray, 4000, 0.05, 3, mask=mask)
pts = pts.reshape(-1, 2) if pts is not None else np.zeros((0, 2))
px_per_rad = 720 / np.radians(73.0)
y_max = min(570, 360 + (pitch_now_rad - np.radians(-10 + 2)) * px_per_rad)   # 2 deg margin above the -10 limit
B = int(sys.argv[3]) if len(sys.argv) > 3 else 96; cands = []
for cy in range(118 + B // 2, int(y_max) - B // 2 + 1, 12):
    for cx in range(20 + B // 2, 1165 - B // 2 + 1, 12):
        n = int(((abs(pts[:, 0] - cx) < B / 2 - 3) & (abs(pts[:, 1] - cy) < B / 2 - 3)).sum())
        cands.append((n, cx, cy))
cands.sort(reverse=True); chosen = []
for n, cx, cy in cands:
    if all(np.hypot(cx - x, cy - y) >= 160 for _, x, y in chosen): chosen.append((n, cx, cy))
    if len(chosen) == 8: break
targets = {f't{i}': [cx, cy, B, B] for i, (n, cx, cy) in enumerate(chosen)}
json.dump(dict(targets=targets, corners=[c[0] for c in chosen], y_max=round(y_max), video=[int(left), int(top), int(vw), int(vh)]), open(out, 'w'))
for name, (cx, cy, bw, bh) in targets.items():
    cv2.rectangle(frame, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), (0, 0, 255), 2)
    cv2.putText(frame, name, (cx - bw // 2, cy - bh // 2 - 4), 0, .6, (0, 0, 255), 2)
cv2.line(frame, (0, int(y_max)), (1280, int(y_max)), (255, 0, 0), 1)
cv2.imwrite(out.replace('.json', '-boxes.png'), frame)
print(json.dumps(dict(targets=targets, corners=[c[0] for c in chosen], y_max=round(y_max))))
