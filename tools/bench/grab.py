import os, re, struct, subprocess, sys, numpy as np, cv2
env = dict(os.environ, DISPLAY=':0')
tree = subprocess.run(['xwininfo', '-root', '-tree'], capture_output=True, text=True, env=env).stdout
wid = re.search(r'(0x[0-9a-f]+) "Detections": \(\)', tree).group(1)
raw = subprocess.run(['xwd', '-silent', '-id', wid], capture_output=True, env=env).stdout
h = struct.unpack('>25I', raw[:100]); w, hh, bpl, ncol = h[4], h[5], h[12], h[19]; bpp = h[11] // 8
img = np.frombuffer(raw[h[0] + ncol * 12:h[0] + ncol * 12 + bpl * hh], np.uint8).reshape(hh, bpl)[:, :w * bpp].reshape(hh, w, bpp)[:, :, :3]
cv2.imwrite(sys.argv[1], cv2.resize(np.ascontiguousarray(img[78:958, 146:1710]), (1280, 720)))
