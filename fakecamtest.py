"""
hands_to_file_sim.py
- MediaPipe hands from webcam
- Simulated depth from hand bbox size
- Deprojection to camera 3D (placeholder intrinsics)
- EMA smoothing + velocity + +150ms prediction
- Writes CSV log and updates latest_point.json with {'t', 'seq', 'point_struct', 'pred_point_struct', 'velocity', 'confidence'}
"""

import cv2, mediapipe as mp, numpy as np, time, csv, json, os
from collections import deque

# --------- CONFIG ------------
LOG_CSV = "0304_log.csv"
LATEST_JSON = "latest_point0304.json"
SIM_DEPTH_AT_BBOX_HEIGHT = 0.6   # meters: depth when bbox height == SIM_REFERENCE_BBOX_H
SIM_REFERENCE_BBOX_H = 200       # px -> reference distance mapping
PREDICT_MS = 150                 # predictive horizon in milliseconds
SMOOTH_ALPHA = 0.75              # EMA smoothing factor (0..1) higher = smoother/more lag
MIN_FPS = 10
# assumed intrinsics (replace with real intrinsics from camera later)
FX = 600.0; FY = 600.0; PPX = 320.0; PPY = 240.0
MAX_HANDS = 6
# ------------------------------

mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=MAX_HANDS,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
# optionally force size to 640x480 if webcam supports it
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

# logging CSV
fieldnames = [
    "seq","t","u","v","depth_m","Xc","Yc","Zc",
    "Xs","Ys","Zs","vx","vy","vz","pred_X","pred_Y","pred_Z","confidence","fps"
]
log_file = open(LOG_CSV, "w", newline="")
log_writer = csv.DictWriter(log_file, fieldnames=fieldnames)
log_writer.writeheader()

# state
seq = 0
prev_time = None
prev_struct_pt = None
ema_pt = None
vel_hist = deque(maxlen=5)

def simulate_depth_from_bbox(bbox_h_px):
    # simple inverse relation: bigger bbox -> closer -> smaller depth
    if bbox_h_px <= 0:
        return SIM_DEPTH_AT_BBOX_HEIGHT
    depth = SIM_DEPTH_AT_BBOX_HEIGHT * (SIM_REFERENCE_BBOX_H / float(bbox_h_px))
    depth = max(0.2, min(4.0, depth))  # clamp
    return depth

def deproject(u, v, depth, fx=FX, fy=FY, ppx=PPX, ppy=PPY):
    x = (u - ppx) / fx
    y = (v - ppy) / fy
    Xc = depth * x
    Yc = depth * y
    Zc = depth
    return np.array([Xc, Yc, Zc], dtype=np.float32)

def ema(prev, new, alpha=SMOOTH_ALPHA):
    if prev is None:
        return new
    return alpha * prev + (1 - alpha) * new

def predict(curr, vel, predict_ms=PREDICT_MS):
    t = predict_ms / 1000.0
    return curr + vel * t

def choose_active(hands_list):
    # hands_list: [{'u','v','depth','cam_pt','confidence'}]
    if not hands_list:
        return None
    # choose lowest Z (closest)
    return min(hands_list, key=lambda h: h['depth'])

def write_latest_json(path, data):
    # atomic write
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)

try:
    print("Starting webcam. Press ESC to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No frame from webcam, exiting.")
            break
        t0 = time.time()
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands_detector.process(img_rgb)

        hands_list = []
        if res.multi_hand_landmarks:
            for handlm in res.multi_hand_landmarks:
                h, w, _ = frame.shape
                lm = handlm.landmark[8]  # index fingertip
                u = int(lm.x * w)
                v = int(lm.y * h)

                # compute hand bbox height from landmarks
                xs = [int(p.x * w) for p in handlm.landmark]
                ys = [int(p.y * h) for p in handlm.landmark]
                miny, maxy = min(ys), max(ys)
                bbox_h = max(1, maxy - miny)

                depth_m = simulate_depth_from_bbox(bbox_h)
                cam_pt = deproject(u, v, depth_m)

                confidence = 0.9
                hands_list.append({
                    "u": u, "v": v, "depth": depth_m, "cam_pt": cam_pt, "confidence": confidence
                })

        active = choose_active(hands_list)
        fps = 1.0 / (t0 - prev_time) if prev_time else 0.0
        prev_time = t0

        if active is not None:
            cam_pt = active['cam_pt']
            depth = active['depth']
            # for now camera coords == structure coords (no extrinsic)
            struct_pt = cam_pt.copy()

            # smoothing (EMA)
            ema_pt = ema(ema_pt, struct_pt)

            # velocity estimate
            if prev_struct_pt is not None:
                dt = max(1e-6, t0 - prev_ts)
                vel = (ema_pt - prev_struct_pt) / dt
            else:
                vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)

            vel_hist.append(vel)
            vel_avg = np.mean(np.vstack(vel_hist), axis=0)

            pred = predict(ema_pt, vel_avg, PREDICT_MS)

            # update latest json (structure coordinates)
            latest = {
                "seq": seq,
                "t": t0,
                "point_cam": cam_pt.tolist(),
                "point_struct": ema_pt.tolist(),
                "pred_point_struct": pred.tolist(),
                "velocity": vel_avg.tolist(),
                "confidence": active['confidence'],
                "fps": fps
            }
            write_latest_json(LATEST_JSON, latest)

            # log CSV
            row = {
                "seq": seq, "t": t0,
                "u": active['u'], "v": active['v'],
                "depth_m": depth, "Xc": cam_pt[0], "Yc": cam_pt[1], "Zc": cam_pt[2],
                "Xs": ema_pt[0], "Ys": ema_pt[1], "Zs": ema_pt[2],
                "vx": vel_avg[0], "vy": vel_avg[1], "vz": vel_avg[2],
                "pred_X": pred[0], "pred_Y": pred[1], "pred_Z": pred[2],
                "confidence": active['confidence'], "fps": fps
            }
            log_writer.writerow(row)
            log_file.flush()

            # draw for debugging
            cv2.circle(frame, (active['u'], active['v']), 6, (0,255,0), -1)
            cv2.putText(frame, f"P:{pred[0]:.2f},{pred[1]:.2f},{pred[2]:.2f}", (active['u']+10, active['v']),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

            prev_struct_pt = ema_pt.copy()
            prev_ts = t0
            seq += 1
        else:
            cv2.putText(frame, "No hand", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            # still write an empty/latest with no active point (optional)
            empty = {"seq": seq, "t": t0, "point_struct": None}
            write_latest_json(LATEST_JSON, empty)

        cv2.imshow("hands_sim_no_udp", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == 27:  # ESC
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    log_file.close()
    print("Saved log:", LOG_CSV)
    print("Saved latest point file:", LATEST_JSON)