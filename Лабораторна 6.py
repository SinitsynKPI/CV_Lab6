import argparse, os, sys, json
import cv2
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.optimize import linear_sum_assignment

SCALE           = 0.5     
DIFF_THR        = 35       
LINK_DIST       = 16.0    
PT_STRIDE       = 3        
MIN_PERSON_AREA = 350     
BODY_DEV_THR    = 0.30     
MAX_PLAYERS     = 4
MIN_CONTRAST    = 110   
MAX_ELONG       = 10.0    
BODY_LEN        = 50      
BALL_PAD        = 12     
PLAYER_GATE     = 160     
BALL_GATE       = 140
BALL_V_MIN, BALL_S_MIN = 235, 25
BALL_H          = (12, 45)
BALL_AREA       = (6, 220)


def read_scaled(cap, idx=None):
    if idx is not None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, f = cap.read()
    if not ok or f is None:
        return None
    return cv2.resize(f, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


def build_background(cap, n_samples=40):
    if not cap.isOpened():
        raise RuntimeError("Не вдалося відкрити відеофайл.")

    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    if n > 0:
        indices = np.linspace(0, max(0, n - 1), min(n_samples, n)).astype(int)
        for idx in indices:
            frame = read_scaled(cap, int(idx))
            if frame is not None:
                frames.append(frame)

    if not frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for _ in range(n_samples):
            ok, f = cap.read()
            if not ok or f is None:
                break
            frames.append(cv2.resize(f, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA))

    if not frames:
        raise RuntimeError("Не вдалося прочитати кадри для побудови фону.")

    bg = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return bg


def stabilize(frame, bg_gray):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(bg_gray, g)
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    out = cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]),
                         flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, (dx, dy)


def foreground_mask(fs, bg_blur):
    fb = cv2.GaussianBlur(fs, (5, 5), 0)
    d = cv2.absdiff(fb, bg_blur).max(axis=2)
    m = (d > DIFF_THR).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return m, fb, d


def ball_candidates_mask(fs):
    hsv = cv2.cvtColor(fs, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((v >= BALL_V_MIN) & (s >= BALL_S_MIN) & (h >= BALL_H[0]) & (h <= BALL_H[1])).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return m


def cluster_points(mask, stride=PT_STRIDE, dist=LINK_DIST):
    ys, xs = np.nonzero(mask[::stride, ::stride])
    if len(xs) < 2:
        return np.empty((0, 2)), np.array([], dtype=int), None
    pts = np.column_stack([xs * stride, ys * stride]).astype(np.float64)
    Z = linkage(pts, method='single')
    labels = fcluster(Z, t=dist, criterion='distance')
    return pts, labels, Z


def cluster_features(pts):
    c = pts.mean(0)
    cov = np.cov((pts - c).T) if len(pts) > 2 else np.eye(2)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    elong = np.sqrt(ev[0] / max(ev[1], 1e-6))
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    return dict(center=c, area=len(pts) * PT_STRIDE ** 2, elong=float(elong),
                bbox=(x0, y0, x1, y1), w=x1 - x0, h=y1 - y0)


def is_shadow_blob(P, fb, bg_blur):
    xs = np.clip(P[:, 0].astype(int), 0, fb.shape[1] - 1)
    ys = np.clip(P[:, 1].astype(int), 0, fb.shape[0] - 1)

    fg_patch = fb[ys, xs].astype(np.float32)
    bg_patch = bg_blur[ys, xs].astype(np.float32)

    fg_gray = 0.114 * fg_patch[:, 0] + 0.587 * fg_patch[:, 1] + 0.299 * fg_patch[:, 2]
    bg_gray = 0.114 * bg_patch[:, 0] + 0.587 * bg_patch[:, 1] + 0.299 * bg_patch[:, 2]

    dark_diff = bg_gray - fg_gray
    frac_darker = float(np.mean(dark_diff > 18.0))

    color_diff = np.linalg.norm(fg_patch - bg_patch, axis=1)
    frac_strong = float(np.mean(color_diff > 85.0))

    hsv_patch = cv2.cvtColor(fg_patch.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    frac_bright = float(np.mean(hsv_patch[:, 2] > 165))

    if frac_darker > 0.75 and frac_strong < 0.35 and frac_bright < 0.15:
        return True
    return False


def classify_cluster(f, contrast):
    if f['area'] < MIN_PERSON_AREA:
        return 'noise'
    if min(f['w'], f['h']) < 14:
        return 'noise'
    if contrast < MIN_CONTRAST or f['elong'] > MAX_ELONG:
        return 'noise'
    return 'person'


def calibrate_axis(cap, bg_gray, bg_blur, n=30):
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); axes = []
    for i in np.linspace(0, nf - 1, n).astype(int):
        f = read_scaled(cap, i)
        if f is None:
            continue
        fs, _ = stabilize(f, bg_gray)
        m, fb, d = foreground_mask(fs, bg_blur)
        pts, lab, _ = cluster_points(m)
        for l in np.unique(lab):
            P = pts[lab == l]
            ft = cluster_features(P)
            if ft['area'] < 3000 or ft['elong'] < 3:
                continue
            c = P.mean(0); w, V = np.linalg.eigh(np.cov((P - c).T)); ax = V[:, 1]
            axes.append(ax if ax[0] > 0 else -ax)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ax = np.median(np.array(axes), axis=0) if axes else np.array([0.88, 0.47])
    return ax / np.linalg.norm(ax)


def body_of_blob(P, axis, length=BODY_LEN):
    t = (P - P.mean(0)) @ axis
    sel = P[t > t.max() - length]
    if len(sel) < 5:
        return None
    x0, y0 = sel.min(0); x1, y1 = sel.max(0)
    return dict(center=sel.mean(0), bbox=(x0, y0, x1 + PT_STRIDE, y1 + PT_STRIDE), area=len(sel) * PT_STRIDE ** 2)


class PlayerTracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def update(self, dets):
        ids = list(self.tracks.keys())
        if ids and dets:
            C = np.array([[np.linalg.norm(self.tracks[i]['center'] - d['center']) for d in dets] for i in ids])
            r, c = linear_sum_assignment(C)
            used_d = set()
            for ri, ci in zip(r, c):
                if C[ri, ci] < PLAYER_GATE:
                    t = self.tracks[ids[ri]]
                    t['center'] = 0.6 * d_center(dets[ci]) + 0.4 * t['center']
                    t['bbox'] = dets[ci]['bbox']; t['lost'] = 0
                    t['path'].append(tuple(t['center'])); used_d.add(ci)
                else:
                    self.tracks[ids[ri]]['lost'] += 1
            matched = {ids[ri] for ri, ci in zip(r, c) if C[ri, ci] < PLAYER_GATE}
            for i in ids:
                if i not in matched:
                    self.tracks[i]['lost'] += 1
            new = [d for k, d in enumerate(dets) if k not in used_d]
        else:
            for i in ids:
                self.tracks[i]['lost'] += 1
            new = dets
        for d in new:
            if len(self.tracks) < MAX_PLAYERS:
                self.tracks[self.next_id] = dict(center=d_center(d), bbox=d['bbox'], lost=0,
                                                 path=[tuple(d_center(d))])
                self.next_id += 1
        for i in [i for i, t in self.tracks.items() if t['lost'] > 50]:
            del self.tracks[i]
        return {i: t for i, t in self.tracks.items() if t['lost'] == 0}


def d_center(d):
    return np.asarray(d['center'], dtype=np.float64)


class BallTrack:
    def __init__(self, tid, p):
        self.id = tid
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.5
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
        self.kf.statePost = np.array([[p[0]], [p[1]], [0], [0]], np.float32)
        self.lost = 0; self.hits = 1; self.path = [tuple(p)]

    def predict(self):
        s = self.kf.predict(); return s[:2].ravel()

    def correct(self, p):
        s = self.kf.correct(np.array([[p[0]], [p[1]]], np.float32))
        self.lost = 0; self.hits += 1; self.path.append((float(s[0,0]), float(s[1,0])))


class BallTracker:
    def __init__(self, max_tracks=3):
        self.tracks = []; self.next_id = 1; self.max_tracks = max_tracks

    def update(self, cands):
        preds = [t.predict() for t in self.tracks]
        used = set()
        if self.tracks and cands:
            C = np.array([[np.linalg.norm(p - c) for c in cands] for p in preds])
            r, c = linear_sum_assignment(C)
            for ri, ci in zip(r, c):
                if C[ri, ci] < BALL_GATE:
                    self.tracks[ri].correct(cands[ci]); used.add(ci)
                else:
                    self.tracks[ri].lost += 1
            matched = {ri for ri, ci in zip(r, c) if C[ri, ci] < BALL_GATE}
            for k, t in enumerate(self.tracks):
                if k not in matched:
                    t.lost += 1
        else:
            for t in self.tracks:
                t.lost += 1
        for k, c in enumerate(cands):
            if k not in used and len(self.tracks) < self.max_tracks:
                self.tracks.append(BallTrack(self.next_id, c)); self.next_id += 1
        self.tracks = [t for t in self.tracks if t.lost <= 25]
        return [t for t in self.tracks if t.lost == 0]


def detect_balls(fs, person_boxes, static_mask):
    m = ball_candidates_mask(fs)
    m[static_mask > 0] = 0
    n, lab, st, ce = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        cx, cy = ce[i]
        if any(b[0] - BALL_PAD <= cx <= b[2] + BALL_PAD and b[1] - BALL_PAD <= cy <= b[3] + BALL_PAD for b in person_boxes):
            continue
        a = st[i, cv2.CC_STAT_AREA]; w, h = st[i, 2], st[i, 3]
        if BALL_AREA[0] <= a <= BALL_AREA[1] and max(w, h) <= 26 and max(w, h) / max(1, min(w, h)) < 2.6:
            out.append(ce[i])
    return out


COLORS = [(0, 255, 0), (255, 128, 0), (255, 0, 255), (0, 200, 255)]


def draw(fs, players, balls, ball_cands):
    vis = fs.copy()
    for pid, t in players.items():
        x0, y0, x1, y1 = [int(v) for v in t['bbox']]
        pad = 14
        col = COLORS[(pid - 1) % len(COLORS)]
        cv2.rectangle(vis, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad), col, 3)
        cv2.putText(vis, f'Player {pid}', (x0 - pad, y0 - pad - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 3, cv2.LINE_AA)
        pts = np.array(t['path'][-60:], np.int32).reshape(-1, 1, 2)
        if len(pts) > 1:
            cv2.polylines(vis, [pts], False, col, 2, cv2.LINE_AA)
    for b in balls:
        c = tuple(int(v) for v in b.path[-1])
        cv2.circle(vis, c, 18, (0, 255, 255), 3)
        cv2.putText(vis, f'Ball {b.id}', (c[0] + 22, c[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        pts = np.array(b.path[-40:], np.int32).reshape(-1, 1, 2)
        if len(pts) > 1:
            cv2.polylines(vis, [pts], False, (0, 255, 255), 2, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default='20196833-uhd_2161_3840_50fps.mp4')
    ap.add_argument('--out', default='output')
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--debug-frames', type=str, default='')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Відео не знайдено або не відкривається: {os.path.abspath(a.video)}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 50.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    bg = build_background(cap)
    bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_blur = cv2.GaussianBlur(bg, (5, 5), 0)
    cv2.imwrite(os.path.join(a.out, 'background.png'), bg)
    axis = calibrate_axis(cap, bg_gray, bg_blur)
    print('вісь тіні:', axis.round(3))
    static_mask = cv2.dilate(ball_candidates_mask(bg), np.ones((9, 9), np.uint8))

    H, W = bg.shape[:2]
    writer = cv2.VideoWriter(os.path.join(a.out, 'tracked_raw.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W // 2, H // 2))
    ptrk, btrk = PlayerTracker(), BallTracker()
    debug = {int(x) for x in a.debug_frames.split(',') if x}
    log = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    idx = a.start
    while True:
        if a.max_frames and idx - a.start >= a.max_frames:
            break
        f = read_scaled(cap)
        if f is None:
            break
        fs, shift = stabilize(f, bg_gray)
        mask, fb, dmap = foreground_mask(fs, bg_blur)

        pts, labels, Z = cluster_points(mask)
        dets = []
        for lab in np.unique(labels):
            P = pts[labels == lab]
            feat = cluster_features(P)
            contrast = float(np.percentile(dmap[P[:, 1].astype(int), P[:, 0].astype(int)], 95))
            if is_shadow_blob(P, fb, bg_blur):
                continue
            kind = classify_cluster(feat, contrast)
            if kind != 'person':
                continue
            body = body_of_blob(P, axis)
            if body is not None:
                dets.append(body)
        players = ptrk.update(dets)

        cands = detect_balls(fs, [d['bbox'] for d in dets], static_mask)
        balls = btrk.update(cands)

        vis = draw(fs, players, balls, cands)
        cv2.putText(vis, f'frame {idx}  players={len(players)}  balls={len(balls)}', (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(cv2.resize(vis, (W // 2, H // 2), interpolation=cv2.INTER_AREA))
        log.append(dict(frame=idx,
                        players={int(i): [round(float(t['center'][0]), 1), round(float(t['center'][1]), 1)] for i, t in players.items()},
                        balls={int(b.id): [round(b.path[-1][0], 1), round(b.path[-1][1], 1)] for b in balls}))
        if idx in debug:
            cv2.imwrite(os.path.join(a.out, f'debug_{idx}.jpg'), cv2.resize(vis, None, fx=0.5, fy=0.5))
            cv2.imwrite(os.path.join(a.out, f'debug_mask_{idx}.jpg'), cv2.resize(mask, None, fx=0.5, fy=0.5))
        if idx % 200 == 0:
            print(f'frame {idx}/{n_total}: players={len(players)} balls={len(balls)} cands={len(cands)}', flush=True)
        idx += 1
    writer.release()
    json.dump(log, open(os.path.join(a.out, 'tracks.json'), 'w'))
    print('done', idx - a.start, 'frames')


if __name__ == '__main__':
    main()