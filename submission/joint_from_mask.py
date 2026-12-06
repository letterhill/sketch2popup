"""마스크 → 관절 16개 (학습·포즈 추정 모델 없이 OpenCV + numpy + scipy).

정면으로 서 있는 사람 그림을 가정. 흐름:
  1. 마스크 정리 (가장 큰 덩어리, 구멍 메움)
  2. 뼈대: Zhang-Suen 세선화로 두께 1픽셀 선을 만듦 (cv2.ximgproc 없이 numpy 로 구현)
  3. 잔가지 제거: 끝점에서 갈림점까지의 길이가 그 갈림점의 두께(거리 변환 값)보다 짧으면 지움
     (크레용 결, 치맛단의 들쭉날쭉한 모서리 같은 것)
  4. 끝점 분류: 위쪽 가운데 = 머리, 아래쪽 좌우 = 발, 나머지 중 가장 왼쪽·오른쪽 = 손
  5. 뼈대 위 최단 경로 (dijkstra):
       머리 → 두 발 경로가 갈라지는 점 = root(=hip)
       머리 → 손 경로가 몸통 줄기에서 갈라지는 점 → 그 사이 = torso
       머리 중심(두께 최대) ~ torso 사이에서 가장 가는 곳 = neck
       갈림점에서 손·발 쪽으로 가다 몸 밖으로 나오는 곳(두께가 뚝 떨어짐) = 어깨·고관절
       어깨 → 손, 고관절 → 발 경로 길이의 가운데 = 팔꿈치·무릎
  6. 실패한 부분은 평균 인체 비율 템플릿으로 채움 (flags 에 기록)

right/left 는 캐릭터 기준 (화면 왼쪽이 right). 좌표는 입력 마스크(원본) 좌표.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

JOINTS = ['root', 'hip', 'torso', 'neck',
          'right_shoulder', 'right_elbow', 'right_hand', 'left_shoulder', 'left_elbow', 'left_hand',
          'right_hip', 'right_knee', 'right_foot', 'left_hip', 'left_knee', 'left_foot']

# 평균 자세 (마스크 bbox 안에서 (가로 비율, 세로 비율)). 화면 왼쪽 = right.
# 팀 서브셋 dev_full 967장의 관절 주석을 마스크 bbox 로 나눠 관절마다 중앙값 → 좌우 대칭으로 맞춤 (test 는 안 씀).
# neck(턱 밑)·torso 는 COCO 에 없어서 어깨 높이에서 정함
TEMPLATE = {'root': (0.50, 0.698), 'torso': (0.50, 0.43), 'neck': (0.50, 0.36),
            'right_shoulder': (0.348, 0.422), 'right_elbow': (0.23, 0.463), 'right_hand': (0.115, 0.497),
            'right_hip': (0.407, 0.698), 'right_knee': (0.365, 0.815), 'right_foot': (0.334, 0.944)}
# 이전에 손으로 정했던 비율 (비교용)
TEMPLATE_HAND = {'root': (0.50, 0.62), 'torso': (0.50, 0.38), 'neck': (0.50, 0.28),
                 'right_shoulder': (0.38, 0.33), 'right_elbow': (0.24, 0.42), 'right_hand': (0.10, 0.50),
                 'right_hip': (0.42, 0.65), 'right_knee': (0.40, 0.81), 'right_foot': (0.40, 0.97)}

# 8-이웃 (Zhang-Suen 순서 p2..p9: 위부터 시계 방향)
RING = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
NB4_FIRST = [(-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1)]


def clean_mask(mask):
    m = (mask > 127).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        raise ValueError('빈 마스크')
    m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 1, cv2.FILLED)
    return close_outline(out)


def _fill(m01):
    cnts, _ = cv2.findContours(m01, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m01)
    cv2.drawContours(out, cnts, -1, 1, cv2.FILLED)
    return out


def close_outline(m01, thin_ratio=0.35, max_gap=0.45, min_gain=0.4):
    """윤곽선만 잡힌 마스크(선 그림을 분할하면 선만 남는 경우)를 속까지 채움.
    마스크가 볼록 껍질의 35% 보다 가늘 때만: 뼈대 끝점 두 개를 이어 보고, 이어서 생긴 안쪽이
    볼록 껍질의 40% 이상이면 (= 몸 전체를 두르는 열린 윤곽선) 채움. 다리 사이처럼 작은 틈은 안 채움."""
    m01 = m01.astype(np.uint8)
    pts = cv2.findNonZero(m01)
    if pts is None:
        return m01
    hull = cv2.convexHull(pts)
    a_hull = cv2.contourArea(hull)
    if a_hull <= 0 or m01.sum() > thin_ratio * a_hull:
        return m01
    full = _fill(m01)
    if full.sum() - m01.sum() > min_gain * a_hull:      # 이미 닫힌 윤곽선 (clean_mask 밖에서 부를 때)
        return full
    x, y, w, h = cv2.boundingRect(pts)
    sk = thin(m01)
    _, cn = crossing(sk)
    ends = [tuple(int(v) for v in p[::-1]) for p in np.argwhere(cn == 1)]
    D = cv2.distanceTransform(m01, cv2.DIST_L2, 3)
    lw = max(3, int(round(2 * np.median(D[sk > 0])))) if sk.any() else 3
    pairs = sorted(((np.hypot(a[0] - b[0], a[1] - b[1]), a, b) for i, a in enumerate(ends) for b in ends[i + 1:]),
                   key=lambda t: t[0])
    for d, a, b in pairs:
        if d > max_gap * max(w, h):
            break
        mm = m01.copy()
        cv2.line(mm, a, b, 1, lw)
        f = _fill(mm)
        if f.sum() - mm.sum() > min_gain * a_hull:
            return f
    return m01


def head_point(mask, J):
    """머리 가운데 (편집·리그용 보조 점): 목에서 가슴 → 목 방향으로 마스크가 끝나는 곳까지 간 뒤 그 중간.
    limb_rig 가 'head' 없이 머리 끝을 정하는 방식과 같아서, 이 점을 넣어도 자동 관절의 결과는 그대로."""
    m = np.asarray(mask) > 127 if np.asarray(mask).max() > 1 else np.asarray(mask) > 0
    h, w = m.shape
    neck, torso = np.asarray(J['neck'], float), np.asarray(J['torso'], float)
    up = neck - torso
    up = up / max(np.linalg.norm(up), 1e-6)
    top = neck.copy()
    for s in range(1, 2 * max(h, w)):
        q = neck + up * s
        xi, yi = int(round(q[0])), int(round(q[1]))
        if not (0 <= xi < w and 0 <= yi < h):
            break
        if m[yi, xi]:
            top = q
    if np.linalg.norm(top - neck) <= 5:
        top = neck + up * 0.3 * h
    c = (neck + top) / 2
    return [round(float(c[0]), 1), round(float(c[1]), 1)]


def fill_mask(mask):
    """app 용: 0/255 마스크 → 윤곽선만 있으면 속을 채운 0/255 마스크 (가장 큰 덩어리 외의 조각은 그대로 둠)."""
    m = (mask > 127).astype(np.uint8)
    if not m.any():
        return mask
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    big = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    filled = close_outline(_fill(big))
    return ((m | filled) * 255).astype(np.uint8)


# ---------------------------------------------------------------- 뼈대

def _ring(img):
    """패딩된 0/1 이미지 → 가운데 영역의 8-이웃 배열 리스트 (p2..p9)."""
    h, w = img.shape
    return [img[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx] for dy, dx in RING]


def thin(m01):
    """Zhang-Suen 세선화 (벡터화). 0/1 → 0/1 뼈대."""
    img = np.pad(m01.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p = _ring(img)
            c = img[1:-1, 1:-1]
            B = sum(q.astype(np.int16) for q in p)
            A = sum(((p[i] == 0) & (p[(i + 1) % 8] == 1)).astype(np.int16) for i in range(8))
            p2, p3, p4, p5, p6, p7, p8, p9 = p
            if step == 0:
                cond = ((p2 & p4 & p6) == 0) & ((p4 & p6 & p8) == 0)
            else:
                cond = ((p2 & p4 & p8) == 0) & ((p2 & p6 & p8) == 0)
            rem = (c == 1) & (B >= 2) & (B <= 6) & (A == 1) & cond
            if rem.any():
                c[rem] = 0
                changed = True
        if not changed:
            return img[1:-1, 1:-1]


def crossing(sk):
    """뼈대 픽셀마다 (이웃 수, 0→1 전환 수). 전환 수 1 = 끝점, 3 이상 = 갈림점 (계단 모양에 속지 않음)."""
    img = np.pad(sk, 1)
    p = _ring(img)
    nb = sum(q.astype(np.int16) for q in p)
    cn = sum(((p[i] == 0) & (p[(i + 1) % 8] == 1)).astype(np.int16) for i in range(8))
    return nb * sk, cn * sk


def _trace(sk, cn, start, max_len):
    """끝점에서 갈림점까지 따라감 → (경로 픽셀들, 갈림점 또는 None, 길이)."""
    H, W = sk.shape
    path, seen, cur, length = [start], {start}, start, 0.0
    while length <= max_len:
        nxt = None
        for dy, dx in NB4_FIRST:                       # 4-이웃 먼저 → 계단 픽셀을 빠뜨리지 않음
            q = (cur[0] + dy, cur[1] + dx)
            if 0 <= q[0] < H and 0 <= q[1] < W and sk[q] and q not in seen:
                nxt = q
                break
        if nxt is None:
            return path, None, length
        length += math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])
        if cn[nxt] >= 3:
            return path, nxt, length
        path.append(nxt)
        seen.add(nxt)
        cur = nxt
    return path, None, length


def prune(sk, D, k=1.2, c=4.0, iters=8):
    """끝점→갈림점 길이 < k·(갈림점 두께) + c 인 잔가지를 지움. 지울 것이 없을 때까지 반복.
    지웠을 때 뼈대가 둘로 끊어지면 (갈림점이 덩어리로 뭉쳐 잘못 따라간 경우) 되돌림."""
    sk = sk.copy()
    n_comp = cv2.connectedComponents(sk.astype(np.uint8), connectivity=8)[0]
    for _ in range(iters):
        _, cn = crossing(sk)
        removed = False
        for y, x in np.argwhere(cn == 1):
            if not sk[y, x]:
                continue
            _, cn_now = crossing(sk) if removed else (None, cn)
            path, junc, length = _trace(sk, cn_now, (int(y), int(x)), max_len=k * D.max() + c)
            if junc is not None and length < k * D[junc] + c:
                for q in path:
                    sk[q] = 0
                if cv2.connectedComponents(sk.astype(np.uint8), connectivity=8)[0] > n_comp:
                    for q in path:                       # 끊어지면 되돌림
                        sk[q] = 1
                    continue
                removed = True
        if not removed:
            break
    return sk


# ---------------------------------------------------------------- 뼈대 그래프

class SkelGraph:
    """뼈대 픽셀 그래프 (8-이웃, 대각선 √2). 최단 경로용."""

    def __init__(self, sk):
        self.ys, self.xs = np.nonzero(sk)
        idx = -np.ones(sk.shape, np.int64)
        idx[self.ys, self.xs] = np.arange(len(self.ys))
        self.idx = idx
        rows, cols, wts = [], [], []
        H, W = sk.shape
        for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            y2, x2 = self.ys + dy, self.xs + dx
            ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
            j = np.full(len(self.ys), -1)
            j[ok] = idx[y2[ok], x2[ok]]
            ok = j >= 0
            rows.append(np.nonzero(ok)[0])
            cols.append(j[ok])
            wts.append(np.full(ok.sum(), math.hypot(dy, dx)))
        r, c, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(wts)
        n = len(self.ys)
        self.G = coo_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
        self._cache = {}

    def node(self, p):
        return int(self.idx[p[1], p[0]])               # p = (x, y)

    def xy(self, i):
        return np.array([self.xs[i], self.ys[i]], float)

    def path(self, a, b):
        """노드 a → b 최단 경로 (노드 리스트)."""
        if a not in self._cache:
            self._cache[a] = dijkstra(self.G, indices=a, return_predecessors=True)
        dist, pred = self._cache[a]
        if not np.isfinite(dist[b]):
            return None
        out = [b]
        while out[-1] != a:
            out.append(int(pred[out[-1]]))
        return out[::-1]


def _arclen(pts):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]


def _diverge(p1, p2):
    """두 경로(같은 시작점)가 마지막으로 공유하는 위치의 인덱스."""
    k = 0
    while k + 1 < min(len(p1), len(p2)) and p1[k + 1] == p2[k + 1]:
        k += 1
    return k


def _exit_point(g, D, path, lo=0.10, hi=0.70, k=2.5):
    """팔·다리가 몸통 덩어리에 붙는 곳. 손·발 끝에서 거꾸로 걸어가며, 두께가 팔다리 자체 두께
    (끝쪽 30% 의 중앙값)의 k 배 + 2px 를 넘는 첫 곳에서 멈춤. 갈림점에서 경로 길이의 lo~hi 비율 범위로 제한.
    원피스: 치맛단에서 멈춤 / 팔이 몸과 두께가 같으면: lo 위치."""
    pts = np.array([g.xy(i) for i in path])
    s = _arclen(pts)
    L = s[-1]
    d = np.array([D[int(p[1]), int(p[0])] for p in pts])
    tail = d[s >= 0.7 * L]
    thick = float(np.median(tail)) if len(tail) else float(d[-1])
    lim = k * thick + 2.0
    j = len(pts) - 1
    while j > 0 and not (d[max(0, j - 3):j] > lim).all():   # 3픽셀 연속으로 두꺼워지면 몸통 (팔의 작은 혹은 무시)
        j -= 1
    j = int(np.clip(j, np.searchsorted(s, lo * L), np.searchsorted(s, hi * L)))
    return min(j, len(pts) - 2)


def _limb_stats(D, pts, tmax, H):
    """팔다리 경로(몸 밖으로 나온 곳 → 끝)의 두께 비(끝쪽 두께 / 몸통 최대 두께)와 길이(키 대비)."""
    d = np.array([D[int(p[1]), int(p[0])] for p in pts])
    s = _arclen(pts)
    tail = d[s >= 0.3 * s[-1]] if len(d) else d
    return {'thick': float(np.median(tail)) / max(tmax, 1e-6) if len(tail) else 1.0, 'len': float(s[-1]) / H}


def _bend_point(pts, min_dev=1e9):
    """경로 길이의 가운데 (min_dev 를 작게 주면: 현에서 min_dev·길이 이상 벗어난 가장 꺾인 점).
    데이터셋 300장에서 '가장 꺾인 점'보다 '가운데'가 무릎 PCK@0.1 이 0.64 → 0.79 로 좋아서 기본은 가운데."""
    a, b = pts[0], pts[-1]
    ab = b - a
    L = np.linalg.norm(ab)
    if L < 1e-6 or len(pts) < 3:
        return pts[len(pts) // 2]
    dev = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / L
    k = int(np.argmax(dev))
    if dev[k] > min_dev * L and 0.2 * len(pts) < k < 0.8 * len(pts):
        return pts[k]
    s = _arclen(pts)
    return pts[int(np.searchsorted(s, s[-1] / 2))]


# ---------------------------------------------------------------- 관절

def detect_head(m01, D=None):
    """머리 = 위쪽 절반에서 가장 두꺼운 곳 (둥근 덩어리의 중심과 반지름). → (cx, cy, r)"""
    ys, xs = np.nonzero(m01)
    y0, h = ys.min(), ys.max() - ys.min() + 1
    if D is None:
        D = cv2.distanceTransform(m01.astype(np.uint8), cv2.DIST_L2, 5)
    up = D.copy()
    up[y0 + int(0.5 * h):] = 0
    cy, cx = np.unravel_index(int(np.argmax(up)), up.shape)
    r = float(up[cy, cx])
    above = m01[:max(0, int(cy - r))].sum()               # 그 위에 남은 것 (귀·머리카락 정도여야 머리)
    if above > 0.08 * m01.sum():                          # 위에 덩어리가 더 있으면 이건 몸통 → 머리 아님
        return float(cx), float(cy), 0.0
    return float(cx), float(cy), r


def big_head(m01, tab=None):
    """머리가 평균 자세보다 확실히 큰 캐릭터면 (평균 자세의 목 높이, 실제 머리 아랫단 높이) 비율, 아니면 None."""
    tab = TEMPLATE if tab is None else tab
    ys = np.nonzero(m01)[0]
    y0, h = ys.min(), ys.max() - ys.min() + 1
    hx, hy, r = detect_head(m01)
    hb = (hy + 0.95 * r - y0) / h                         # 머리 아랫단 (세로 비율)
    nv = tab['neck'][1]
    return (nv, min(hb, 0.8)) if r > 0 and hb > nv + 0.05 and r > 0.12 * h else None


def template_joints(m01, table=None, head_aware=True):
    """평균 자세를 마스크 상자에 놓음. head_aware: 머리가 평균보다 크면 (머리 큰 캐릭터) 목 아래 관절을
    머리 밑의 몸 부분으로 눌러 담고, 팔다리 가로 위치는 그 높이의 마스크 폭에 맞춤 → 팔이 얼굴 위로 가지 않음."""
    tab = TEMPLATE if table is None else table
    ys, xs = np.nonzero(m01)
    x0, y0, w, h = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    remap = big_head(m01, tab) if head_aware and 'neck' in tab else None
    J = {}
    for k, (u, v) in tab.items():
        if remap is None:
            J[k] = np.array([x0 + u * w, y0 + v * h], float)
            if k.startswith('right_'):
                J['left_' + k[6:]] = np.array([x0 + (1 - u) * w, y0 + v * h], float)
            continue
        nv, hb = remap
        v2 = hb + (v - nv) * (1 - hb) / (1 - nv) if v >= nv else v
        y = int(round(np.clip(y0 + v2 * h, y0, y0 + h - 1)))
        row = np.nonzero(m01[y])[0]                       # 그 높이의 마스크 폭에 맞춤
        rx0, rx1 = (row.min(), row.max()) if len(row) else (x0, x0 + w - 1)
        rw, rc = rx1 - rx0 + 1, (rx0 + rx1) / 2
        J[k] = np.array([rc + (u - 0.5) * rw, y0 + v2 * h], float)
        if k.startswith('right_'):
            J['left_' + k[6:]] = np.array([rc + (0.5 - u) * rw, y0 + v2 * h], float)
    J['hip'] = J['root']
    return J


def snap_inside(J, m01):
    """마스크 밖에 있는 관절을 가장 가까운 마스크 픽셀로 옮김 (팔다리 리그가 그림 위의 관절을 기대하므로)."""
    ys, xs = np.nonzero(m01)
    P = np.c_[xs, ys].astype(float)
    out = {}
    for k, v in J.items():
        x, y = int(round(v[0])), int(round(v[1]))
        if 0 <= y < m01.shape[0] and 0 <= x < m01.shape[1] and m01[y, x]:
            out[k] = np.asarray(v, float)
        else:
            out[k] = P[np.argmin(((P - np.asarray(v, float)) ** 2).sum(1))]
    return out


# ---------------------------------------------------------------- 비슷한 그림에서 관절 빌려오기 (k-최근접 이웃)

DESC = 32                                              # 마스크 모양을 32x32 로 줄여 비교
DB_PATH = Path(__file__).parent / 'pose_db.npz'        # build_pose_db.py 로 만든 dev 그림 표
_DB = None
FLIP_NAME = {n: (n.replace('right_', 'left_') if n.startswith('right_') else n.replace('left_', 'right_')) for n in JOINTS}


def shape_descriptor(m01):
    """마스크 → (상자로 잘라 32x32 로 줄인 모양 uint8, 가로/세로 비, 상자)."""
    ys, xs = np.nonzero(m01)
    x0, y0, w, h = int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    crop = m01[y0:y0 + h, x0:x0 + w].astype(np.float32)
    d = cv2.resize(crop, (DESC, DESC), interpolation=cv2.INTER_AREA)
    return (d * 255).astype(np.uint8), w / h, (x0, y0, w, h)


def load_db():
    """pose_db.npz 를 읽고 좌우 뒤집은 그림도 더함 (오른쪽·왼쪽 관절 이름도 바꿈). 없으면 None."""
    global _DB
    if _DB is None:
        if not DB_PATH.exists():
            _DB = False
        else:
            z = np.load(DB_PATH)
            desc = z['desc'] > 127
            J = z['joints'].astype(np.float64)
            perm = [JOINTS.index(FLIP_NAME[n]) for n in JOINTS]
            Jm = J[:, perm].copy()
            Jm[..., 0] = 1 - Jm[..., 0]
            _DB = {'desc': np.concatenate([desc, desc[:, :, ::-1]]).reshape(2 * len(desc), -1),
                   'logasp': np.log(np.concatenate([z['aspect'], z['aspect']])),
                   'joints': np.concatenate([J, Jm]), 'ids': np.concatenate([z['ids'], z['ids']])}
    return _DB or None


def knn_prior(m01, k=16, lam=0.0, exclude_id=None, return_info=False):
    """모양이 가장 비슷한 dev 그림 k 장(마스크 IoU + 가로세로 비)의 관절을 상자 비율로 평균 → 이 마스크 상자에 놓음.
    exclude_id: 평가할 때 자기 자신은 빼기 (dev 에서 고를 때)."""
    db = load_db()
    if db is None:
        return None
    d, asp, (x0, y0, w, h) = shape_descriptor(m01)
    q = (d > 127).reshape(-1)
    inter = (db['desc'] & q).sum(1)
    union = (db['desc'] | q).sum(1)
    dist = 1 - inter / np.maximum(union, 1) + lam * np.abs(np.log(asp) - db['logasp'])
    if exclude_id is not None:
        dist = np.where(db['ids'] == exclude_id, np.inf, dist)
    idx = np.argsort(dist)[:k]
    Jn = np.nanmean(db['joints'][idx], axis=0)          # (16, 2) 상자 비율
    T = template_joints(m01, head_aware=False)
    out = {}
    for i, n in enumerate(JOINTS):
        u, v = Jn[i]
        out[n] = np.array([x0 + u * w, y0 + v * h]) if np.isfinite(u) and np.isfinite(v) else T[n]
    out['hip'] = out['root']
    return (out, {'ids': db['ids'][idx].tolist(), 'dist': dist[idx].round(3).tolist()}) if return_info else out


# 관절마다 이웃 그림과 섞는 비율 (0 = 뼈대만, 1 = 이웃 그림만).
# dev 967장(분할 J, 자기 자신은 이웃에서 뺌)에서 묶음마다 0~1 중 PCK@0.1 이 가장 높은 값. neck·torso 는 주석이 없어 root 와 같게
PRIOR_W = {'neck': 0.6, 'torso': 0.6, 'root': 0.6, 'hipjoint': 0.6, 'shoulder': 0.8, 'elbow': 0.8, 'hand': 0.7, 'knee': 0.8, 'foot': 0.8}


def joint_group(name):
    """관절 이름 → 섞는 비율 묶음 (좌우는 같은 값)."""
    if name in ('root', 'hip'):
        return 'root'
    if name in ('neck', 'torso'):
        return name
    g = name.split('_', 1)[-1]
    return 'hipjoint' if g == 'hip' else g


def _w_for(name, prior):
    if not isinstance(prior, dict):
        return float(prior)
    return prior.get(joint_group(name), 0.5)


def _hull_hand(sub, side, cx, Y0, Hh, Ww, foot_y, head):
    """뼈대 끝점으로 손을 못 찾았을 때: 실루엣 볼록 껍질에서 그쪽으로 가장 멀리 튀어나온 점."""
    cnts, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea)).reshape(-1, 2).astype(float)
    hx, hy, hr = head
    ok = (hull[:, 1] > Y0 + 0.15 * Hh) & (hull[:, 1] < foot_y - 0.1 * Hh)
    ok &= (hull[:, 0] < cx - 0.12 * Ww) if side == 'right' else (hull[:, 0] > cx + 0.12 * Ww)
    if hr > 0:
        ok &= np.hypot(hull[:, 0] - hx, hull[:, 1] - hy) > 1.3 * hr
    if not ok.any():
        return None
    c = hull[ok]
    return c[np.argmax(np.abs(c[:, 0] - cx))]


def estimate_joints(mask, return_details=False, prior=None, snap=True, exclude_id=None, k=16, use_knn=True):
    """마스크(255/0, 원본 크기) → {관절: [x, y]} (+ details: 뼈대, 끝점, flags, 섞기 전 관절 raw).
    prior: 뼈대로 찾은 관절과 '비슷한 그림' 관절을 섞는 비율 (0 = 뼈대만, 1 = 이웃만). 숫자 하나 또는 관절별 dict.
      기본은 PRIOR_W. use_knn=False 거나 pose_db.npz 가 없으면 이웃 대신 평균 자세.
      뼈대 규칙은 맞으면 정확하지만 틀리면 멀리 틀리고, 평균 자세는 늘 대충 맞음 → 섞으면 큰 실수가 줄어듦.
      dev 967장에서 0.5 가 complex 에서 가장 좋았음 (clean·shadow 도 좋아짐).
    snap: 섞은 뒤 마스크 밖으로 나간 관절을 마스크 안으로 당김."""
    m01 = clean_mask(mask)
    ys, xs = np.nonzero(m01)
    x0, y0 = xs.min(), ys.min()
    w, h = xs.max() - x0 + 1, ys.max() - y0 + 1
    pad = 2
    sub = m01[max(0, y0 - pad):y0 + h + pad, max(0, x0 - pad):x0 + w + pad]
    oy, ox = max(0, y0 - pad), max(0, x0 - pad)
    D = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
    raw = thin(sub)
    sk = prune(raw, D, c=max(4.0, 0.03 * h))
    n, lab, st, _ = cv2.connectedComponentsWithStats(sk.astype(np.uint8), connectivity=8)
    if n > 2:                                           # 그래도 여러 조각이면 가장 큰 조각만
        sk = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(sk.dtype)
    if prior is None:
        prior = PRIOR_W
    T = knn_prior(m01, k=k, exclude_id=exclude_id) if use_knn and big_head(m01) is None else None
    if T is None:                                       # 머리 큰 캐릭터는 이웃 대신 머리에 맞춘 평균 자세
        T = template_joints(m01)
    flags = []

    _, cn = crossing(sk)
    ends = [(int(x), int(y)) for y, x in np.argwhere(cn == 1)]
    g = SkelGraph(sk)
    cx = float(xs.mean()) - ox                      # 몸 가운데 (무게중심)
    Y0, Hh, Ww = y0 - oy, float(h), float(w)
    bighead = big_head(m01) is not None
    hx_, hy_, hr_ = detect_head(sub, D)                 # 머리 안의 끝점(귀·머리카락·볼)은 손이 아님
    if hr_ > 0 and bighead:                             # 머리가 큰 그림: 손·발 좌우 판단은 머리 아래 몸 기준 (머리가 폭을 다 차지함)
        by, bx = np.nonzero(sub[int(hy_ + 0.9 * hr_):])
        if len(bx) > 0.03 * sub.sum():
            cx, Ww = float(bx.mean()), float(max(bx.max() - bx.min() + 1, 0.25 * w))

    # --- 끝점 분류
    head = None                                       # 머리 = 가운데 근처 뼈대의 맨 위 (잔가지를 지운 뒤라 머리털 끝이 아님)
    sy_, sx_ = np.nonzero(sk)
    up = (sy_ < Y0 + 0.45 * Hh) & (np.abs(sx_ - cx) < 0.25 * Ww)
    if up.any():
        i = int(np.argmin(np.where(up, sy_, 1 << 30)))
        head = (int(sx_[i]), int(sy_[i]))
    else:
        cand = [e for e in ends if e[1] < Y0 + 0.45 * Hh]
        if cand:
            head = min(cand, key=lambda e: (e[1] - Y0) / Hh + 1.5 * abs(e[0] - cx) / Ww)
    feet = {}
    low = [e for e in ends if e[1] > Y0 + 0.6 * Hh and e != head]
    if low:                                           # 발은 가장 낮은 끝점 근처만 (옆으로 뻗은 짧은 팔을 발로 잡지 않게)
        ymax = max(e[1] for e in low)
        low = [e for e in low if e[1] > ymax - 0.2 * Hh]
    for side, sel in (('right', lambda e: e[0] < cx), ('left', lambda e: e[0] >= cx)):
        c = [e for e in low if sel(e)]
        if c:
            feet[side] = max(c, key=lambda e: e[1])
    if len(feet) < 2 and len(low) >= 2:               # 한쪽에만 몰려 있으면: 가장 낮은 두 끝점 (가로로 떨어진 것)
        lo = sorted(low, key=lambda e: -e[1])
        a = lo[0]
        b = next((e for e in lo[1:] if abs(e[0] - a[0]) > 0.08 * Ww), None)
        if b is not None:
            feet = {'right': min(a, b), 'left': max(a, b)}  # 화면 왼쪽 = right
    (s0, f0), = feet.items() if len(feet) == 1 else [(None, None)]
    if f0 is not None and abs(f0[0] - cx) > 0.1 * Ww:   # 발차기처럼 한 발이 높이 올라감: 아래 절반에서 다른 쪽 끝점
        other = 'left' if s0 == 'right' else 'right'
        c = [e for e in ends if e != head and e != f0 and e[1] > Y0 + 0.45 * Hh
             and ((e[0] < f0[0]) if other == 'right' else (e[0] > f0[0])) and abs(e[0] - f0[0]) > 0.15 * Ww]
        if c:
            feet[other] = max(c, key=lambda e: e[1] + 0.5 * abs(e[0] - f0[0]))
            flags.append(f'{other} 발이 높이 들림 → 아래 절반의 끝점을 발로')
    hands = {}
    foot_y = max([f[1] for f in feet.values()], default=Y0 + Hh)
    rest = [e for e in ends if e not in feet.values() and e[1] < foot_y - 0.1 * Hh and e[1] > Y0 + 0.15 * Hh
            and (hr_ == 0 or math.hypot(e[0] - hx_, e[1] - hy_) > 1.3 * hr_)]
    c = [e for e in rest if e[0] < cx - 0.12 * Ww]
    if c:
        hands['right'] = min(c, key=lambda e: e[0])
    c = [e for e in rest if e[0] > cx + 0.12 * Ww]
    if c:
        hands['left'] = max(c, key=lambda e: e[0])

    J = {}
    limbs = {}                                          # 팔다리마다 믿을 만한지 판단할 값 (두께 비, 길이)
    if head is None or len(feet) < 2:
        flags.append('몸통 줄기를 못 찾음 → 전부 템플릿')
        J = {k: v.copy() for k, v in T.items()}
    else:
        hn = g.node(head)
        pr, pl = g.path(hn, g.node(feet['right'])), g.path(hn, g.node(feet['left']))
    if head is not None and len(feet) == 2 and (pr is None or pl is None):
        flags.append('머리에서 발까지 뼈대가 이어지지 않음 → 전부 템플릿')
        J = {k: v.copy() for k, v in T.items()}
    elif J == {} and head is not None and len(feet) == 2:
        kr = _diverge(pr, pl)
        trunk = pr[:kr + 1]                             # 머리 → root
        root = g.xy(trunk[-1])
        J['root'] = root
        # 팔이 몸통 줄기에서 갈라지는 점
        branch = {}
        for side, e in hands.items():
            pa_ = g.path(hn, g.node(e))
            if pa_ is None:
                flags.append(f'{side} 손까지 뼈대가 이어지지 않음 → 템플릿')
                continue
            k = _diverge(pa_, trunk)
            if k >= len(trunk) - 1:                     # root 아래에서 갈라짐 = 이상함
                flags.append(f'{side} 팔이 골반 아래에서 갈라짐 → 템플릿')
                continue
            branch[side] = (k, pa_[k:])
        tpts = np.array([g.xy(i) for i in trunk])
        if branch:
            kt = int(round(np.mean([b[0] for b in branch.values()])))
        else:
            flags.append('팔 갈림점 없음 → torso 는 줄기의 40% 지점')
            kt = int(0.4 * (len(trunk) - 1))
        J['torso'] = tpts[kt]
        tmax = float(max(D[int(p[1]), int(p[0])] for p in tpts))      # 몸통 줄기의 최대 두께
        # 머리 중심(두께 최대) ~ torso 사이 가장 가는 곳 = neck
        dv = np.array([D[int(p[1]), int(p[0])] for p in tpts[:kt + 1]])
        if kt >= 2:                                   # 두께: 머리(커짐) → 목(가늘어짐) → 몸(커짐)
            dv = np.convolve(np.pad(dv, 2, mode='edge'), np.ones(5) / 5, mode='valid')   # 가장자리는 값 복사로 채움
            kh = int(np.argmax(dv[:max(1, (kt + 1) // 2)]))           # 머리 중심
            dmin = dv[kh:kt + 1].min()
            thin_ = dv[kh:kt + 1] <= 1.15 * dmin + 0.5                 # 가는 구간 (목)
            a0 = int(np.argmax(thin_))
            a1 = a0 + (int(np.argmin(thin_[a0:])) if not thin_[a0:].all() else len(thin_[a0:]))
            kn = kh + a0 + (a1 - a0) // 3                                  # 처음 나오는 가는 구간의 위쪽 1/3 (턱 밑 쪽)
        else:
            kn, kh = 0, 0
        # 머리 큰 캐릭터: 목은 머리 아랫단 근처까지 내림 (입 높이에서 머리를 돌리면 얼굴이 갈라짐)
        if hr_ > 0:                                     # 둥근 머리를 찾았으면 그것 기준
            hc, hr = np.array([hx_, hy_]), hr_
        else:                                           # 아니면 줄기 위에서 가장 두꺼운 곳
            hc = tpts[kh] if kt >= 2 else tpts[0]
            hr = float(D[int(hc[1]), int(hc[0])])
        lim = int(0.7 * (len(tpts) - 1))
        while kn < lim and tpts[kn][1] < hc[1] + 0.8 * hr:
            kn += 1
        if kn >= kt:                                    # 목이 가슴보다 내려가면 가슴도 목 아래로
            kt = min(len(tpts) - 1, kn + max(1, int(0.15 * (len(tpts) - 1 - kn))))
            J['torso'] = tpts[kt]
        J['neck'] = tpts[kn]
        # 팔: 몸 밖으로 나오는 곳 = 어깨, 가장 꺾인 곳 = 팔꿈치
        for side in ('right', 'left'):
            if side in branch:
                path = branch[side][1]
                pts = np.array([g.xy(i) for i in path])
                ks = _exit_point(g, D, path, k=1.4)        # 어깨는 몸 가장자리 가까이 (안쪽이면 몸통이 같이 끌려감)
                while ks < len(pts) - 2 and math.hypot(*(pts[ks] - hc)) < hr:   # 어깨가 머리 안이면 머리 밖으로
                    ks += 1
                J[f'{side}_shoulder'] = pts[ks]
                J[f'{side}_hand'] = pts[-1]
                J[f'{side}_elbow'] = _bend_point(pts[ks:])
                limbs[f'{side}_arm'] = _limb_stats(D, pts[ks:], tmax, Hh)
            else:
                hand = _hull_hand(sub, side, cx, Y0, Hh, Ww, foot_y, (hx_, hy_, hr_))
                for j in ('shoulder', 'elbow', 'hand'):
                    J[f'{side}_{j}'] = T[f'{side}_{j}'] - [ox, oy]
                if hand is not None:                    # 볼록 껍질 손: 어깨는 이웃 그림, 팔꿈치는 그 사이
                    J[f'{side}_hand'] = hand
                    J[f'{side}_elbow'] = (J[f'{side}_shoulder'] + hand) / 2
                    yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
                    near = (np.hypot(xx - hand[0], yy - hand[1]) < 0.08 * Hh) & (sub > 0)
                    thin_arm = near.any() and D[near].max() < 0.35 * tmax
                    flags.append(f'{side} 손 끝점 없음 → 볼록 껍질 손' + ('' if thin_arm else ' (굵어서 팔 아님, 템플릿처럼 고정)'))
                else:
                    flags.append(f'{side} 손 끝점 없음 → 팔은 템플릿')
        # 다리: root 에서 갈라진 뒤 몸 밖으로 나오는 곳 = 고관절, 가장 꺾인 곳 = 무릎
        for side, p in (('right', pr), ('left', pl)):
            path = p[kr:]
            pts = np.array([g.xy(i) for i in path])
            kh2 = _exit_point(g, D, path, lo=0.05)
            J[f'{side}_hip'] = pts[kh2]
            J[f'{side}_foot'] = pts[-1]
            J[f'{side}_knee'] = _bend_point(pts[kh2:])
            limbs[f'{side}_leg'] = _limb_stats(D, pts[kh2:], tmax, Hh)
        mid = (J['right_hip'] + J['left_hip']) / 2           # 골반 가운데가 몸 안이면 root 로 (원피스: 치맛단 가운데)
        if sub[int(round(mid[1])), int(round(mid[0]))] and mid[1] > J['root'][1]:
            J['root'] = mid
        J = {k: np.asarray(v, float) + [ox, oy] for k, v in J.items()}
    J['hip'] = J['root'].copy()
    raw_J = {k: [round(float(J[k][0]), 1), round(float(J[k][1]), 1)] for k in JOINTS}
    # 머리 큰 그림은 비슷한 그림이 데이터셋에 없어 평균 자세가 거침 → 뼈대 쪽을 더 믿음
    wsc = 0.4 if bighead else 1.0
    J = {n: (1 - wsc * _w_for(n, prior)) * np.asarray(J[n], float) + wsc * _w_for(n, prior) * np.asarray(T[n], float)
         for n in JOINTS}
    hx0, hy0, hr0 = detect_head(m01)                  # 머리 큰 캐릭터: 목은 턱선(머리 아랫단)에, 어깨는 목 아래에
    if hr0 > 0 and J['neck'][1] < hy0 + 0.9 * hr0 < J['root'][1]:
        J['neck'] = np.array([J['neck'][0], hy0 + 0.9 * hr0])
        if J['torso'][1] < J['neck'][1]:
            J['torso'] = np.array([J['torso'][0], (J['neck'][1] + J['root'][1]) / 2])
    if snap:
        J = snap_inside(J, m01)
    J['hip'] = J['root'].copy()
    out = {k: [round(float(J[k][0]), 1), round(float(J[k][1]), 1)] for k in JOINTS}
    # 뼈대에서 못 찾고 평균 자세로 채운 팔다리는 움직이지 않게 표시 (억지로 움직이면 몸통이 찢어짐)
    still = set()
    for f in flags:
        if '전부 템플릿' in f:
            still |= {'right_arm', 'left_arm', 'right_leg', 'left_leg', 'head'}
        for side in ('right', 'left'):
            if f.startswith(side) and ('템플릿' in f):
                still.add(f'{side}_arm')
    if still:
        out['_still'] = sorted(still)
    if not return_details:
        return out
    full = np.zeros_like(m01)
    full[oy:oy + sk.shape[0], ox:ox + sk.shape[1]] = sk
    raw_full = np.zeros_like(m01)
    raw_full[oy:oy + raw.shape[0], ox:ox + raw.shape[1]] = raw
    det = {'raw': raw_J, 'skeleton_raw': raw_full, 'skeleton': full, 'flags': flags,
           'ends': [(e[0] + ox, e[1] + oy) for e in ends],
           'head_end': None if head is None else (head[0] + ox, head[1] + oy),
           'limbs': limbs, 'fill': float(m01.sum()) / float(w * h)}
    return out, det


BONES_VIS = [('root', 'torso'), ('torso', 'neck'), ('torso', 'right_shoulder'), ('right_shoulder', 'right_elbow'),
             ('right_elbow', 'right_hand'), ('torso', 'left_shoulder'), ('left_shoulder', 'left_elbow'),
             ('left_elbow', 'left_hand'), ('root', 'right_hip'), ('right_hip', 'right_knee'), ('right_knee', 'right_foot'),
             ('root', 'left_hip'), ('left_hip', 'left_knee'), ('left_knee', 'left_foot')]


def draw_joints(img, J, color, r=4, thick=2):
    for a, b in BONES_VIS:
        cv2.line(img, tuple(int(v) for v in J[a]), tuple(int(v) for v in J[b]), color, thick, cv2.LINE_AA)
    for k in JOINTS:
        cv2.circle(img, tuple(int(v) for v in J[k]), r, color, -1, cv2.LINE_AA)
    return img


def overlay(bgr, mask, J, det, J_ref=None):
    """설명용 그림: 원본 위에 마스크(흐리게) | 처음 뼈대(회색) + 잔가지 지운 뼈대(파랑) + 끝점 | 추정 관절(빨강), 기준 관절(초록)."""
    m = mask > 127
    a = bgr.copy()
    a[~m] = (a[~m] * 0.35 + 255 * 0.65).astype(np.uint8)
    b = np.full_like(bgr, 255)
    b[m] = (225, 225, 225)
    b[det['skeleton_raw'] > 0] = (150, 150, 150)
    b[det['skeleton'] > 0] = (200, 80, 0)
    for e in det['ends']:
        cv2.circle(b, e, 4, (0, 140, 255), -1, cv2.LINE_AA)
    c = a.copy()
    if J_ref is not None:
        draw_joints(c, J_ref, (40, 170, 40), r=4, thick=2)
    draw_joints(c, J, (30, 30, 220), r=3, thick=2)
    return np.hstack([b, c])
