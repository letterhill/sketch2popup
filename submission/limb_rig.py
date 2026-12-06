"""관절 좌표로 오려낸 캐릭터의 팔다리를 움직이는 2D 리그 (OpenCV + numpy/scipy, 학습 없음).

카드 텍스처 위에서 팔다리를 변형한 뒤, 그 결과를 popup_anim 의 3D 카드에 그대로 붙임
(카드의 원근·두께·바닥 그림자는 변형된 실루엣을 따라감).

  1. 메시: 마스크 윤곽을 촘촘히 + 안쪽 격자 + 관절 점 → 들로네 삼각분할 → 마스크 밖 삼각형 제거
           (팔과 몸 사이 빈틈을 건너는 삼각형이 지워져서 팔이 몸에 붙어 끌려가지 않음)
  2. 가중치: 각 뼈에서 메시 간선을 따라 잰 측지 거리(dijkstra) → softmin. 직선거리가 아니라
           '그림 안을 따라 걸어간 거리' 라서 팔 끝이 옆구리에 가까워도 몸통 가중치를 받지 않음
  3. 변형: 뼈마다 부모를 따라가는 2D 회전(정기구학) → 꼭짓점 = 가중치 합 (linear blend skinning)
  4. 그리기: 변형된 삼각형 번호를 id 이미지에 칠하고(cv2.fillConvexPoly, 순서 몸통 → 다리 → 머리 → 팔,
           팔이 몸 위에 그려짐), 삼각형별 역방향 아핀을 한꺼번에 풀어 원래 텍스처 좌표 map 을 만든 뒤
           cv2.remap 한 번

관절 이름은 Animated Drawings 16관절과 같음:
  root, hip, torso, neck, {right,left}_{shoulder,elbow,hand}, {right,left}_{hip,knee,foot}
right/left 는 캐릭터 기준.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Delaunay

JOINTS = ['root', 'hip', 'torso', 'neck',
          'right_shoulder', 'right_elbow', 'right_hand', 'left_shoulder', 'left_elbow', 'left_hand',
          'right_hip', 'right_knee', 'right_foot', 'left_hip', 'left_knee', 'left_foot']

# 뼈: 이름 → (부모 뼈, 회전 중심 관절, 가중치를 줄 선분들, 그리기 층)
# 선분 끝의 '+' 는 그 방향으로 25% 더 늘림 (손·발 덩어리까지 포함)
BONES = {
    'body':        (None,          'root',           [('root', 'torso'), ('torso', 'neck'), ('torso', 'right_shoulder'),
                                                       ('torso', 'left_shoulder'), ('root', 'right_hip'), ('root', 'left_hip')], 0),
    'head':        ('body',        'neck',           [('neck', 'head_top')], 2),
    'right_upper': ('body',        'right_shoulder', [('right_shoulder', 'right_elbow')], 3),
    'right_lower': ('right_upper', 'right_elbow',    [('right_elbow', 'right_hand+')], 3),
    'left_upper':  ('body',        'left_shoulder',  [('left_shoulder', 'left_elbow')], 3),
    'left_lower':  ('left_upper',  'left_elbow',     [('left_elbow', 'left_hand+')], 3),
    'right_thigh': ('body',        'right_hip',      [('right_hip', 'right_knee')], 1),
    'right_shin':  ('right_thigh', 'right_knee',     [('right_knee', 'right_foot+')], 1),
    'left_thigh':  ('body',        'left_hip',       [('left_hip', 'left_knee')], 1),
    'left_shin':   ('left_thigh',  'left_knee',      [('left_knee', 'left_foot+')], 1),
}
ORDER = list(BONES)        # 부모가 항상 먼저 나옴


def _rot(theta_deg, c):
    """점 c 를 중심으로 회전하는 3x3 (이미지 좌표, y 아래 → 양수 = 시계 방향)."""
    t = math.radians(theta_deg)
    co, si = math.cos(t), math.sin(t)
    cx, cy = c
    return np.array([[co, -si, cx - co * cx + si * cy], [si, co, cy - si * cx - co * cy], [0, 0, 1.0]])


class LimbRig:
    def __init__(self, alpha, rgb, joints, mesh_step=None, contour_step=3.0, tau=None):
        """alpha (h,w) 0~1, rgb (h,w,3), joints: 이름 → (x, y) (같은 텍스처 좌표)."""
        self.alpha, self.rgb = alpha, rgb
        h, w = alpha.shape
        self.shape = (h, w)
        m = (alpha > 0.5).astype(np.uint8)
        self.mask = m
        J = {k: np.asarray(v, float) for k, v in joints.items() if k in JOINTS}
        missing = [k for k in JOINTS if k not in J]
        if missing:
            raise ValueError(f'관절이 빠짐: {missing}')
        # 머리 끝 (가상 관절): 목에서 몸통 반대 방향, 마스크가 끝나는 곳까지.
        # 'head'(머리 가운데) 를 주면 목 → 그 점 방향으로 (몸이 기울었거나 팔이 머리 옆으로 올라간 그림)
        head = joints.get('head')
        up = (np.asarray(head, float) - J['neck']) if head is not None else (J['neck'] - J['torso'])
        if np.linalg.norm(up) < 1e-3:
            up = J['neck'] - J['torso']
        up /= max(np.linalg.norm(up), 1e-6)
        top = J['neck'].copy()
        for s in range(1, 2 * max(h, w)):
            q = J['neck'] + up * s
            xi, yi = int(round(q[0])), int(round(q[1]))
            if not (0 <= xi < w and 0 <= yi < h):
                break
            if m[yi, xi]:
                top = q
        J['head_top'] = top if np.linalg.norm(top - J['neck']) > 5 else J['neck'] + up * 0.3 * h
        self.J = J

        ys, xs = np.nonzero(m)
        S = float(max(xs.max() - xs.min(), ys.max() - ys.min()) + 1)
        self.S = S
        mesh_step = mesh_step or max(4.0, S / 40)
        tau = tau or 0.012 * S          # 작을수록 종이 인형처럼 딱딱하게 (관절에서만 조금 섞임)
        self._build_mesh(m, mesh_step, contour_step)
        self._build_weights(tau)
        self._prepare_static()

    # ------------------------------------------------------------ 메시
    def _build_mesh(self, m, step, cstep):
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = []
        for c in cnts:
            c = c[:, 0, :].astype(float)
            if len(c) < 3:
                continue
            seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1))]
            t = np.arange(0, seg[-1], cstep)
            idx = np.searchsorted(seg, t, side='right') - 1
            pts.append(c[np.clip(idx, 0, len(c) - 1)])
        er = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        gy, gx = np.mgrid[step / 2:m.shape[0]:step, step / 2:m.shape[1]:step]
        g = np.c_[gx.ravel(), gy.ravel()]
        g = g[er[g[:, 1].astype(int), g[:, 0].astype(int)] > 0]
        pts.append(g)
        jp = np.array([v for k, v in self.J.items()])
        jp = jp[m[np.clip(jp[:, 1].astype(int), 0, m.shape[0] - 1), np.clip(jp[:, 0].astype(int), 0, m.shape[1] - 1)] > 0]
        pts.append(jp)
        V = np.unique(np.round(np.vstack(pts), 1), axis=0)
        tri = Delaunay(V).simplices
        # 마스크 밖 삼각형 제거: 무게중심과 세 변의 중점이 모두 마스크 안 (경계 1px 여유)
        md = cv2.dilate(m, np.ones((3, 3), np.uint8))

        def inside(p):
            xi = np.clip(np.round(p[:, 0]).astype(int), 0, m.shape[1] - 1)
            yi = np.clip(np.round(p[:, 1]).astype(int), 0, m.shape[0] - 1)
            return md[yi, xi] > 0

        a, b, c = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
        ok = inside((a + b + c) / 3) & inside((a + b) / 2) & inside((b + c) / 2) & inside((a + c) / 2)
        self.V, self.T = V, tri[ok]

    # ------------------------------------------------------------ 가중치 (측지 거리)
    def _segment_pts(self, seg, start=0.0):
        """뼈 선분 위의 점들. start: 시작 관절에서 이 비율만큼 떨어진 곳부터 (어깨·골반 근처는 몸통 몫으로)."""
        a, b = seg
        ext = b.endswith('+')
        A, B = self.J[a], self.J[b.rstrip('+')]
        if ext:
            B = B + 0.25 * (B - A)
        n = max(2, int(np.linalg.norm(B - A) / 2))
        return A + (B - A) * np.linspace(start, 1, n)[:, None]

    def _build_weights(self, tau):
        V, T = self.V, self.T
        e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [0, 2]]])
        e = np.unique(np.sort(e, axis=1), axis=0)
        L = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
        n = len(V)
        G = coo_matrix((np.r_[L, L], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        used = np.unique(T)
        Vu = V[used]
        D = np.full((len(ORDER), n), np.inf)
        for i, b in enumerate(ORDER):
            src = set()
            start = 0.2 if BONES[b][0] == 'body' and b != 'head' else 0.0   # 위팔·허벅지는 관절에서 20% 떨어져 시작
            for seg in BONES[b][2]:
                for p in self._segment_pts(seg, start):
                    d = np.linalg.norm(Vu - p, axis=1)
                    k = int(np.argmin(d))
                    if d[k] < 0.06 * self.S:          # 뼈 위의 점에 가까운 메시 꼭짓점만 출발점
                        src.add(int(used[k]))
            if b == 'body':                           # 목·어깨·골반을 잇는 몸통 다각형 안은 전부 몸통 출발점
                poly = np.array([self.J[k] for k in ('neck', 'left_shoulder', 'left_hip', 'right_hip', 'right_shoulder')],
                                np.float32)
                for k in used:
                    if cv2.pointPolygonTest(poly, (float(V[k, 0]), float(V[k, 1])), False) >= 0:
                        src.add(int(k))
            if src:
                D[i] = dijkstra(G, directed=False, indices=sorted(src), min_only=True)
        dmin = D.min(axis=0)
        x = (D - dmin) / tau
        W = np.exp(-x) * np.clip(1 - x / 4, 0, 1) ** 2      # 가까운 뼈끼리만 섞음 (4τ 넘으면 0)
        W[~np.isfinite(W)] = 0
        lonely = ~np.isfinite(dmin)                   # 어느 뼈와도 이어지지 않은 조각 → 몸통
        W[:, lonely] = 0
        W[0, lonely] = 1
        W /= W.sum(axis=0, keepdims=True)
        self.W = W.astype(np.float32)                 # (뼈 수, 꼭짓점 수)
        self.D = D
        self._split_apart(('head',), ('right_upper', 'right_lower', 'left_upper', 'left_lower'))

    def _split_apart(self, group_a, group_b):
        """해부학적으로 이어지지 않은 두 무리(머리 ↔ 팔)가 그림에서 붙어 있을 때 종이 인형처럼 떼어 놓음.
        팔이 머리 옆으로 올라간 그림에서 팔을 돌리면 얼굴이 같이 늘어나던 문제.
        - 꼭짓점마다 주인 뼈(가중치 최대)가 한쪽 무리면 다른 무리 가중치를 0 으로
        - 두 무리에 걸친 삼각형은 b(팔) 쪽으로: 그 삼각형의 a 쪽 꼭짓점을 복제해 b 가중치를 줌
          → 가만히 있을 때는 그대로, 팔이 움직이면 팔 조각이 머리 위로 떨어져 나감 (팔이 위층에 그려짐)"""
        W, T = self.W, self.T
        ia = [ORDER.index(b) for b in group_a]
        ib = [ORDER.index(b) for b in group_b]
        dom = W.argmax(axis=0)
        in_a, in_b = np.isin(dom, ia), np.isin(dom, ib)
        if not in_a.any() or not in_b.any():
            return
        W[np.ix_(ib, np.nonzero(in_a)[0])] = 0
        W[np.ix_(ia, np.nonzero(in_b)[0])] = 0
        W /= np.maximum(W.sum(axis=0, keepdims=True), 1e-6)
        ta, tb = in_a[T], in_b[T]                     # (삼각형 수, 3)
        cross = np.nonzero(ta.any(axis=1) & tb.any(axis=1))[0]
        if not len(cross):
            return
        V, newV, newW = self.V, [], []
        copy = {}
        T = T.copy()
        for t in cross:
            bv = T[t][tb[t]]
            wb = W[:, bv].mean(axis=1)                # 이 삼각형의 팔 쪽 꼭짓점 가중치 평균
            for j in np.nonzero(ta[t])[0]:
                v = int(T[t, j])
                key = (v, int(np.argmax(wb)))
                if key not in copy:
                    copy[key] = len(V) + len(newV)
                    newV.append(V[v])
                    newW.append(wb)
                T[t, j] = copy[key]
        self.V = np.vstack([V, np.array(newV)])
        self.W = np.hstack([W, np.array(newW, np.float32).T]).astype(np.float32)
        self.T = T

    # ------------------------------------------------------------ 그리기 준비
    def _prepare_static(self):
        tri_bone = self.W[:, self.T].mean(axis=2).argmax(axis=0)
        self.tri_layer = np.array([BONES[ORDER[k]][3] for k in tri_bone])
        self.draw_order = np.argsort(self.tri_layer, kind='stable')    # 몸통 → 다리 → 머리 → 팔
        self.moving = np.nonzero((self.W[0][self.T] < 0.999).any(axis=1))[0]   # 정보용

    def _maps(self, Vd):
        """변형된 메시 Vd → remap 용 (map_x, map_y).
        1) 삼각형 번호를 그림 순서대로 칠한 id 이미지 (cv2.fillConvexPoly, 뒤에 칠한 것이 위)
        2) 삼각형마다 역방향 아핀(변형 → 원래)을 한꺼번에 풀고(np.linalg.solve) 픽셀별로 적용"""
        h, w = self.shape
        ids = np.full((h, w), -1, np.int32)
        P = np.round(Vd * 16).astype(np.int32)
        for t in self.draw_order:
            cv2.fillConvexPoly(ids, P[self.T[t]], int(t), cv2.LINE_8, 4)
        D = np.concatenate([Vd[self.T], np.ones((len(self.T), 3, 1))], axis=2)    # (n,3,3) [x y 1]
        Sx = self.V[self.T]                                                       # (n,3,2)
        ok = np.abs(np.linalg.det(D)) > 1e-6
        M = np.zeros((len(self.T), 3, 2))
        M[ok] = np.linalg.solve(D[ok], Sx[ok])                                    # [x y 1] @ M = 원래 좌표
        yy, xx = np.nonzero(ids >= 0)
        k = ids[yy, xx]
        mx = np.full((h, w), -1, np.float32)
        my = np.full((h, w), -1, np.float32)
        mx[yy, xx] = xx * M[k, 0, 0] + yy * M[k, 1, 0] + M[k, 2, 0]
        my[yy, xx] = xx * M[k, 0, 1] + yy * M[k, 1, 1] + M[k, 2, 1]
        return mx, my

    # ------------------------------------------------------------ 정기구학 + 변형
    def bone_transforms(self, angles):
        """angles: 뼈 이름 → 부모 기준 회전(도). 없으면 0. → 뼈마다 3x3 전역 변환."""
        M = {}
        for b in ORDER:
            parent, pivot, _, _ = BONES[b]
            R = _rot(angles.get(b, 0.0), self.J[pivot])
            M[b] = R if parent is None else M[parent] @ R
        return M

    def deform(self, angles, rgb=None, alpha=None):
        """angles → (변형된 rgb, alpha). rgb/alpha 를 주면 그것을 변형 (예: 젤리와 같이 쓸 때)."""
        rgb = self.rgb if rgb is None else rgb
        alpha = self.alpha if alpha is None else alpha
        if not any(abs(v) > 1e-6 for v in angles.values()):
            return rgb, alpha
        M = self.bone_transforms(angles)
        Vh = np.c_[self.V, np.ones(len(self.V))]
        Vd = np.zeros_like(self.V)
        for i, b in enumerate(ORDER):
            Vd += self.W[i][:, None] * (Vh @ M[b][:2].T)
        mx, my = self._maps(Vd)
        out_rgb = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        out_a = cv2.remap(alpha, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return out_rgb, out_a

    # ------------------------------------------------------------ 움직임 방향 도우미
    def raise_sign(self, bone):
        """팔을 '위로' 올리는 회전 부호 (뼈가 화면 왼쪽을 향하면 시계 방향이 위)."""
        _, pivot, segs, _ = BONES[bone]
        d = self.J[segs[0][1].rstrip('+')] - self.J[pivot]
        return 1.0 if d[0] < 0 else -1.0

    def elevation(self, bone):
        """뼈의 처음 각도: 바깥쪽 수평 = 0, 위 = +90, 아래 = -90 (도)."""
        _, pivot, segs, _ = BONES[bone]
        d = self.J[segs[0][1].rstrip('+')] - self.J[pivot]
        return math.degrees(math.atan2(-d[1], abs(d[0]) + 1e-9))

    def outward_sign(self, bone):
        """다리를 '바깥으로' 벌리는 회전 부호 (아래를 향한 뼈를 몸 중심 반대쪽으로)."""
        _, pivot, _, _ = BONES[bone]
        o = 1.0 if self.J[pivot][0] >= self.J['root'][0] else -1.0
        return -o

    def debug_weights(self):
        """보고서용: 꼭짓점을 가장 큰 가중치 뼈 색으로 칠한 메시 그림 (BGR)."""
        h, w = self.shape
        colors = np.array([[200, 200, 200], [60, 180, 255], [40, 40, 230], [80, 80, 255], [230, 120, 40], [255, 170, 90],
                           [60, 160, 60], [120, 220, 120], [160, 60, 160], [220, 130, 220]], float)
        img = np.full((h, w, 3), 255, np.uint8)
        col = (self.W.T @ colors).astype(np.uint8)
        for t in self.T:
            c = col[t].mean(axis=0).astype(int).tolist()
            cv2.fillConvexPoly(img, np.round(self.V[t]).astype(np.int32), c)
        for t in self.T:
            cv2.polylines(img, [np.round(self.V[t]).astype(np.int32)], True, (90, 90, 90), 1, cv2.LINE_AA)
        for k, v in self.J.items():
            cv2.circle(img, tuple(np.round(v).astype(int)), 3, (0, 0, 0), -1)
        return img
