"""입체 팝업 애니메이션 v0 — 3D 팝업 카드 (OpenCV, CPU, 학습 없음).

입력: 원본 BGR 사진 + 캐릭터 마스크 (segment_character() 결과, 원본 크기, 255/0)
출력: 배경이 투명한 BGRA 프레임 리스트 → APNG(투명 유지) / GIF·MP4(흰 배경)

아이디어: 오려낸 캐릭터를 '두께가 있는 종이 카드'로 보고 3D 공간에 세운 뒤 원근 카메라로 찍음.
그림 자체에는 음영을 넣지 않음 (원래 색 그대로). 입체감은 기하에서만 나옴:
  - 원근 투영: 카드는 평면이라 텍스처 → 화면이 호모그래피 하나 → cv2.warpPerspective
  - 두께: 카드 법선 방향으로 조금씩 밀린 실루엣을 뒤에서부터 여러 겹 그려 옆면(종이 단면)을 만듦
  - 회전: 바닥에 누운 상태에서 일어서는 팝업북 동작(pitch), 좌우로 돌기(yaw), 기울기(roll)
  - 바닥 그림자: 평행광으로 카드를 바닥 평면에 투영 (이것도 호모그래피). 캐릭터 위가 아니라 바닥에만 생김

좌표계: 세계 X 오른쪽, Y 위, Z 카메라 쪽. 바닥은 Y=0, 카드의 발(pivot)이 원점.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

CARD_MOTIONS = ('bounce', 'turn', 'sway', 'jelly')          # 카드 전체 움직임 (관절 없어도 됨)
LIMB_MOTIONS = ('wave', 'march', 'jumpjack', 'dance')      # 팔다리 움직임 (관절 필요)
MOTIONS = CARD_MOTIONS + LIMB_MOTIONS


# ---------------------------------------------------------------- 준비 단계 (한 번만)

def clean_mask(mask):
    """255/0 마스크 → 0/1 uint8. 구멍 메우고 가장 큰 덩어리만 (J 결과는 이미 그렇지만 다른 마스크도 받기 위해)."""
    m = (mask > 127).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        raise ValueError('빈 마스크')
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 1, cv2.FILLED)
    return filled


@dataclass
class Card:
    """오려낸 캐릭터 카드 (마스크 범위로 자른 텍스처)."""
    rgb: np.ndarray       # (h, w, 3) float32 0~1, 원래 색 그대로
    alpha: np.ndarray     # (h, w) float32 0~1, 부드러운 경계
    pivot: tuple          # (x, y) 발 위치 (카드 텍스처 좌표)
    w: float              # 캐릭터 가로 (px)
    h: float              # 캐릭터 세로 (px)
    info: dict = field(default_factory=dict)
    rig: object = None    # limb_rig.LimbRig (관절을 주면)


def build_card(bgr, mask, tex_bgr=None, margin=4, joints=None):
    """원본 + 마스크 → Card. tex_bgr: 텍스처로 쓸 사진 (예: v4 줄 지운 컬러). 없으면 원본.
    joints: 관절 이름 → (x, y) 원본 좌표. 주면 팔다리 리그를 만들고, 팔다리가 움직일 여백을 크게 둠."""
    m01 = clean_mask(mask)
    tex = bgr if tex_bgr is None else tex_bgr
    ys, xs = np.nonzero(m01)
    if joints is not None:
        margin = max(margin, int(0.35 * max(xs.max() - xs.min(), ys.max() - ys.min())))
    # 사진 밖까지 여백을 두려고 0 으로 패딩한 뒤 자름
    mp = cv2.copyMakeBorder(m01, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=0)
    tp = cv2.copyMakeBorder(tex, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=0)
    y0, y1 = ys.min(), ys.max() + 1 + 2 * margin
    x0, x1 = xs.min(), xs.max() + 1 + 2 * margin
    m = mp[y0:y1, x0:x1]
    alpha = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.7)
    rgb = tp[y0:y1, x0:x1].astype(np.float32) / 255
    cy, cx = np.nonzero(m)
    y_bot = int(cy.max())
    foot = cy >= y_bot - max(2, int(0.08 * (cy.max() - cy.min())))
    off = np.array([x0 - margin, y0 - margin], float)       # 원본 좌표 = 카드 좌표 + off
    card = Card(rgb=rgb, alpha=alpha, pivot=(float(cx[foot].mean()), float(y_bot)),
                w=float(cx.max() - cx.min() + 1), h=float(cy.max() - cy.min() + 1),
                info={'area': int(m01.sum()), 'offset': off.tolist(), 'margin': int(margin)})
    if joints is not None:
        from limb_rig import LimbRig
        jc = {k: np.asarray(v, float) - off for k, v in joints.items() if not k.startswith('_')}
        card.rig = LimbRig(alpha, rgb, jc)
        card.info['still'] = list(joints.get('_still', []))   # 관절 추정이 못 찾은 팔다리 → 움직이지 않음
        card.info['mesh'] = {'vertices': int(len(card.rig.V)), 'triangles': int(len(card.rig.T)),
                             'moving_triangles': int(len(card.rig.moving))}
    return card


@dataclass
class Camera:
    K: np.ndarray         # 3x3 내부 행렬
    Rv: np.ndarray        # 3x3 세계 → 카메라 회전 (행: 오른쪽, 아래, 앞)
    C: np.ndarray         # 카메라 위치 (세계)
    size: tuple           # (W, H) 캔버스


def make_camera(card, elev_deg=20.0, dist=2.8):
    """캐릭터 정면에서 elev_deg 만큼 위에서 내려다보는 원근 카메라. dist 가 작을수록 원근이 강해짐.
    초점거리 = 거리 로 두어 서 있는 카드가 원본과 비슷한 크기로 찍히게 함."""
    S = max(card.w, card.h)
    D = dist * S
    e = math.radians(elev_deg)
    target = np.array([0.0, 0.45 * card.h, 0.0])
    C = target + D * np.array([0.0, math.sin(e), math.cos(e)])
    f = target - C
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 1.0, 0.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    W, H = int(2.6 * S), int(2.3 * S)
    K = np.array([[D, 0, W / 2], [0, D, H / 2], [0, 0, 1.0]])
    return Camera(K=K, Rv=np.stack([r, d, f]), C=C, size=(W, H))


# ---------------------------------------------------------------- 3D 기하

def rotation(yaw=0.0, roll=0.0, pitch=0.0):
    """카드 회전 (도). pitch: X축(발 라인) — -90 이면 바닥에 누움(머리가 안쪽), roll: Z축 기울기, yaw: Y축 돌기."""
    a, b, c = (math.radians(v) for v in (yaw, roll, pitch))
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(c), -math.sin(c)], [0, math.sin(c), math.cos(c)]])
    return Ry @ Rz @ Rx


def card_to_world(card, p, z=0.0):
    """카드 텍스처 좌표 (x, y, 1) → 세계 좌표 (3x3 행렬). z: 카드 법선 방향 오프셋 (두께용, 음수 = 뒤)."""
    px, py = card.pivot
    sx, sy = p['sx'], p['sy']
    B = np.array([[sx, 0, -sx * px], [0, -sy, sy * py], [0, 0, z]])   # → 카드 로컬 (u 오른쪽, v 위, z)
    R = rotation(p['yaw'], p['roll'], p['pitch'])
    P = R @ B
    P[:, 2] += np.array([0.0, p['hop'] * card.h, 0.0])
    return P, R


def project(cam, P):
    """세계 좌표 행렬 P (x,y,1 → 세계) → 텍스처 → 화면 호모그래피."""
    Mc = cam.Rv @ P
    Mc[:, 2] -= cam.Rv @ cam.C
    return cam.K @ Mc


def floor_projector(light):
    """평행광 light(빛이 나아가는 방향, y<0)으로 점을 바닥 Y=0 에 투영하는 3x3 행렬."""
    L = np.asarray(light, float)
    return np.eye(3) - np.outer(L, [0.0, 1.0, 0.0]) / L[1]


# ---------------------------------------------------------------- 움직임

def ease_out_back(x, s=1.4):
    x = min(max(x, 0.0), 1.0) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


POP_OVERSHOOT = 2.2      # 일어설 때 앞으로 넘어갔다 돌아오는 정도 (클수록 탄력 있음)


def popup(u):
    """0 → 1, 시작과 끝 속도가 0 이고 중간에 넘어갔다 돌아옴 (팝업북이 탁 펼쳐지는 느낌)."""
    return ease_out_back(smoothstep(u), POP_OVERSHOOT)


def hop_curve(q, height, air=0.62, stretch=None, squash=None):
    """통통 튀는 점프 한 번 (q 0~1). 공중 [0, air): 포물선으로 빠르게 떠올랐다 떨어짐, 빠를수록 세로로 늘어남.
    땅 [air, 1): 착지하자마자 납작하게 찌그러졌다가 펴지면서 다시 뜀 (squash & stretch).
    → (hop, sx, sy, pitch). stretch·squash 기본값은 높이에 비례."""
    stretch = 0.55 * height if stretch is None else stretch
    squash = 1.1 * height if squash is None else squash
    if q < air:
        u = q / air
        st = stretch * (2 * u - 1) ** 2                      # 땅 근처(빠를 때) 가장 길쭉
        return height * 4 * u * (1 - u), 1 - 0.5 * st, 1 + st, -4.0 * math.sin(2 * math.pi * u)
    v = (q - air) / (1 - air)
    d = math.sin(math.pi * v)
    sy = 1 + stretch - (stretch + squash) * d               # 길쭉 → 납작 → 길쭉 (경계에서 값이 이어짐)
    sx = 1 - 0.5 * stretch + (0.5 * stretch + 0.6 * squash) * d
    return 0.0, sx, sy, 0.0


def apply_hop(p, q, height, **kw):
    p['hop'], p['sx'], p['sy'], pitch = hop_curve(q, height, **kw)
    p['pitch'] = p.get('pitch', 0.0) + pitch


def pos2(s):
    """max(0, s) 대신 쓰는 부드러운 버전: 0 에서 꺾이지 않고 기울기 0 으로 이어짐."""
    return s * s if s > 0 else 0.0


FLAT = dict(pitch=-90.0, yaw=0.0, roll=0.0, hop=0.0, sx=1.0, sy=1.0, jelly=(0.0, 0.0), limbs={})


def pose_at(t, motion, intro=1.0, period=1.6, rig=None):
    """시간 t(초) → 포즈. pitch/yaw/roll(도), hop(캐릭터 높이 비율), sx/sy(발 기준 배율), jelly(위상, 세기),
    limbs(뼈 이름 → 부모 기준 회전 각도, rig 가 있을 때)."""
    p = dict(FLAT, pitch=0.0, limbs={})
    if t < intro:  # 팝업북처럼 바닥에서 일어섬 (살짝 앞으로 넘어갔다가 제자리)
        u = t / intro
        p['pitch'] = -90.0 * (1 - popup(u))
        p['yaw'] = -12.0 * math.sin(math.pi * u) ** 2
        return p
    ph = ((t - intro) / period) % 1.0
    w = 2 * math.pi * ph
    if motion == 'bounce':
        p['yaw'] = 14.0 * math.sin(w)
        apply_hop(p, (ph * 2) % 1.0, 0.16)                # 한 주기에 두 번, 높이 키의 16%
    elif motion == 'turn':
        p['yaw'] = 42.0 * math.sin(w)
        apply_hop(p, (ph * 2) % 1.0, 0.05)                # 돌면서 작게 통통
    elif motion == 'sway':
        p['roll'] = 9.0 * math.sin(w)
        p['yaw'] = 18.0 * math.sin(w + math.pi / 2)
        apply_hop(p, (ph * 2 + 0.31) % 1.0, 0.05)         # 양 끝으로 기울었을 때 착지
    elif motion == 'jelly':
        p['jelly'] = (w, 0.06)
        p['yaw'] = 16.0 * math.sin(w)
        p['sy'] = 1 + 0.03 * math.sin(2 * w)
        p['sx'] = 1 - 0.02 * math.sin(2 * w)
    elif motion in LIMB_MOTIONS:
        if rig is None:
            raise ValueError(f'{motion} 은 관절이 필요함 (--joints)')
        p.update(limb_pose(motion, ph, rig))
        return p
    else:
        raise ValueError(f'motion 은 {MOTIONS} 중 하나')
    if rig is not None:                                   # 카드 움직임에 팔다리가 따라 움직이는 보조 동작
        p['limbs'] = secondary_limbs(motion, ph, p, rig)
    return p


def _arm(rig, A, side, up, bend=0.0, relative=False):
    """팔: up = 위팔 높이 (바깥 수평 0, 위 +90, 아래 -90 도. relative=True 면 처음 자세에서 더 올리는 각도),
    bend = 아래팔을 같은 방향으로 더 접는 각도. 그림마다 팔 방향이 달라도 부호를 자동으로 맞춤."""
    s = rig.raise_sign(f'{side}_upper')
    rot = up if relative else up - rig.elevation(f'{side}_upper')
    A[f'{side}_upper'] = s * rot
    A[f'{side}_lower'] = s * bend


def _leg(rig, A, side, out, knee=0.0):
    """다리: out = 허벅지를 바깥으로 벌리는 각도, knee = 정강이를 안쪽으로 접는 각도."""
    s = rig.outward_sign(f'{side}_thigh')
    A[f'{side}_thigh'] = s * out
    A[f'{side}_shin'] = -s * knee


def limb_pose(motion, ph, rig):
    """팔다리 동작 한 주기 (ph 0~1) → 카드 포즈 일부 + limbs."""
    w = 2 * math.pi * ph
    A, p = {}, {}
    if motion == 'wave':                       # 한 손 들고 흔들기
        _arm(rig, A, 'left', 55, 30 + 22 * math.sin(2 * w))      # 아래팔이 거의 세로로 서서 좌우로
        _arm(rig, A, 'right', -35 + 8 * math.sin(w))
        A['head'] = 7 * math.sin(w)
        p['yaw'] = 10 * math.sin(w)
        apply_hop(p, (ph * 2) % 1.0, 0.04)                # 손 흔드는 박자에 맞춰 작게 통통
    elif motion == 'march':                    # 제자리 걷기: 무릎 번갈아 들기, 팔은 반대로
        s = math.sin(w)
        _leg(rig, A, 'right', 26 * pos2(s), 55 * pos2(s))
        _leg(rig, A, 'left', 26 * pos2(-s), 55 * pos2(-s))
        _arm(rig, A, 'right', -45 + 45 * pos2(-s), 30 * pos2(-s))
        _arm(rig, A, 'left', -45 + 45 * pos2(s), 30 * pos2(s))
        A['head'] = 4 * math.sin(2 * w)
        p['yaw'] = 12 * s
        apply_hop(p, (ph * 2 - 0.5 + 0.31) % 1.0, 0.05)   # 무릎이 가장 높을 때 공중 꼭대기
    elif motion == 'jumpjack':                 # 팔 벌려 뛰기
        k = (1 - math.cos(w)) / 2
        for side in ('right', 'left'):
            _arm(rig, A, side, -50 + 105 * k, -10 * k)           # 머리 위로 V 자 (얼굴을 가리지 않게)
            _leg(rig, A, side, 20 * k)
        p['yaw'] = 8 * math.sin(w)
        apply_hop(p, (ph * 2 + 0.81) % 1.0, 0.14)         # 팔을 다 내렸을 때·다 올렸을 때 착지해서 납작
    elif motion == 'dance':                    # 팔 번갈아 올리고 엉덩이 흔들기
        _arm(rig, A, 'right', 5 + 40 * math.sin(w), 30 * math.sin(2 * w))
        _arm(rig, A, 'left', 5 - 40 * math.sin(w), -30 * math.sin(2 * w))
        for side in ('right', 'left'):
            _leg(rig, A, side, 10 + 6 * math.sin(2 * w), 12)
        A['head'] = -10 * math.sin(w)
        p['roll'] = 6 * math.sin(w)
        p['yaw'] = 16 * math.sin(w)
        apply_hop(p, (ph * 2 + 0.81) % 1.0, 0.06)         # 박자마다 통통
    p['limbs'] = A
    return p


def secondary_limbs(motion, ph, p, rig):
    """카드 동작에 팔다리가 자연스럽게 따라오게 (점프하면 팔이 올라가는 식). 처음 자세 기준 상대 각도."""
    A = {}
    w = 2 * math.pi * ph
    if motion == 'bounce':
        k = p['hop'] / 0.16
        for side in ('right', 'left'):
            _arm(rig, A, side, 45 * k, 15 * k, relative=True)
            _leg(rig, A, side, 8 * k, 10 * k)
    elif motion in ('sway', 'turn'):
        _arm(rig, A, 'right', 12 * math.sin(w - 0.8), relative=True)
        _arm(rig, A, 'left', -12 * math.sin(w - 0.8), relative=True)
        A['head'] = -5 * math.sin(w)
    return A


def _jelly(card, phase, amp, rgb, alpha):
    """발은 고정, 위로 갈수록 크게 좌우로 출렁이는 텍스처 (cv2.remap)."""
    h, w = alpha.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    k = np.clip((card.pivot[1] - yy) / card.h, 0, 1)
    dx = amp * card.h * (k ** 1.5) * np.sin(phase - 2.2 * k)
    mx, my = xx - dx, yy
    rgb = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    a = cv2.remap(alpha, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return rgb, a


# ---------------------------------------------------------------- 렌더링

@dataclass
class Style:
    thickness: float = 0.03           # 카드 두께 (캐릭터 크기 비율)
    edge: tuple = (0.68, 0.72, 0.76)  # 옆면(종이 단면) 색 BGR
    back: tuple = (0.94, 0.95, 0.96)  # 뒷면(종이 뒤) 색 BGR
    light: tuple = (0.45, -1.0, -0.55)  # 바닥 그림자용 평행광 방향 (오른쪽 뒤로 그림자)
    shadow: float = 0.30              # 바닥 그림자 진하기 (0 이면 그림자 없음)


def render_frame(card, cam, p, style=Style()):
    """포즈 p → BGRA uint8 (배경 투명). 바닥 그림자 → 옆면(뒤에서부터) → 앞면(또는 뒷면) 순서로 덮어 그림.
    속도: 호모그래피를 모두 먼저 구하고, 그 투영 범위(ROI)에서만 와핑·합성함."""
    W, H = cam.size
    rgb, a = card.rgb, card.alpha
    if card.rig is not None and p.get('limbs'):          # 1) 팔다리 변형 (카드 텍스처 위에서)
        rgb, a = card.rig.deform(p['limbs'])
    if p['jelly'][1] > 0:                                  # 2) 젤리 출렁임
        rgb, a = _jelly(card, *p['jelly'], rgb, a)
    S = max(card.w, card.h)
    T = style.thickness * S

    # 1) 어느 면이 보이는지: 카드 법선과 카메라 방향
    P0, R = card_to_world(card, p, 0.0)
    n = R @ np.array([0.0, 0.0, 1.0])
    center = P0 @ np.array([card.pivot[0], card.pivot[1] - card.h / 2, 1.0])
    front = float(n @ (cam.C - center)) > 0

    # 2) 그릴 것 목록 (뒤에서 앞 순서): (호모그래피, 종류)
    jobs = []
    if style.shadow > 0:
        jobs.append((project(cam, floor_projector(style.light) @ P0), 'shadow'))
    n_layers = max(2, int(math.ceil(T / 1.3)))   # 층 간격 약 1.3px (빈틈 없이 보이는 최소)
    zs = np.linspace(-T, 0.0, n_layers + 1)
    zs = zs[:-1] if front else zs[::-1][:-1]
    for z in zs:
        jobs.append((project(cam, card_to_world(card, p, float(z))[0]), 'edge'))
    if front:
        jobs.append((project(cam, P0), 'front'))
    else:
        jobs.append((project(cam, card_to_world(card, p, -T)[0]), 'back'))

    # 3) ROI: 캐릭터가 실제로 있는 범위(알파 > 0)를 투영한 사각형들을 감싸는 범위 (+그림자 블러 여유)
    #    텍스처 전체(팔다리용 여백 포함)를 쓰면 빈 여백까지 와핑해서 몇 배 느려짐
    bx, by, bw, bh = cv2.boundingRect((a > 0.004).astype(np.uint8))
    corners = np.array([[bx, by, 1], [bx + bw, by, 1], [bx + bw, by + bh, 1], [bx, by + bh, 1]], float).T
    pts = []
    for Hm, _ in jobs:
        q = Hm @ corners
        pts.append(q[:2] / q[2])
    pts = np.hstack(pts)
    blur = 1.5 + 0.004 * S + 0.08 * S * p['hop']
    m = int(3 * blur) + 2
    x0, y0 = max(0, int(pts[0].min()) - m), max(0, int(pts[1].min()) - m)
    x1, y1 = min(W, int(pts[0].max()) + m + 1), min(H, int(pts[1].max()) + m + 1)
    rw, rh = x1 - x0, y1 - y0
    Tr = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])

    acc = np.zeros((rh, rw, 3), np.float32)       # 미리 곱한(premultiplied) 색
    A = np.zeros((rh, rw), np.float32)

    def warp(img, Hm):
        return cv2.warpPerspective(img, Tr @ Hm, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def over(color_pre, al):
        nonlocal acc, A
        acc = color_pre + acc * (1 - al[..., None])
        A = al + A * (1 - al)

    edge = np.asarray(style.edge, np.float32)
    back = np.asarray(style.back, np.float32)
    keep = None                                   # 옆면 층들을 지나고 남는 비율 Π(1 - 알파)
    for i, (Hm, kind) in enumerate(jobs):
        if kind == 'shadow':                      # 바닥에 투영, 떠오를수록 옅고 흐리게
            sa = cv2.GaussianBlur(warp(a, Hm), (0, 0), blur) * (style.shadow / (1 + 6 * p['hop']))
            acc *= (1 - sa[..., None]); A = sa + A * (1 - sa)
        elif kind == 'edge':                      # 옆면(종이 단면): 모두 같은 색이라 한 번에 합성해도 결과가 같음
            la = warp(a, Hm)
            keep = (1 - la) if keep is None else cv2.multiply(keep, 1 - la)
            if i + 1 == len(jobs) or jobs[i + 1][1] != 'edge':
                cov = 1 - keep
                acc = cov[..., None] * edge + acc * keep[..., None]
                A = cov + A * keep
                keep = None
        elif kind == 'front':                     # 원래 그림 그대로 (음영 없음)
            over(warp(rgb * a[..., None], Hm), warp(a, Hm))
        else:                                     # 뒷면(종이 뒤)
            ba = warp(a, Hm)
            over(ba[..., None] * back, ba)

    out = np.zeros((H, W, 4), np.uint8)
    color = acc / np.maximum(A, 1e-6)[..., None]
    out[y0:y1, x0:x1] = (np.clip(np.dstack([color, A]), 0, 1) * 255).astype(np.uint8)
    return out


def crop_to_content(frames, margin=8):
    """투명 프레임들을 모든 프레임의 내용(알파>0)을 합친 범위로 똑같이 자름."""
    acc = np.zeros(frames[0].shape[:2], bool)
    for f in frames:
        acc |= f[..., 3] > 2
    ys, xs = np.nonzero(acc)
    H, W = acc.shape
    y0, y1 = max(0, ys.min() - margin), min(H, ys.max() + 1 + margin)
    x0, x1 = max(0, xs.min() - margin), min(W, xs.max() + 1 + margin)
    return [f[y0:y1, x0:x1] for f in frames]


STILL_BONES = {'right_arm': ('right_upper', 'right_lower'), 'left_arm': ('left_upper', 'left_lower'),
               'right_leg': ('right_thigh', 'right_shin'), 'left_leg': ('left_thigh', 'left_shin'), 'head': ('head',)}
FOLLOW = {'right_lower': 'right_upper', 'left_lower': 'left_upper', 'right_shin': 'right_thigh', 'left_shin': 'left_thigh'}


def scale_pose(p, r):
    """서 있는 자세(r=0)와 동작 포즈(r=1) 사이. 서서히 시작하고 멈출 때."""
    q = dict(p)
    for k in ('yaw', 'roll', 'pitch', 'hop'):
        q[k] = p[k] * r
    q['sx'], q['sy'] = 1 + (p['sx'] - 1) * r, 1 + (p['sy'] - 1) * r
    q['jelly'] = (p['jelly'][0], p['jelly'][1] * r)
    q['limbs'] = {k: v * r for k, v in p['limbs'].items()}
    return q


def timeline(loops=3, intro=0.7, period=1.2, hold=0.3, ramp=0.4, outro=0.6):
    """구간 길이(초). 누운 상태 hold → 일어서기 intro → 동작 loops 번 → 다시 눕기 outro."""
    t_end = intro + loops * period
    return dict(hold=hold, intro=intro, t_end=t_end, total=hold + t_end + outro, ramp=ramp, outro=outro, period=period)


def pose_full(t, motion, tl, rig=None):
    """누운 상태(hold) → 일어서기(intro) → 동작 (ramp 초 동안 서서히 커지고, 끝나기 ramp 초 전부터 서서히 작아짐)
    → 다시 바닥으로 접힘(outro). 처음과 끝이 둘 다 누운 상태라 GIF·APNG 를 반복 재생해도 튀지 않음."""
    t = t - tl['hold']
    if t < 0:
        return dict(FLAT)
    if t < tl['intro']:
        return pose_at(t, motion, tl['intro'], tl['period'], rig)
    if t < tl['t_end']:
        p = pose_at(t, motion, tl['intro'], tl['period'], rig)
        if tl['ramp'] > 0:
            r = smoothstep((t - tl['intro']) / tl['ramp']) * smoothstep((tl['t_end'] - t) / tl['ramp'])
            p = scale_pose(p, r)
        return p
    u = min(1.0, (t - tl['t_end']) / tl['outro']) if tl['outro'] > 0 else 1.0
    p = dict(FLAT, pitch=0.0, limbs={})
    p['pitch'] = -90.0 * (1 - popup(1 - u))           # 인트로를 거꾸로 (살짝 뒤로 젖혔다가 바닥으로 접힘)
    p['yaw'] = 12.0 * math.sin(math.pi * u) ** 2
    return p


def pose_with_follow(t, motion, tl, rig=None, lag=0.05):
    """아래팔·정강이가 위팔·허벅지를 lag 초 늦게 따라감 (follow-through). 머리도 lag 초 늦게.
    아래팔의 '화면에서의 방향'이 위팔의 lag 초 전 방향을 따라가게 함 → 팔을 휘두르면 끝이 살짝 끌려옴."""
    p = pose_full(t, motion, tl, rig)
    if not p['limbs'] or lag <= 0:
        return p
    late = pose_full(t - lag, motion, tl, rig)['limbs']
    A = dict(p['limbs'])
    for child, parent in FOLLOW.items():
        if child in A or parent in A:
            A[child] = late.get(parent, 0.0) + late.get(child, 0.0) - A.get(parent, 0.0)
    if 'head' in A:
        A['head'] = late.get('head', 0.0)
    p['limbs'] = A
    return p


def pose_sequence(card, motion, fps=30, loops=3, intro=0.7, period=1.2, hold=0.3, ramp=0.4, outro=0.6, lag=0.05):
    """프레임마다 포즈 리스트와 fps (렌더링 없이 움직임만 확인할 때도 씀)."""
    if motion in LIMB_MOTIONS and card.rig is None:
        raise ValueError(f'{motion} 은 관절이 필요함')
    tl = timeline(loops, intro, period, hold, ramp, outro)
    n = int(round(tl['total'] * fps))
    return [pose_with_follow(i / fps, motion, tl, card.rig, lag) for i in range(n)], fps


def animate(bgr, mask, motion='bounce', fps=30, loops=3, intro=0.7, period=1.2, hold=0.3,
            tex_bgr=None, elev_deg=20.0, dist=2.8, style=Style(), joints=None, ramp=0.4, outro=0.6, lag=0.05,
            joint_prior=0.5):
    """원본 + 마스크 → BGRA 프레임 리스트 (배경 투명).
    누운 상태 hold 초 → 일어서기 intro 초 → 동작 loops 번 (처음·끝 ramp 초는 서서히) → 다시 눕기 outro 초.
    joints(원본 좌표의 관절)를 주면 팔다리도 움직임. lag: 아래팔·정강이가 늦게 따라오는 시간 (0 이면 끔)."""
    if motion in LIMB_MOTIONS and joints is None:
        raise ValueError(f'{motion} 은 관절이 필요함')
    if isinstance(joints, str) and joints == 'auto':   # 마스크에서 관절 자동 추정 (joint_from_mask.py)
        from joint_from_mask import estimate_joints
        joints = estimate_joints(mask, prior=joint_prior)
    card = build_card(bgr, mask, tex_bgr, joints=joints)
    cam = make_camera(card, elev_deg, dist)
    poses, _ = pose_sequence(card, motion, fps, loops, intro, period, hold, ramp, outro, lag)
    still = {b for limb in card.info.get('still', []) for b in STILL_BONES[limb]}
    if still:
        poses = [dict(p, limbs={k: v for k, v in p['limbs'].items() if k not in still}) for p in poses]
    flat, frames = None, []
    for p in poses:
        if p['pitch'] == -90.0 and not p['limbs'] and p['yaw'] == 0.0:   # 누운 상태는 한 번만 그림
            if flat is None:
                flat = render_frame(card, cam, p, style)
            frames.append(flat)
        else:
            frames.append(render_frame(card, cam, p, style))
    return crop_to_content(frames), card


# ---------------------------------------------------------------- 저장

def flatten(f, matte=(255, 255, 255)):
    """BGRA → 단색 배경 위 BGR (GIF·MP4 처럼 투명을 못 담는 형식용). BGR 이면 그대로."""
    if f.ndim == 3 and f.shape[2] == 4:
        a = f[..., 3:4].astype(np.float32) / 255
        return (f[..., :3] * a + np.asarray(matte, np.float32) * (1 - a)).astype(np.uint8)
    return f


def checker(f, cell=12):
    """BGRA → 체커보드 위 BGR (투명이 잘 됐는지 눈으로 확인용)."""
    if f.ndim == 2 or f.shape[2] != 4:
        return f
    H, W = f.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    board = np.where(((yy // cell + xx // cell) % 2)[..., None] == 0, 235, 200).astype(np.float32)
    a = f[..., 3:4].astype(np.float32) / 255
    return (f[..., :3] * a + board * (1 - a)).astype(np.uint8)


def save_apng(frames, path, fps=30):
    """투명 배경 그대로 저장 (애니메이션 PNG, 브라우저에서 <img> 로 재생). 그림자 반투명도 유지."""
    from PIL import Image
    ims = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGRA2RGBA)) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(round(1000 / fps)), loop=0,
                disposal=1, blend=0, optimize=False)


def save_gif(frames, path, fps=30, matte=(255, 255, 255)):
    """GIF 는 반투명을 못 담아서 matte 색(기본 흰색) 위에 합성해 저장."""
    from PIL import Image
    ims = [Image.fromarray(cv2.cvtColor(flatten(f, matte), cv2.COLOR_BGR2RGB)) for f in frames]
    pal = ims[len(ims) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]   # 디더링을 끄면 용량이 1/3
    # GIF 프레임 간격은 10ms 단위 → 30fps(33.3ms)는 30·30·40ms 를 섞어 전체 길이를 정확히 맞춤
    cum = [int(round(i * 100 / fps)) * 10 for i in range(len(q) + 1)]
    dur = [b - a for a, b in zip(cum, cum[1:])]
    q[0].save(path, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=False)


def save_video(frames, path, fps=30, matte=(255, 255, 255)):
    """mp4(mp4v) 또는 webm(VP80, 브라우저 재생용). 확장자로 결정. matte 위에 합성."""
    frames = [flatten(f, matte) for f in frames]
    path = str(path)
    fourcc = cv2.VideoWriter_fourcc(*('VP80' if path.endswith('.webm') else 'mp4v'))
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, fourcc, fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f'VideoWriter 를 열 수 없음: {path}')
    for f in frames:
        vw.write(f)
    vw.release()


def process_panel(bgr, mask, card, frame):
    """보고서용: 원본 | 마스크 | (관절 리그 메시) | 3D 장면 (같은 높이로 이어 붙임). 투명 부분은 체커보드."""
    H = mask.shape[0]

    def fit(img):
        return cv2.resize(img, (int(img.shape[1] * H / img.shape[0]), H))

    def trim(img, a):                                    # 카드 여백을 잘라 캐릭터만
        ys, xs = np.nonzero(a > 0.02)
        m = 6
        return img[max(0, ys.min() - m):ys.max() + m, max(0, xs.min() - m):xs.max() + m]

    tiles = [bgr, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]
    names = ['original', 'mask (J)']
    if card.rig is not None:
        tiles.append(fit(trim(card.rig.debug_weights(), card.alpha)))
        names.append('joints + mesh weights')
    else:
        tiles.append(fit(trim(checker((np.dstack([card.rgb, card.alpha]) * 255).astype(np.uint8)), card.alpha)))
        names.append('cut-out card')
    tiles.append(fit(checker(frame)))
    names.append('3D pop-up')
    out = []
    for t, n in zip(tiles, names):
        t = t.copy()
        cv2.putText(t, n, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(t, n, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
        out += [t, np.full((H, 6, 3), 255, np.uint8)]
    return np.hstack(out[:-1])


def load_joints(path, stem=None):
    """관절 JSON 읽기. {이름: [x, y]} 이거나, 여러 그림을 담은 {이미지 이름: {이름: [x, y]}} 이면 stem 으로 고름."""
    d = json.load(open(path, encoding='utf-8'))
    if 'neck' in d:
        return d
    if stem in d:
        return d[stem]
    raise KeyError(f'{path} 에 {stem} 의 관절이 없음')


def texture_for(bgr, details):
    """분할 J 의 v4 가 공책 줄을 지웠으면(applied) 그 컬러를 텍스처로 — 캐릭터 몸에 줄이 남지 않게."""
    if details is not None and details.get('v4_state') == 'applied':
        return details['clean']
    return None


# ---------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description='입체 팝업 애니메이션 v0 (3D 팝업 카드)')
    ap.add_argument('image')
    ap.add_argument('--bbox', nargs=4, type=float, metavar=('X', 'Y', 'W', 'H'), help='분할 J 에 넣을 bbox (마스크를 줄 때는 불필요)')
    ap.add_argument('--mask', help='마스크 파일 (255=캐릭터). 주면 분할 J 대신 이 마스크 사용 (정답·Meta 마스크 비교용)')
    ap.add_argument('--motion', default='bounce', choices=MOTIONS)
    ap.add_argument('--out', default='out')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--period', type=float, default=1.2, help='동작 한 주기 (초). 짧을수록 빠르고, 길수록 느긋함')
    ap.add_argument('--lag', type=float, default=0.05, help='아래팔·정강이가 늦게 따라오는 시간 (초, 0 = 끔)')
    ap.add_argument('--loops', type=int, default=3)
    ap.add_argument('--elev', type=float, default=20.0, help='카메라 내려다보는 각도 (도)')
    ap.add_argument('--dist', type=float, default=2.8, help='카메라 거리 (캐릭터 크기 배수). 작을수록 원근 강함')
    ap.add_argument('--thickness', type=float, default=0.03, help='카드 두께 (캐릭터 크기 비율)')
    ap.add_argument('--shadow', type=float, default=0.30, help='바닥 그림자 진하기 (0 = 없음)')
    ap.add_argument('--joints', help='관절 JSON (원본 좌표). {이름: [x, y]} 또는 {이미지 이름: {이름: [x, y]}}. '
                                     'auto 면 마스크에서 자동 추정. 주면 팔다리가 움직임 (wave/march/jumpjack/dance 는 필수)')
    ap.add_argument('--joint-prior', type=float, default=0.5, help='--joints auto 일 때 평균 자세와 섞는 비율. '
                                                                   '깔끔한 그림은 0 (뼈대만) 이 팔다리 끝을 더 정확히 잡음')
    ap.add_argument('--video', choices=('none', 'mp4', 'webm'), default='mp4', help='흰 배경 위에 합성해서 저장')
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.image).stem
    tex = None
    if a.mask:
        bgr = cv2.imread(a.image, cv2.IMREAD_COLOR)
        mask = cv2.imread(a.mask, cv2.IMREAD_GRAYSCALE)
    else:
        if a.bbox is None:
            ap.error('--bbox 또는 --mask 가 필요함')
        import seg_j
        bgr, mask, d = seg_j.segment_character_from_file(a.image, a.bbox, return_details=True)
        cv2.imwrite(str(out / f'{stem}_mask.png'), mask)
        tex = texture_for(bgr, d)
    style = Style(thickness=a.thickness, shadow=a.shadow)
    joints = None if not a.joints else 'auto' if a.joints == 'auto' else load_joints(a.joints, stem)
    frames, card = animate(bgr, mask, a.motion, fps=a.fps, loops=a.loops, period=a.period, lag=a.lag, joint_prior=a.joint_prior, tex_bgr=tex,
                           elev_deg=a.elev, dist=a.dist, style=style, joints=joints)
    save_apng(frames, out / f'{stem}_{a.motion}.png', a.fps)
    save_gif(frames, out / f'{stem}_{a.motion}.gif', a.fps)
    if a.video != 'none':
        save_video(frames, out / f'{stem}_{a.motion}.{a.video}', a.fps)
    print(json.dumps({'frames': len(frames), 'size': frames[0].shape[:2], **card.info}, ensure_ascii=False))


if __name__ == '__main__':
    main()
