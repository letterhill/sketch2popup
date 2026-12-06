"""전처리_분할_최종.ipynb 의 [core] 셀을 그대로 모은 모듈 (자동 추출, 본문 수정 없음).
원본 노트북이 기준이며, 이 파일은 애니메이션에서 import 하기 위한 사본임."""


# [core] 라이브러리
import os, json, types
import numpy as np
import cv2
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d

# [core] preprocess.py 발췌 (원문 그대로)
def to_gray(img):
    """BGR/RGB 3채널 -> gray. 이미 gray 면 그대로. (RGB 와 BGR 의 gray 차이는 작다)"""
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        img = img[:, :, :3]
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def content_rect(gray, thr=8):
    """검은 여백(letterbox)을 뺀 내용 영역 (x0, y0, x1, y1)."""
    rows = np.where(gray.mean(axis=1) > thr)[0]
    cols = np.where(gray.mean(axis=0) > thr)[0]
    if len(rows) == 0 or len(cols) == 0:
        return 0, 0, gray.shape[1], gray.shape[0]
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def crop_context(gray, bbox, margin=0.10):
    """bbox 에 margin 만큼 여유를 둔 crop 영역과, 그 안에서 bbox 의 위치.

    반환: (x0, y0, x1, y1) crop 영역(원본 좌표), (bx0, by0, bx1, by1) bbox(crop 좌표)
    여유 영역은 배경(조명·종이) 추정에 쓰고, 분할은 bbox 안에서만 한다.
    """
    x, y, w, h = [float(v) for v in bbox]
    cx0, cy0, cx1, cy1 = content_rect(gray)
    mx, my = w * margin, h * margin
    x0 = int(max(cx0, np.floor(x - mx)))
    y0 = int(max(cy0, np.floor(y - my)))
    x1 = int(min(cx1, np.ceil(x + w + mx)))
    y1 = int(min(cy1, np.ceil(y + h + my)))
    x1, y1 = max(x1, x0 + 16), max(y1, y0 + 16)
    bx0 = int(max(x0, np.floor(x))) - x0
    by0 = int(max(y0, np.floor(y))) - y0
    bx1 = int(min(x1, np.ceil(x + w))) - x0
    by1 = int(min(y1, np.ceil(y + h))) - y0
    bx1, by1 = max(bx1, bx0 + 8), max(by1, by0 + 8)
    return (x0, y0, x1, y1), (bx0, by0, bx1, by1)


def erode_dark(g, k=3):
    """어두운 선을 k x k 최소값 필터로 굵게 함. k는 픽셀 단위 (512px 기준 데이터에서 확인)."""
    return cv2.erode(g, np.ones((k, k), np.uint8))


def ink_map(g, ks=(9, 25, 61, 121), gates=(0.0, 0.20, 0.30, 0.38)):
    """주변(closing)보다 얼마나 어두운지를 0~1 비율로 잰 지도 (다중 크기 black top-hat).
    작은 커널은 얇은 선, 큰 커널은 꽉 찬 덩어리를 잡음. 큰 커널은 gates를 넘을 때만 인정해서 넓고 덜 어두운 그림자는 걸러짐.
    커널은 가로세로 500~600px 크롭 기준. 25보다 큰 커널은 절반 해상도에서 계산함."""
    h, w = g.shape
    out = np.zeros((h, w), np.float32)
    for k, gt in zip(ks, gates):
        s = 1 if k <= 25 else 2
        f = g if s == 1 else cv2.resize(g, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA)
        kk = k if s == 1 else (k // 2) | 1
        P = kk + 9
        f = cv2.copyMakeBorder(f, P, P, P, P, cv2.BORDER_REPLICATE).astype(np.float32)
        C = cv2.morphologyEx(f, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
        r = np.clip((C - f) / np.maximum(C, 30), 0, 1)[P:-P, P:-P]
        r = np.where(r > gt, r, 0)
        if s == 2:
            r = cv2.resize(r, (w, h), interpolation=cv2.INTER_LINEAR)
        out = np.maximum(out, r)
    return out


def tophat2(g, lo_k=3.0, hi_frac=0.5, min_area=12, bold_pct=90, gam=0.8, border_frac=0.04, gates=(0.0, 0.20, 0.30, 0.38)):
    """ink_map + 이력 임계 + 자동 진하기. 흰 바탕에 검은 선인 같은 크기 gray를 돌려줌.
    low = 안쪽 영역 중앙값 + lo_k * MAD. 약한 선(low 초과)은 강한 선(high 초과)과 이어진 덩어리만 남김.
    high는 선 세기 최댓값의 85%를 넘지 않게 제한 (넘으면 잡음 큰 사진이 통째로 비어 버림).
    선 세기의 bold_pct 분위 값을 검정으로 맞추고, 바깥 border_frac 띠는 0으로 둠."""
    r = ink_map(g, gates=gates)
    bh, bw = max(1, int(border_frac * g.shape[0])), max(1, int(border_frac * g.shape[1]))
    inner = r[bh:-bh, bw:-bw]
    med = np.median(inner)
    mad = np.median(np.abs(inner - med)) * 1.4826            # 잡음 기준은 안쪽에서만 (띠를 0으로 만들기 전에 계산)
    r[:bh, :] = 0; r[-bh:, :] = 0; r[:, :bw] = 0; r[:, -bw:] = 0
    low = med + lo_k * mad
    high = min(max(low * 1.5, hi_frac * np.percentile(r, 99.7)), 0.85 * r.max())
    weak = cv2.morphologyEx((r > low).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    mx = np.zeros(n, np.float32)
    np.maximum.at(mx, lab.ravel(), r.ravel())
    keep = (mx > high) & (st[:, cv2.CC_STAT_AREA] >= min_area)
    keep[0] = False
    rk = np.where(keep[lab], r, 0)
    pos = rk[rk > 0]
    scale = max(np.percentile(pos, bold_pct), 0.15) if pos.size else 1.0
    return (255 * (1 - np.clip(rk / scale, 0, 1) ** gam)).astype(np.uint8)


def gate_to_bbox(g, inner, pad_frac=0.03):
    """bbox(+pad_frac) 바깥을 흰색으로. 책상이나 사진 모서리가 선으로 남는 것을 막음.
    선이 전부 bbox 안에 있다고 가정하므로, bbox가 헐거우면 pad_frac을 키울 것 (예: 0.05)."""
    x0, y0, x1, y1 = inner
    p = int(pad_frac * max(x1 - x0, y1 - y0))
    out = np.full_like(g, 255)
    ya, yb = max(0, y0 - p), min(g.shape[0], y1 + p)
    xa, xb = max(0, x0 - p), min(g.shape[1], x1 + p)
    out[ya:yb, xa:xb] = g[ya:yb, xa:xb]
    return out


def apply_steps(g, steps, inner=None):
    for s in steps:
        if s == 'lines':
            g = suppress_lines(g, inner=inner)       # bbox 위치를 알아야 캐릭터 선을 지키며 줄을 지울 수 있다
        elif s == 'gate':
            g = gate_to_bbox(g, inner)               # bbox 바깥의 결과를 버린다 (종이 바깥 잔여 제거)
        else:
            g = STEPS[s](g) if isinstance(s, str) else s(g)
    return g


STEPS = {                                          # 원본 STEPS 중 v3 / v3_thick 경로가 쓰는 두 항목만
    'tophat2': tophat2,
    'erode5': lambda g: erode_dark(g, 5),            # v3: 가는 선을 굵게 해서 윤곽을 닫는다 (5x5). 분할기가 안쪽을 채우려면 윤곽이 닫혀 있어야 한다
}


def plan_steps(mode, flags=None):
    """mode -> 적용할 모듈 순서.
    'none' / 'a+b' (모듈 이름을 +로 연결) / 'always' / 'auto'(플래그 기반)"""
    if isinstance(mode, (list, tuple)):      # 모듈 이름 또는 함수의 목록을 직접 지정 (파라미터 스윕용)
        return list(mode)
    if mode in (None, 'none', 'raw'):
        return []
    if mode == 'always':
        return ['median3', 'flat_block', 'lines']
    if mode == 'v2':                         # 05번 노트북 최종 후보: 강한 CLAHE -> 조명 평탄화 -> 어두운 선 굵게
        return ['clahe_strong', 'flat_morph', 'erode3']
    if mode == 'v3':                         # 최종
        return ['tophat2', 'gate']
    if mode == 'v3_thick':                   # 대안: v3 + 선 굵게(5x5)
        return ['tophat2', 'erode5', 'gate']
    if mode == 'default':                    # 05번 노트북 결론: 사진을 가리지 않고 CLAHE 하나 (조건부 적용은 이득이 확인되지 않음)
        return ['clahe']
    if mode == 'auto':
        f = flags or {}
        steps = []
        if f.get('noisy'):
            steps.append('median3')
        if f.get('uneven'):
            steps.append('flat_block')       # 조명 균일화는 밝기도 같이 맞춘다
        elif f.get('dark'):
            steps.append('stretch')
        if f.get('busy'):
            steps.append('lines')
        return steps
    steps = mode.split('+')
    for s in steps:
        if s not in STEPS:
            raise ValueError(f'모르는 전처리: {s} (가능: {sorted(STEPS)})')
    return steps


def preprocess(img, bbox, mode='auto', thresholds=None, flags=None, margin=0.10, return_info=False):
    """전처리 진입점. 입력과 같은 크기의 gray 이미지를 돌려준다 (좌표 유지).

    img: BGR/RGB/gray, bbox: [x, y, w, h] (이미지 좌표), mode: plan_steps 참고
    flags: 직접 넘기면 진단을 건너뛴다. 없으면 mode='auto' 일 때만 이미지에서 진단한다.
    """
    g = to_gray(img)
    (x0, y0, x1, y1), inner = crop_context(g, bbox, margin)
    gc = g[y0:y1, x0:x1]
    info = {'crop': (x0, y0, x1, y1)}
    if mode == 'auto' and flags is None:
        info['measures'] = measure(gc, inner)
        flags = flags_from_measures(info['measures'], thresholds)
    steps = plan_steps(mode, flags)
    info['flags'], info['steps'] = flags, steps
    out = g.copy()
    out[y0:y1, x0:x1] = apply_steps(gc, steps, inner=inner)
    return (out, info) if return_info else out


def largest_filled(binary):
    """이진 영상에서 가장 큰 덩어리를 골라 윤곽 안쪽을 채운다."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8))
    if n < 2:
        return np.zeros(binary.shape, bool)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = np.zeros(binary.shape, np.uint8)
    cv2.drawContours(m, cnts, -1, 1, -1)
    return m > 0


def seg_otsu(gb):
    _, b = cv2.threshold(gb, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return largest_filled(b > 0)


SEGMENTERS = {'otsu': seg_otsu}                      # 원본에는 'adaptive' 도 있으나 이 파이프라인은 'otsu' 만 씀


def segment(g, bbox, method='otsu'):
    """bbox 안쪽만 분할해서 이미지 전체 크기의 bool 마스크로 돌려준다."""
    H, W = g.shape
    x, y, w, h = [int(round(float(v))) for v in bbox]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    full = np.zeros((H, W), bool)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return full
    full[y0:y1, x0:x1] = SEGMENTERS[method](g[y0:y1, x0:x1])
    return full


# 아래 v4 코드가 'pp.preprocess', 'pp.segment' 로 부르므로 같은 이름으로 묶어 둠
pp = types.SimpleNamespace(preprocess=preprocess, segment=segment, largest_filled=largest_filled)

# [core] 전처리 v4 (전처리_v4_확정.ipynb 코드 셀 원문 그대로)
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d


def _base_spacing(d, min_sp):
    """줄 사이 간격들 -> 기본 간격, 맞는 비율. 줄이 몇 개 빠지면 간격이 2~4배가 되는 걸 감안함"""
    d = np.asarray(d, float)
    if len(d) < 3:
        return np.nan, 0.0
    cands = []
    for P in sorted({float(di / m) for di in d for m in (1, 2, 3, 4) if di / m >= min_sp}):
        q = d / P
        cands.append((float(((np.abs(q - np.round(q)) < 0.2) & (np.round(q) >= 1) & (np.round(q) <= 4)).mean()), P))
    if not cands:
        return np.nan, 0.0
    top = max(f for f, _ in cands)
    best = max((c for c in cands if c[0] >= top - 0.1), key=lambda c: c[1])   # 거의 같게 맞으면 큰 간격
    # (작은 간격은 가짜 봉우리 하나만 있어도 '다 맞는' 것처럼 보이기 쉬움)
    sp = best[1]
    if np.isfinite(sp):                                             # 맞는 간격들로 다시 계산 (오차 줄이기)
        q = np.round(d / sp)
        good = (np.abs(d / sp - q) < 0.2) & (q >= 1) & (q <= 4)
        sp = float(d[good].sum() / q[good].sum())
    return sp, best[0]


def _rot_frame(H, W, t):
    """원점 기준 회전 좌표 u = x cos + y sin, v = -x sin + y cos 의 범위와 warpAffine 행렬"""
    c, s = np.cos(t), np.sin(t)
    xs, ys = np.array([0, W, 0, W], float), np.array([0, 0, H, H], float)
    u, v = xs * c + ys * s, -xs * s + ys * c
    M = np.float32([[c, s, -u.min()], [-s, c, -v.min()]])
    return M, (int(np.ceil(u.max() - u.min())) + 1, int(np.ceil(v.max() - v.min())) + 1), u.min(), v.min()


def _profile(d, valid, t, min_cols):
    M, size, _, vmin = _rot_frame(*d.shape, t)
    dr = cv2.warpAffine(d, M, size, flags=cv2.INTER_LINEAR, borderValue=0)
    vr = cv2.warpAffine(valid.astype(np.uint8), M, size, flags=cv2.INTER_NEAREST, borderValue=0) > 0
    cnt = vr.sum(1)
    ok = cnt >= min_cols
    prof = np.zeros(size[1], np.float32)
    if ok.any():
        prof[ok] = np.nanmedian(np.where(vr[ok], dr[ok], np.nan), axis=1)   # 행마다 캐릭터 바깥 픽셀의 중앙값
    return prof, ok, vmin, cnt


def _detect_family(d, valid, min_sp, max_sp, angles=np.arange(-6, 6.01, 1.0), min_cov=0.6):
    """d: 작게 줄인 '주변보다 어두운 정도'. 한 방향(수평 기준) 줄을 찾음"""
    H, W = d.shape
    min_cols = max(15, int(0.06 * W))
    win = max(5, int(max_sp))

    def score(a):
        prof, ok, _, cnt = _profile(d, valid, np.radians(a), min_cols)
        x = prof - uniform_filter1d(prof, win)                     # 느린 밝기 변화 빼기
        if ok.sum() <= 4 * min_sp:
            return 0.0
        wt = cnt[ok].astype(float)                                  # 보이는 픽셀이 많은 행(캐릭터 위아래)을 더 믿음
        xm = x[ok] - np.average(x[ok], weights=wt)
        return float(np.sqrt(np.average(xm ** 2, weights=wt)))

    a0 = max(angles, key=score)                                     # 줄 방향과 맞을수록 봉우리가 뾰족함
    a0 = max(np.arange(a0 - 0.75, a0 + 0.76, 0.25), key=score)
    t = np.radians(a0)
    prof, ok, vmin, _ = _profile(d, valid, t, min_cols)
    x = np.where(ok, prof - uniform_filter1d(prof, win), 0)
    mad = 1.4826 * float(np.median(np.abs(x[ok] - np.median(x[ok])))) if ok.any() else 0
    pk, pr = find_peaks(x, prominence=max(1.0, 4 * mad), distance=max(2, int(0.6 * min_sp)))
    if len(pk) < 5:
        return None

    sp, fit = _base_spacing(np.diff(pk), min_sp)
    if not (fit >= 0.7 and min_sp <= sp <= max_sp):
        return None
    # 줄은 종이를 끊김 없이 가로지름 -> 봉우리 행 근처(±간격의 1/4, 휜 줄도 들어오게)에서 어두운 픽셀이 보이는 칸의 비율
    # 손글씨 줄, 낙서 줄은 단어 사이가 비어서 이 비율이 낮음
    M, size, _, _ = _rot_frame(*d.shape, t)
    dr = cv2.warpAffine(d, M, size, flags=cv2.INTER_LINEAR, borderValue=0)
    vr = cv2.warpAffine(valid.astype(np.uint8), M, size, flags=cv2.INTER_NEAREST, borderValue=0) > 0
    cov, hw = [], max(2, int(0.25 * sp))
    dv_ = d[valid]
    noise = 1.4826 * float(np.median(np.abs(dv_ - np.median(dv_)))) if dv_.size else 0.0   # 종이 결 정도
    for p_ in pk:
        a, b = max(0, p_ - hw), p_ + hw + 1
        cols = vr[a:b].any(0)
        if cols.sum() >= min_cols:
            hit = (dr[a:b] > max(0.5, 3 * noise, 0.3 * prof[p_])).any(0) & cols
            cov.append(hit.sum() / cols.sum())
    coverage = float(np.median(cov)) if cov else 0.0
    if coverage < min_cov:
        return None
    return dict(t=t, v=pk + vmin, sp=sp, strength=float(np.median(pr['prominences'])), fit=fit, coverage=coverage)


def _refine(fam, dL, bbox, thr, R, step):
    """줄을 실제 어두운 줄 위로 다시 맞춤 (bbox 바깥에서만 찾음). 휜 줄도 따라감"""
    if fam is None:
        return None
    c, sn = np.cos(fam['t']), np.sin(fam['t'])
    x, y, w, h = bbox
    p = 0.05 * max(w, h)
    bu = np.array([x, x + w, x, x + w]) * c + np.array([y, y, y + h, y + h]) * sn
    uu = np.arange(fam['u_lo'], fam['u_hi'], step, dtype=np.float32)
    dv = np.arange(-R, R + 1, dtype=np.float32)
    U = np.repeat(uu[:, None], len(dv), 1)
    rows = np.arange(len(uu))
    new, sup = [], []
    for k in fam['lines']:
        V = np.polyval(k, uu).astype(np.float32)[:, None] + dv[None, :]
        X, Y = U * c - V * sn, U * sn + V * c
        prof = cv2.remap(dL, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        prof[(X >= x - p) & (X <= x + w + p) & (Y >= y - p) & (Y <= y + h + p)] = 0
        j = prof.argmax(1)
        ok = prof[rows, j] > thr
        seen = (prof > 0).any(1)                                    # 사진 안이고 캐릭터 밖인 자리
        sup.append(float(ok[seen].mean()) if seen.sum() >= 5 else np.nan)   # 그중 실제 줄이 잡힌 비율
        u_, v_ = uu[ok], V[rows, j][ok]
        coef = None
        for _ in range(3):                                          # 튀는 점 빼고 다시 맞춤
            if len(u_) < 6:
                break
            both = (u_ < bu.min()).any() and (u_ > bu.max()).any()
            coef = np.polyfit(u_, v_, 2 if both and len(u_) >= 10 else 1)
            res = np.abs(np.polyval(coef, u_) - v_)
            keep = res <= max(2.0, 2.5 * float(np.median(res)))
            u_, v_ = u_[keep], v_[keep]
        if coef is not None:                                        # 원래 위치에서 너무 벗어나면(이웃 줄로 튐) 버림
            uc = float(bu.mean())
            if abs(np.polyval(coef, uc) - np.polyval(k, uc)) > 0.5 * fam['sp']:
                coef = None
        new.append(k if coef is None else np.pad(coef, (3 - len(coef), 0)))
    s_ = [v for v in sup[:fam['n']] if np.isfinite(v)]                 # 찾은 줄만 (간격으로 채운 줄 제외)
    return {**fam, 'lines': new, 'support': float(np.median(s_)) if s_ else 0.0}


def _render(fam, H, W, r):
    band = np.zeros((H, W), np.uint8)
    if fam is None:
        return band
    c, sn = np.cos(fam['t']), np.sin(fam['t'])
    uu = np.arange(fam['u_lo'], fam['u_hi'] + 2, 2.0)
    for k in fam['lines']:
        vv = np.polyval(k, uu)
        xy = np.stack([uu * c - vv * sn, uu * sn + vv * c], 1)
        cv2.polylines(band, [np.round(xy).astype(np.int32).reshape(-1, 1, 2)], False, 1, 2 * r + 1)
    return band


def darkness(img):
    """'주변보다 얼마나 어두운지' (gray 또는 Lab의 L)"""
    k = max(15, int(max(img.shape[:2]) / 60) | 1)
    return np.clip(cv2.medianBlur(img, k).astype(np.float32) - img.astype(np.float32), 0, None)


def ruled_info(gray, bbox):
    """줄 노트인지만 빠르게 봄 (지우지는 않음)"""
    fh, fv = find_ruled(darkness(gray), bbox)
    return dict(n_h=fh['n'] if fh else 0, n_v=fv['n'] if fv else 0,
                sp_h=round(fh['sp'], 1) if fh else np.nan, sp_v=round(fv['sp'], 1) if fv else np.nan,
                cov=round(max(f['coverage'] for f in (fh, fv) if f), 2) if (fh or fv) else np.nan)


def find_ruled(dL, bbox, work=600):
    """dL: 원본 크기의 '주변보다 어두운 정도'. 수평/수직 줄을 찾아 줄 목록(2차식 계수)으로 돌려줌 (없으면 None)"""
    H, W = dL.shape
    s = min(1.0, work / max(H, W))
    d = cv2.resize(dL, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else dL
    h, w = d.shape
    x, y, bw, bh = [v * s for v in bbox]
    p = 0.05 * max(bw, bh)
    valid = np.ones((h, w), bool)
    valid[max(0, int(y - p)):int(y + bh + p), max(0, int(x - p)):int(x + bw + p)] = False   # 캐릭터는 빼고 종이만
    e = max(2, int(0.02 * max(h, w)))
    valid[:e], valid[-e:], valid[:, :e], valid[:, -e:] = False, False, False, False      # 사진 가장자리 빼기
    min_sp, max_sp = max(3.0, max(h, w) / 120), max(h, w) / 8
    views = [(d, valid), (np.ascontiguousarray(d.T), np.ascontiguousarray(valid.T))]

    raw = [_detect_family(dd, vv, min_sp, max_sp) for dd, vv in views]

    fams = []
    for transpose, f in zip((False, True), raw):
        if f is None:
            fams.append(None)
            continue
        HH, WW = (W, H) if transpose else (H, W)                     # 원본 크기 기준
        bx, by, bww, bhh = (bbox[1], bbox[0], bbox[3], bbox[2]) if transpose else bbox
        t, sp = f['t'], f['sp'] / s
        c, sn = np.cos(t), np.sin(t)
        vs = sorted(f['v'] / s)
        filled = []
        for a, b in zip(vs[:-1], vs[1:]):                           # 그림에 가려 안 보인 줄 채우기
            q = (b - a) / sp
            k_ = int(round(q))
            if 2 <= k_ <= 12 and abs(q - k_) < 0.25:
                filled += [a + (b - a) * j / k_ for j in range(1, k_)]
        bv = -np.array([bx, bx + bww, bx, bx + bww]) * sn + np.array([by, by, by + bhh, by + bhh]) * c
        for j in range(1, 4):                                       # bbox가 줄 목록 밖으로 나가면 3줄까지 늘림
            if vs[0] - j * sp > bv.min() - sp:
                filled.append(vs[0] - j * sp)
            if vs[-1] + j * sp < bv.max() + sp:
                filled.append(vs[-1] + j * sp)
        cu = np.array([0, WW, 0, WW]) * c + np.array([0, 0, HH, HH]) * sn
        fams.append(dict(t=t, u_lo=float(cu.min()), u_hi=float(cu.max()), sp=sp,
                         lines=[np.array([0.0, 0.0, v]) for v in list(vs) + filled],
                         n=len(vs), n_fill=len(filled), strength=f['strength'], fit=f['fit'],
                         coverage=f['coverage']))
    return fams[0], fams[1]


def remove_lines_core(bgr, bbox, k_mad=3.0, min_contrast=2.5, dry=False):
    """원본 컬러에서 공책 줄·모눈을 찾아 지움. 반환: (결과 bgr, info, 줄 띠, 지운 픽셀)
    dry=True면 지울 픽셀까지만 정하고 inpaint는 안 함 (결과 bgr 자리에 None)"""
    H, W = bgr.shape[:2]
    side = max(H, W)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    k = max(15, int(side / 60) | 1)
    bg = np.stack([cv2.medianBlur(lab[..., i], k) for i in range(3)], -1).astype(np.float32)
    lf = lab.astype(np.float32)
    dL = np.clip(bg[..., 0] - lf[..., 0], 0, None)                 # 주변보다 얼마나 어두운지
    dab = np.hypot(lf[..., 1] - bg[..., 1], lf[..., 2] - bg[..., 2])   # 주변과 색이 얼마나 다른지

    # ---- 1) 줄 찾기 (캐릭터 바깥 종이에서)
    fh, fv = find_ruled(dL, bbox)
    info = dict(n_h=fh['n'] if fh else 0, fill_h=fh['n_fill'] if fh else 0,
                n_v=fv['n'] if fv else 0, fill_v=fv['n_fill'] if fv else 0,
                sp_h=round(fh['sp'], 1) if fh else np.nan, sp_v=round(fv['sp'], 1) if fv else np.nan,
                cov=round(max(f['coverage'] for f in (fh, fv) if f), 2) if (fh or fv) else np.nan)
    none = np.zeros((H, W), bool)
    if fh is None and fv is None:
        return bgr.copy(), {**info, 'applied': False, 'why': '규칙적인 줄 없음'}, none, none

    x, y, w, h = bbox

    def box(m):
        p = m * max(w, h)
        out = np.zeros((H, W), bool)
        out[max(0, int(y - p)):int(y + h + p), max(0, int(x - p)):int(x + w + p)] = True
        return out

    far = ~box(0.05)
    r0 = max(3, int(side / 600) + 2)                                # 찾을 때 줄인 크기만큼의 위치 오차
    band0 = (_render(fh, H, W, r0) | np.ascontiguousarray(_render(fv, W, H, r0).T)) > 0
    cand = band0 & far & (dL > 3)
    if cand.sum() < 30:
        return bgr.copy(), {**info, 'applied': False, 'why': '바깥 줄 픽셀 부족'}, band0, none
    core = max(4.0, 0.5 * float(np.percentile(dL[cand], 95)))      # 줄 한가운데 진하기의 절반

    # ---- 2) 줄 위치를 실제 어두운 픽셀 위로 맞춤 (넓게 한 번, 좁게 한 번)
    step = max(6.0, side / 200)
    dT = np.ascontiguousarray(dL.T)
    r = max(3, int(1.2 * side / 800) + 2)
    for wide in (True, False):
        R = lambda f: int(max(3, 0.45 * f['sp'] if wide else 2 * r)) if f else 0
        fh = _refine(fh, dL, bbox, core, R(fh), step)
        fv = _refine(fv, dT, (y, x, h, w), core, R(fv), step)

    def bands(f, transpose, shift=0.0):
        if f is None:
            return np.zeros((H, W), bool)
        if shift:
            f = {**f, 'lines': [k + np.array([0.0, 0.0, shift]) for k in f['lines']]}
        b = _render(f, W, H, r).T if transpose else _render(f, H, W, r)
        return np.ascontiguousarray(b) > 0

    bh_, bv_ = bands(fh, False), bands(fv, True)

    # ---- 3) 가짜 줄 거르기: 캐릭터 바깥에서 '줄 위'가 '줄 사이(간격 절반만큼 옮긴 자리)'보다 min_contrast배 이상 어두워야 함
    gate, ok_ = {}, {}
    for name, f, b, other, tr in (('h', fh, bh_, bv_, False), ('v', fv, bv_, bh_, True)):
        if f is None:
            continue
        mid = bands(f, tr, 0.5 * f['sp'])
        on_, off_ = b & far & ~other, mid & far & ~other & ~b
        on = float(np.percentile(dL[on_], 90)) if on_.sum() > 30 else 0.0
        off = float(np.percentile(dL[off_], 90)) if off_.sum() > 30 else 0.0
        gate[name] = (round(on, 1), round(off, 1), round(f.get('support', 0.0), 2))
        ok_[name] = on >= min_contrast * off and on - off >= 2.0
    for name in ok_:
        if not ok_[name]:
            if name == 'h':
                fh, bh_ = None, np.zeros((H, W), bool)
            else:
                fv, bv_ = None, np.zeros((H, W), bool)
    info.update(band_r=r, on_off_h=gate.get('h'), on_off_v=gate.get('v'),
                n_h=info['n_h'] if fh else 0, n_v=info['n_v'] if fv else 0)
    band = bh_ | bv_
    if not band.any():
        return bgr.copy(), {**info, 'applied': False, 'why': '줄 위/사이 대비 부족 (가짜 줄)'}, band, none

    # ---- 4) 이 사진의 줄 기준 (캐릭터에서 떨어진 순수한 줄 픽셀의 진하기·색 차이)
    ref_ = band & far & (dL > core)
    if ref_.sum() < 30:
        return bgr.copy(), {**info, 'applied': False, 'why': '바깥 줄 픽셀 부족'}, band, none
    rL, ra = dL[ref_], dab[ref_]
    mL, mA = float(np.median(rL)), float(np.median(ra))
    sL = 1.4826 * float(np.median(np.abs(rL - mL)))
    sA = 1.4826 * float(np.median(np.abs(ra - mA)))
    hi_L, hi_A, lo_L = mL + max(12, k_mad * sL), mA + max(8, k_mad * sA), max(4, 0.4 * mL)

    # ---- 5) 그림 선 지키기: 줄은 얇아서 띠 바로 바깥(줄과 수직 방향)은 빈 종이.
    #         띠 바로 바깥에도 어두운 게 이어지면 줄을 가로지르는 그림 선 -> 남김
    def crossing(f, b, other, transpose):
        if f is None:
            return np.zeros((H, W), bool)
        t = f['t']
        nx, ny = (np.cos(t), -np.sin(t)) if transpose else (-np.sin(t), np.cos(t))   # 줄에 수직인 방향
        src = np.where(other, 0, dL).astype(np.float32)             # 다른 방향 줄(모눈)은 그림 선으로 안 봄

        def dark_at(o):
            M = np.float32([[1, 0, o * nx], [0, 1, o * ny]])
            return cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
        o1, o2 = r + 2, r + 2 + max(2, r // 2)
        side_ = lambda sgn: np.minimum(dark_at(sgn * o1), dark_at(sgn * o2)) > lo_L   # 두 거리 모두 어두워야
        return b & (side_(1) | side_(-1))

    ch, cv_ = crossing(fh, bh_, bv_, False), crossing(fv, bv_, bh_, True)
    ph = ch | (dL > hi_L) | (dab > hi_A)                            # 남길 것: 가로지르는 선, 줄보다 진한 펜, 줄과 색이 다른 펜
    pv = cv_ | (dL > hi_L) | (dab > hi_A)
    # 교차점(가로·세로 줄이 겹친 곳)은 줄 두 개만큼 진하므로, 그보다 더 진하거나 색이 다를 때만 그림으로 봄
    hi_x = hi_L + mL
    px = (ch & cv_) | (dL > hi_x) | (dab > hi_A)
    protect = (bh_ & ~bv_ & ph) | (bv_ & ~bh_ & pv) | (bh_ & bv_ & px)

    # ---- 6) 지울 픽셀: bbox(+3%) 안 줄 띠에서 지킬 것 빼고, 줄 가장자리 번짐까지
    reg = box(0.03)
    rm = band & (dL > lo_L) & reg & ~protect
    rm = (cv2.dilate(rm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & band & reg & ~protect
    out = None if dry else (cv2.inpaint(bgr, rm.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA) if rm.any() else bgr.copy())
    kept = band & reg & protect & (dL > lo_L)
    info.update(applied=True, why='', line_dark=round(mL, 1), line_dab=round(mA, 1), hi_L=round(hi_L, 1),
                hi_ab=round(hi_A, 1), removed_px=int(rm.sum()), kept_px=int(kept.sum()))
    return out, info, band, rm


# ---------------------------------------------------------------- 최종 설정
V4_PARAMS = dict(k_mad=3.0, min_contrast=2.5)
OUT_MIN = 0.02      # 지운 픽셀 중 bbox 바깥 비율이 이보다 작으면 '캐릭터 안만 지운 가짜 줄'로 보고 건너뜀 (13329, 20649)
AREA_MIN = 0.70     # 안전장치: 지운 뒤 캐릭터 넓이 비율
THICK_MAX = 0.40    # 안전장치: 사라진 픽셀 중 두꺼운 덩어리 비율


def remove_lines(bgr, bbox, dry=False, **kw):
    """원본 컬러 -> (줄 지운 컬러, info, 줄 띠, 지운 픽셀). 줄이 없거나 확신이 없으면 원본 그대로(applied=False)"""
    p = {**V4_PARAMS, **kw}
    out, info, band, rm = remove_lines_core(bgr, bbox, dry=dry, **p)
    if info.get('applied') and rm.any():
        x, y, w, h = [int(round(v)) for v in bbox]
        inside = np.zeros(rm.shape, bool)
        inside[max(0, y):y + h, max(0, x):x + w] = True
        of = float((rm & ~inside).sum() / rm.sum())
        info['out_frac'] = round(of, 3)
        if of < OUT_MIN:
            none = np.zeros(rm.shape, bool)
            return (None if dry else bgr.copy()), {**info, 'applied': False, 'why': 'bbox 바깥에서 지운 줄 없음 (캐릭터 안만 지움)'}, band, none
    return out, info, band, rm


def thick_frac(m4, lost):
    """사라진 픽셀(lost) 중 '선 굵기 2배보다 넓은 덩어리'에 속한 비율, 선 굵기 w"""
    d4 = cv2.distanceTransform(m4.astype(np.uint8), cv2.DIST_L2, 5)
    sk = d4[(d4 > 0) & (d4 >= cv2.dilate(d4, np.ones((3, 3), np.uint8)))]
    w = float(np.median(sk)) * 2 if sk.size else 10.0
    dl = cv2.distanceTransform(lost.astype(np.uint8), cv2.DIST_L2, 5)
    core = dl > w
    big = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * w) | 1,) * 2)) > 0
    return float((lost & big).sum() / max(1, lost.sum())), w


def preprocess_v4(bgr, bbox, margin=0.10, line_params=None, gray=None):
    """원본 컬러 -> (전처리 gray, 줄 지운 컬러, 줄 지우기 info)
    gray: v3_thick에 넣던 회색 사진(cv2.imread(..., IMREAD_GRAYSCALE)). 주면 지운 픽셀만 바꿔서
          줄을 안 지운 사진은 v3_thick과 완전히 같은 결과가 나옴 (컬러->회색 변환 차이로 점수가 흔들리는 걸 막음)
    info['state']: 'skip'(줄 없음/확신 없음) | 'applied'(지움) | 'reverted'(지웠다가 안전장치가 되돌림)
    안전장치: 지운 뒤 캐릭터 넓이가 AREA_MIN 미만이고, 사라진 부분이 두꺼운 덩어리(THICK_MAX 초과)면
              그림 윤곽이 끊겨 몸통 채우기가 빠진 것이라 v3_thick 결과로 되돌림"""
    clean, info, _, rm = remove_lines(bgr, bbox, **(line_params or {}))
    g0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if gray is None else gray
    p3 = pp.preprocess(g0, bbox, mode='v3_thick', margin=margin)
    if not (info.get('applied') and rm.any()):
        return p3, clean, {**info, 'applied': False, 'state': 'skip'}
    g = g0.copy()
    g[rm] = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)[rm]            # inpaint는 지운 픽셀만 바꿈
    p4 = pp.preprocess(g, bbox, mode='v3_thick', margin=margin)
    m3 = pp.segment(p3, bbox, 'otsu')
    m4 = pp.segment(p4, bbox, 'otsu')
    ratio = float(m4.sum() / max(1, m3.sum()))
    info.update(area_ratio=round(ratio, 3))
    if ratio < AREA_MIN:
        tf, _ = thick_frac(m4, m3 & ~m4)
        info.update(thick=round(tf, 3))
        if tf > THICK_MAX:
            return p3, bgr.copy(), {**info, 'applied': False, 'state': 'reverted',
                                    'why': '안전장치: 그림 윤곽이 끊겨 캐릭터가 빠짐'}
    return p4, clean, {**info, 'state': 'applied'}

# [core] 최종 분할 J — 검증된 구현과 같은 연산
K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))   # 3x3 타원 (윤곽 연결 Dilation / Erosion)
K5 = np.ones((5, 5), np.uint8)                               # 5x5 사각 (Otsu 뒤 이진 Thickening)
TOPHAT_MARGIN = 0.10                                         # v3 / v3_thick 확정값 (preprocess margin)


def bbox_crop(gray, bbox):
    """bbox [x, y, w, h] → 분할에 쓰는 crop 범위 (x0, y0, x1, y1). 팀원 pp.segment 와 같은 반올림."""
    x, y, w, h = [int(round(float(v))) for v in bbox]
    H, W = gray.shape
    return max(0, x), max(0, y), min(W, x + w), min(H, y + h)


def otsu_ink(gray, bbox):
    """잉크 정제된 gray (흰 바탕·검은 선) → bbox crop 안의 Otsu 잉크 (True = 잉크)."""
    x0, y0, x1, y1 = bbox_crop(gray, bbox)
    _, b = cv2.threshold(gray[y0:y1, x0:x1], 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return b > 0, (x0, y0, x1, y1)


def thicken5(ink):
    """5x5 이진 Thickening. crop 밖은 0 (crop 가장자리에서 선이 바깥으로 새지 않음)."""
    return cv2.dilate(np.pad(ink.astype(np.uint8), 4), K5)[4:-4, 4:-4] > 0


def dilate3(mask):
    """3x3 타원 Dilation (crop 밖 0 패딩)."""
    padded = np.pad(mask.astype(np.uint8), 2)
    out = cv2.morphologyEx(padded, cv2.MORPH_DILATE, K3, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return out[2:-2, 2:-2] > 0


def erode3(mask):
    """3x3 타원 Erosion. crop 가장자리는 복제 패딩 → bbox 경계에서 마스크가 인위적으로 깎이지 않음."""
    return cv2.erode(mask.astype(np.uint8), K3, iterations=1, borderType=cv2.BORDER_REPLICATE) > 0


def ink_inputs(bgr, bbox, gray, v4_state):
    """v4 의 줄 지우기 결정을 그대로 따른 두 입력 (Gray, Channel Min).
    applied 면 v4 와 같은 remove_lines 결과(줄 지운 컬러·지운 픽셀)를 쓰고, skip / reverted 면 원본을 쓴다."""
    if v4_state == 'applied':
        clean, _, _, rm = remove_lines(bgr, bbox)
        g_in = gray.copy(); g_in[rm] = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)[rm]
        color = clean
    else:
        g_in, color = gray, bgr
    return g_in, np.ascontiguousarray(np.min(color, axis=2))

# [core] ⑤ 통합 실행 함수 — 이 함수만 호출하면 됨
def segment_character(bgr, bbox, gray=None, return_details=False):
    """원본 컬러 이미지 + 캐릭터 bbox → 원본과 같은 크기의 캐릭터 마스크.

    입력
      bgr  : np.uint8 (H, W, 3), **BGR 순서** (cv2.imread 결과). RGB 이미지라면 cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) 로 바꿔서 넣기
      bbox : [x, y, w, h] — 같은 이미지의 픽셀 좌표, 왼쪽 위 원점 (COCO 형식, 소수 가능)
      gray : (선택) cv2.imread(path, cv2.IMREAD_GRAYSCALE). 평가는 이 방식으로 했음 → 파일이 있으면 segment_character_from_file 권장.
             없으면 cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) 를 씀 (몇몇 픽셀 값이 달라 결과가 아주 조금 다를 수 있음)
    출력
      mask : np.uint8 (H, W), 캐릭터 255 / 배경 0. 원본 bgr 과 픽셀 좌표가 그대로 대응 (crop·리사이즈 없음)
      details (return_details=True): 중간 결과 dict
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError('bgr 은 (H, W, 3) uint8 BGR 이미지여야 함')
    bbox = [float(v) for v in bbox]
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if gray is None else gray
    # ③-1 전처리 v4 (줄 지우기 + 안전장치). v4 gray 는 줄 지우기 결정(state) 과 시각화에 사용
    v4_gray, clean, info = preprocess_v4(bgr, bbox, gray=g)
    # ④-1 같은 결정으로 Gray / Channel Min 입력 → tophat2 + bbox gate (preprocess 'v3' = v3_thick 에서 erode5 를 뺀 경로)
    g_in, g_min = ink_inputs(bgr, bbox, g, info['state'])
    ink_gray_img = pp.preprocess(g_in, bbox, mode='v3', margin=TOPHAT_MARGIN)
    ink_min_img = pp.preprocess(g_min, bbox, mode='v3', margin=TOPHAT_MARGIN)
    # ④-2 각각 Otsu → 합집합
    ink_g, box = otsu_ink(ink_gray_img, bbox)
    ink_m, _ = otsu_ink(ink_min_img, bbox)
    ink = ink_g | ink_m
    # ④-3 5x5 이진 Thickening → 3x3 Dilation → 가장 큰 덩어리 채우기 → 3x3 Erosion
    thick = thicken5(ink)
    connected = dilate3(thick)
    filled = pp.largest_filled(connected)
    final = erode3(filled)
    mask = np.zeros(g.shape, np.uint8)
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = final.astype(np.uint8) * 255
    if not return_details:
        return mask
    return mask, {'v4_state': info['state'], 'v4_gray': v4_gray, 'clean': clean, 'ink_gray_img': ink_gray_img, 'ink_min_img': ink_min_img,
                  'ink_gray': ink_g, 'ink_min': ink_m, 'ink_union': ink, 'thick': thick, 'filled': filled, 'box': box}


def segment_character_from_file(path, bbox, return_details=False):
    """이미지 파일 경로 + bbox → (원본 BGR, 마스크[, details]). 평가 때와 같은 방식으로 컬러·회색을 읽음."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    out = segment_character(bgr, bbox, gray=gray, return_details=return_details)
    return (bgr, *out) if return_details else (bgr, out)


def cutout_rgba(bgr, mask):
    """배경을 투명하게 뺀 캐릭터 이미지 (RGBA, 원본과 같은 크기). 애니메이션 텍스처용."""
    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
    rgba[..., 3] = mask
    return rgba
