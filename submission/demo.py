"""손그림 한 장 → 3D 종이 팝업 애니메이션 (명령 한 줄 데모, 서버 없이).

  python demo.py                                    # 예시 2장 × 움직임 3개 → results/
  python demo.py my_drawing.png                     # 내 그림 (상자 = 그림 전체에서 가장자리 4% 를 뺀 것)
  python demo.py my_drawing.png --bbox 40 20 300 460 --motions dance,wave,turn
  python demo.py my_drawing.png --joints my_joints.json   # 관절을 직접 줄 때 ({이름: [x, y]}, 원본 좌표)
  python demo.py --joints examples/joints.json           # 예시 2장을 손으로 찍은 관절로

결과 results/{이름}/ : {움직임}.gif (흰 배경) · {움직임}.webp (투명) · process.png · joints.png · mask.png · joints.json
처리 순서는 웹 앱(app.py)과 같음: 긴 변 512px → 분할 J → 마스크 채우기 → 관절 자동 추정 → 3D 카드 + 팔다리 애니메이션.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

import joint_from_mask as jfm
import popup_anim as pa
import seg_j
from app import DEFAULT, MAX_SIDE, WEB_H, imread, imwrite, save_webp

HERE = Path(__file__).parent


def make(img_path, out_dir, bbox=None, motions=('dance', 'jumpjack', 'wave'), joints=None, log=print):
    """그림 한 장을 처리해 out_dir 에 저장. bbox·joints 는 원본 좌표."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    bgr = imread(img_path)
    H0, W0 = bgr.shape[:2]
    scale = min(1.0, MAX_SIDE / max(H0, W0))           # 분할 J 를 맞춘 크기 (긴 변 512 이하)
    if scale < 1:
        bgr = cv2.resize(bgr, (round(W0 * scale), round(H0 * scale)), interpolation=cv2.INTER_AREA)
    H, W = bgr.shape[:2]
    if bbox:
        x, y, w, h = (v * scale for v in bbox)
        x, y = max(0.0, x), max(0.0, y)
        w, h = min(w, W - x), min(h, H - y)
    else:
        i = DEFAULT['inset']
        x, y, w, h = W * i, H * i, W * (1 - 2 * i), H * (1 - 2 * i)
    imwrite(out_dir / 'original.png', bgr)

    log('  1/4 캐릭터 오려내기 (분할 J)')
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask, d = seg_j.segment_character(bgr, [x, y, w, h], gray=gray, return_details=True)
    mask = jfm.fill_mask(mask)                         # 선 그림이면 윤곽선 안쪽까지 채움
    if (mask > 127).sum() < 0.002 * H * W:
        raise ValueError('캐릭터를 찾지 못했어요. --bbox 로 캐릭터 둘레 상자를 주세요')
    imwrite(out_dir / 'mask.png', mask)

    log('  2/4 관절 찾기' + (' (주어진 관절 사용)' if joints else ' (자동 추정)'))
    J, det = jfm.estimate_joints(mask, return_details=True, prior=DEFAULT['joint_prior'])
    if joints:
        J = {k: [v[0] * scale, v[1] * scale] for k, v in joints.items()}
        J.setdefault('hip', J['root'])
    J['head'] = J.get('head') or jfm.head_point(mask, J)
    json.dump({'joints': J, 'source': 'given' if joints else 'auto', 'flags': [] if joints else det['flags'],
               'scale_to_original': 1 / scale},
              open(out_dir / 'joints.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    imwrite(out_dir / 'joints.png', jfm.overlay(bgr, mask, J, det))

    tex = pa.texture_for(bgr, d)                       # 공책 줄을 지운 그림이 있으면 그것을 카드 앞면으로
    for k, mo in enumerate(motions):
        log(f'  3/4 애니메이션: {mo} ({k + 1}/{len(motions)})')
        frames, card = pa.animate(bgr, mask, mo, tex_bgr=tex, joints=J)
        s = WEB_H / frames[0].shape[0]                 # GIF 도 웹용과 같은 세로 360px (원래 크기면 한 개 10MB)
        small = [cv2.resize(f, (round(f.shape[1] * s), WEB_H), interpolation=cv2.INTER_AREA) for f in frames] if s < 1 else frames
        pa.save_gif(small, out_dir / f'{mo}.gif')
        save_webp(frames, out_dir / f'{mo}.webp')
        if k == 0:
            imwrite(out_dir / 'process.png', pa.process_panel(bgr, mask, card, frames[int(len(frames) * 0.45)]))
    log(f'  4/4 저장 완료: {out_dir}  ({time.time() - t0:.0f}초)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('image', nargs='?', help='그림 파일. 안 주면 examples/ 의 예시 2장')
    ap.add_argument('--bbox', nargs=4, type=float, metavar=('X', 'Y', 'W', 'H'), help='캐릭터 둘레 상자 (원본 픽셀)')
    ap.add_argument('--motions', default='dance,jumpjack,wave', help=f'쉼표로. 가능: {",".join(pa.MOTIONS)}')
    ap.add_argument('--joints', help='관절 JSON {이름: [x, y]} (원본 좌표). 안 주면 자동 추정')
    ap.add_argument('--out', default=str(HERE / 'results'))
    a = ap.parse_args()
    motions = [m for m in a.motions.split(',') if m in pa.MOTIONS]
    if not motions:
        ap.error(f'움직임 이름이 틀렸어요. 가능: {",".join(pa.MOTIONS)}')
    if a.image:
        jobs = [(Path(a.image), a.bbox)]
    else:
        ex = json.load(open(HERE / 'examples' / 'examples.json', encoding='utf-8'))
        jobs = [(HERE / 'examples' / e['file'], e['bbox_xywh']) for e in ex]
    given = json.load(open(a.joints, encoding='utf-8')) if a.joints else None
    for img, bbox in jobs:
        joints = given
        if isinstance(given, dict) and 'root' not in given:   # {그림 이름: {관절: [x, y]}} 형식이면 이 그림 것만
            joints = given.get(img.stem) or given.get(img.name)
            if joints is None:
                print(f'{img.name}: --joints 파일에 이 그림이 없어 자동 추정')
        print(f'{img.name}')
        make(img, Path(a.out) / img.stem, bbox, motions, joints)


if __name__ == '__main__':
    main()
