"""그림 → 팝업 애니메이션 로컬 앱.

  python app.py                 # http://127.0.0.1:8000 을 브라우저로 열기
  python app.py --port 8001 --motions dance,wave

두 가지 방법 모두 같은 흐름으로 처리됨:
  1. 웹페이지에 이미지를 올림 → input/ 에 원본 저장 (+ 상자·움직임 설정 input/{이름}.json)
  2. input/ 폴더에 이미지를 직접 넣음 (상자는 그림 전체에서 가장자리 4% 를 뺀 것, 움직임은 기본값)
→ 감시 스레드가 input/ 의 새 이미지를 찾아 차례로 처리
→ output/{이름}/ 에 저장: {움직임}.webp (투명, 웹용) · {움직임}.gif (흰 배경) · mask.png · joints.json · joints.png · process.png · status.json

처리: 긴 변 512px 로 줄임 → 분할 J (상자 안) → 마스크에서 관절 자동 추정 → 3D 팝업 카드 + 팔다리 애니메이션.
이 PC 에서만 열리게 127.0.0.1 에만 붙음.
"""
from __future__ import annotations

import argparse
import io
import json
import queue
import re
import shutil
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np
from PIL import Image

import joint_from_mask as jfm
import popup_anim as pa
import seg_j

ROOT = Path(__file__).parent
IN_DIR = ROOT / 'input'
OUT_DIR = ROOT / 'output'
PAGE = ROOT / 'app' / 'index.html'
IMG_EXT = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
MAX_SIDE = 512            # 분할 J 를 맞춘 데이터셋 크기 (긴 변 512 이하)
MAX_UPLOAD = 25 * 1024 * 1024
WEB_H = 360               # 웹용 WebP 세로
MAX_PIXELS = 40_000_000   # 압축 폭탄 막기 (디코딩 전에 크기 확인)
DEFAULT = {'motions': ['dance', 'jumpjack', 'wave'], 'joint_prior': 0.5, 'inset': 0.04}

jobs: queue.Queue = queue.Queue()
queued: set = set()
current = None            # 지금 만드는 중인 이름 (지우기 막을 때 씀)
lock = threading.Lock()


# ---------------------------------------------------------------- 파일 도우미 (한글 경로도 읽고 쓰게)

def imread(path):
    data = np.fromfile(str(path), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('이미지를 읽을 수 없어요')
    return img


def imwrite(path, img):
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if not ok:
        raise ValueError(f'저장 실패: {path}')
    buf.tofile(str(path))


def safe_stem(name):
    stem = Path(name).stem
    stem = re.sub(r'[^\w가-힣-]+', '_', stem, flags=re.UNICODE).strip('_') or 'drawing'
    return stem[:60]


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except Exception:
        return default


def write_json(path, obj):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding='utf-8')
    tmp.replace(path)


def set_status(stem, **kw):
    d = OUT_DIR / stem
    d.mkdir(parents=True, exist_ok=True)
    st = read_json(d / 'status.json', {}) or {}
    st.update(kw, updated=time.time())
    write_json(d / 'status.json', st)
    return st


def input_files():
    return sorted(p for p in IN_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)


def remove_job(stem):
    for p in IN_DIR.iterdir():                          # 원본 이미지 + 설정 json
        if p.is_file() and p.stem == stem:
            p.unlink(missing_ok=True)
    shutil.rmtree(OUT_DIR / stem, ignore_errors=True)


def src_mtime(p):
    """이미지와 설정 파일 중 더 최근에 바뀐 시각 (설정만 바꿔도 다시 만들도록)."""
    m = p.stat().st_mtime
    side = p.with_suffix('.json')
    return max(m, side.stat().st_mtime) if side.exists() else m


def settings_for(img_path):
    s = dict(DEFAULT)
    s.update(read_json(img_path.with_suffix('.json'), {}) or {})
    s['motions'] = [m for m in s.get('motions', []) if m in pa.MOTIONS] or DEFAULT['motions']
    return s


def parse_joints(obj):
    """{이름: [x, y]} 검사 → 16관절 dict (hip 은 root 와 같게) 또는 None."""
    if not isinstance(obj, dict):
        return None
    out = {}
    for k in jfm.JOINTS:
        v = obj.get('root' if k == 'hip' else k)
        if not (isinstance(v, (list, tuple)) and len(v) == 2):
            return None
        try:
            x, y = float(v[0]), float(v[1])
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(x) and np.isfinite(y)):
            return None
        out[k] = [x, y]
    v = obj.get('head')                                 # 머리 가운데 (선택): 머리를 어느 쪽으로 돌릴지
    if isinstance(v, (list, tuple)) and len(v) == 2:
        try:
            x, y = float(v[0]), float(v[1])
            if np.isfinite(x) and np.isfinite(y):
                out['head'] = [x, y]
        except (TypeError, ValueError):
            pass
    return out


def manual_joints(s, scale, W, H):
    """설정 파일의 손으로 고친 관절 (원본 좌표) → 작업 이미지 좌표, 그림 안으로 자름."""
    J = parse_joints(s.get('joints'))
    if J is None:
        return None
    return {k: [round(min(max(x * scale, 0.0), W - 1.0), 1), round(min(max(y * scale, 0.0), H - 1.0), 1)]
            for k, (x, y) in J.items()}


# ---------------------------------------------------------------- 처리

def save_webp(frames_bgra, path, fps=30):
    ims = []
    for f in frames_bgra:
        im = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGRA2RGBA))
        s = WEB_H / im.height
        ims.append(im.resize((max(1, round(im.width * s)), WEB_H), Image.LANCZOS))
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=round(1000 / fps), loop=0, quality=75, method=4)


def process(img_path: Path):
    stem = img_path.stem
    out = OUT_DIR / stem
    out.mkdir(parents=True, exist_ok=True)
    s = settings_for(img_path)
    motions = s['motions']
    t0 = time.time()
    set_status(stem, state='processing', step='이미지 읽는 중', done=[], motions=motions, error=None,
               input=img_path.name, input_mtime=src_mtime(img_path), started=t0)
    bgr = imread(img_path)
    H0, W0 = bgr.shape[:2]
    scale = min(1.0, MAX_SIDE / max(H0, W0))
    if scale < 1:
        bgr = cv2.resize(bgr, (round(W0 * scale), round(H0 * scale)), interpolation=cv2.INTER_AREA)
    H, W = bgr.shape[:2]
    if s.get('bbox'):                                   # 웹에서 그린 상자 (원본 좌표)
        x, y, w, h = (float(v) * scale for v in s['bbox'])
        x, y = max(0.0, x), max(0.0, y)
        w, h = min(w, W - x), min(h, H - y)
    else:                                               # 폴더에 넣은 경우: 가장자리만 조금 뺀 전체
        i = s['inset']
        x, y, w, h = W * i, H * i, W * (1 - 2 * i), H * (1 - 2 * i)
    if w < 16 or h < 16:
        raise ValueError('상자가 너무 작아요')
    imwrite(out / 'original.png', bgr)

    set_status(stem, step='캐릭터 오려내는 중 (분할 J)')
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask, d = seg_j.segment_character(bgr, [x, y, w, h], gray=gray, return_details=True)
    mask = jfm.fill_mask(mask)          # 선 그림에서 윤곽선만 잡혔으면 속까지 채움 (카드가 테두리만 남지 않게)
    area = int((mask > 127).sum())
    if area < 0.002 * H * W:
        raise ValueError('캐릭터를 찾지 못했어요. 웹페이지에서 캐릭터 둘레에 상자를 그려 다시 해 보세요')
    imwrite(out / 'mask.png', mask)

    set_status(stem, step='관절 찾는 중')
    joints, det = jfm.estimate_joints(mask, return_details=True, prior=float(s['joint_prior']))
    auto = {k: v for k, v in joints.items() if k in jfm.JOINTS}
    auto['head'] = jfm.head_point(mask, auto)           # 머리 가운데 (자동은 가슴 → 목 방향, 리그와 같은 방식)
    joints['head'] = auto['head']
    manual = manual_joints(s, scale, W, H)
    if manual:                                          # 웹에서 손으로 고친 관절: 자동 추정 대신 그대로 씀, 고정된 팔다리 없음
        joints = manual
        joints.setdefault('head', jfm.head_point(mask, joints))
    set_status(stem, manual=bool(manual))
    write_json(out / 'joints.json', {'joints': joints, 'auto': auto, 'source': 'manual' if manual else 'auto',
                                     'flags': [] if manual else det['flags'], 'scale_to_original': 1 / scale,
                                     'bbox': [x / scale, y / scale, w / scale, h / scale]})
    imwrite(out / 'joints.png', jfm.overlay(bgr, mask, joints, det))

    tex = pa.texture_for(bgr, d)
    done = []
    for k, mo in enumerate(motions):
        set_status(stem, step=f'애니메이션 만드는 중: {mo} ({k + 1}/{len(motions)})')
        frames, card = pa.animate(bgr, mask, mo, tex_bgr=tex, joints=joints)
        save_webp(frames, out / f'{mo}.webp')
        pa.save_gif(frames, out / f'{mo}.gif')
        if k == 0:
            imwrite(out / 'process.png', pa.process_panel(bgr, mask, card, frames[int(len(frames) * 0.45)]))
        done.append(mo)
        set_status(stem, done=list(done))
    set_status(stem, state='done', step='완료', seconds=round(time.time() - t0, 1))


def worker():
    global current
    while True:
        p = jobs.get()
        with lock:
            gone = not p.exists()                       # 기다리는 동안 지운 것
            current = None if gone else p.stem
        try:
            if gone:
                shutil.rmtree(OUT_DIR / p.stem, ignore_errors=True)
            else:
                process(p)
        except Exception as e:
            if p.exists():
                set_status(p.stem, state='error', step='오류', error=str(e))
                traceback.print_exc()
            else:                                       # 처리 중에 지워졌으면 남은 결과 폴더도 치움
                shutil.rmtree(OUT_DIR / p.stem, ignore_errors=True)
        finally:
            with lock:
                queued.discard(p.stem)
                current = None
            jobs.task_done()


def watcher(interval=2.0):
    """input/ 을 주기적으로 훑어 새 이미지(또는 바뀐 이미지)를 대기열에 넣음."""
    seen_size = {}
    while True:
        try:
            for p in input_files():
                st = read_json(OUT_DIR / p.stem / 'status.json', None)
                mtime = src_mtime(p)
                fresh = st is None or (st.get('state') in ('done', 'error') and st.get('input_mtime', 0) < mtime - 1e-6)
                if not fresh:
                    continue
                size = p.stat().st_size                 # 복사 중인 파일은 크기가 바뀌므로 한 번 더 기다림
                if seen_size.get(p.name) != size:
                    seen_size[p.name] = size
                    continue
                with lock:
                    if p.stem in queued:
                        continue
                    queued.add(p.stem)
                set_status(p.stem, state='queued', step='대기 중', input=p.name, input_mtime=mtime, error=None,
                           done=[], motions=settings_for(p)['motions'])
                jobs.put(p)
        except Exception:
            traceback.print_exc()
        time.sleep(interval)


# ---------------------------------------------------------------- 웹

def job_list():
    items = []
    for d in OUT_DIR.iterdir():
        st = read_json(d / 'status.json') if d.is_dir() else None
        if st:
            st['stem'] = d.name
            items.append(st)
    names = {i['stem'] for i in items}
    for p in input_files():                             # 아직 감시 스레드가 못 본 파일
        if p.stem not in names:
            items.append({'stem': p.stem, 'state': 'queued', 'step': '대기 중', 'input': p.name, 'updated': p.stat().st_mtime,
                          'done': [], 'motions': settings_for(p)['motions']})
    items.sort(key=lambda i: i.get('updated', 0), reverse=True)
    return items


TYPES = {'.html': 'text/html; charset=utf-8', '.json': 'application/json; charset=utf-8', '.png': 'image/png',
         '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.gif': 'image/gif', '.bmp': 'image/bmp'}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):                 # 요청마다 찍히는 로그는 끔
        pass

    def send(self, code, body, ctype='application/json; charset=utf-8'):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode('utf-8')
        elif isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def static(self, base: Path, rel: str):
        p = (base / unquote(rel)).resolve()
        if base.resolve() not in p.parents or not p.is_file():
            return self.send(404, {'error': '없는 파일'})
        self.send(200, p.read_bytes(), TYPES.get(p.suffix.lower(), 'application/octet-stream'))

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ('/', '/index.html'):
            return self.send(200, PAGE.read_bytes(), TYPES['.html'])
        if u.path == '/api/jobs':
            return self.send(200, {'jobs': job_list(), 'motions': list(pa.MOTIONS), 'default': DEFAULT['motions'],
                                   'input': str(IN_DIR), 'output': str(OUT_DIR)})
        if u.path.startswith('/input/'):
            return self.static(IN_DIR, u.path[len('/input/'):])
        if u.path.startswith('/output/'):
            return self.static(OUT_DIR, u.path[len('/output/'):])
        self.send(404, {'error': '없는 주소'})

    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == '/api/upload':
            n = int(self.headers.get('Content-Length', 0))
            if n <= 0 or n > MAX_UPLOAD:
                return self.send(400, {'error': f'파일이 비었거나 {MAX_UPLOAD // 2**20}MB 보다 커요'})
            data = self.rfile.read(n)
            try:
                with Image.open(io.BytesIO(data)) as im:
                    big = im.width * im.height > MAX_PIXELS
            except Exception:
                big = None
            if big:
                return self.send(400, {'error': '그림이 너무 커요 (4천만 화소까지)'})
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if big is not None else None
            if img is None:
                return self.send(400, {'error': '이미지 파일이 아니에요 (png, jpg, webp, bmp)'})
            ext = Path(q.get('name', 'drawing.png')).suffix.lower()
            ext = ext if ext in IMG_EXT else '.png'
            stem = safe_stem(q.get('name', 'drawing'))
            base, k = stem, 2
            while any((IN_DIR / f'{stem}{e}').exists() for e in IMG_EXT) or (OUT_DIR / stem).exists():
                stem, k = f'{base}_{k}', k + 1
            self._write_settings(stem, q)
            (IN_DIR / f'{stem}{ext}').write_bytes(data)
            return self.send(200, {'stem': stem, 'saved': f'input/{stem}{ext}'})
        if u.path == '/api/redo':                       # 상자·움직임을 바꿔 다시 만들기
            stem = q.get('stem', '')
            src = next((p for p in input_files() if p.stem == stem), None)
            if src is None:
                return self.send(404, {'error': '원본이 input 폴더에 없어요'})
            self._write_settings(stem, q)
            src.touch()
            return self.send(200, {'stem': stem})
        if u.path == '/api/delete':                     # 원본·설정·결과를 모두 지움 (되돌릴 수 없음)
            stem = q.get('stem', '')
            known = any(p.stem == stem for p in input_files()) or (stem and (OUT_DIR / stem).is_dir())
            if stem in ('', '.', '..') or Path(stem).name != stem or not known:
                return self.send(404, {'error': '없는 그림이에요'})
            with lock:
                if stem == current:
                    return self.send(409, {'error': '지금 만드는 중이라 끝난 뒤에 지울 수 있어요'})
                remove_job(stem)
            return self.send(200, {'stem': stem, 'deleted': True})
        if u.path == '/api/joints':                     # 손으로 고친 관절 저장 (원본 좌표) → 그 관절로 다시 만들기
            stem = q.get('stem', '')
            src = next((p for p in input_files() if p.stem == stem), None)
            if src is None:
                return self.send(404, {'error': '원본이 input 폴더에 없어요'})
            n = int(self.headers.get('Content-Length', 0))
            if n <= 0 or n > 64 * 1024:
                return self.send(400, {'error': '관절 데이터가 비었거나 너무 커요'})
            try:
                body = json.loads(self.rfile.read(n).decode('utf-8'))
            except (ValueError, UnicodeDecodeError):
                return self.send(400, {'error': 'JSON 이 아니에요'})
            side = IN_DIR / f'{stem}.json'
            s = read_json(side, {}) or {}
            if body.get('reset'):
                s.pop('joints', None)
            else:
                J = parse_joints(body.get('joints'))
                if J is None:
                    return self.send(400, {'error': '관절 15개의 [x, y] 가 모두 있어야 해요 (hip 은 root 와 같게 채움)'})
                s['joints'] = J
            if s:
                write_json(side, s)
            elif side.exists():
                side.unlink()
            src.touch()
            return self.send(200, {'stem': stem, 'manual': 'joints' in s})
        self.send(404, {'error': '없는 주소'})

    def _write_settings(self, stem, q):
        s = {}
        old = read_json(IN_DIR / f'{stem}.json', {}) or {}
        if 'joints' in old:                             # 손으로 고친 관절은 상자·움직임을 바꿔도 유지
            s['joints'] = old['joints']
        if q.get('bbox'):
            try:
                b = [float(v) for v in q['bbox'].split(',')]
                if len(b) == 4 and b[2] > 0 and b[3] > 0:
                    s['bbox'] = b
            except ValueError:
                pass
        if q.get('motions'):
            s['motions'] = [m for m in q['motions'].split(',') if m in pa.MOTIONS]
        if s:
            write_json(IN_DIR / f'{stem}.json', s)
        elif (IN_DIR / f'{stem}.json').exists():
            (IN_DIR / f'{stem}.json').unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--motions', help=f'기본 움직임 (쉼표로). 가능: {",".join(pa.MOTIONS)}')
    a = ap.parse_args()
    if a.motions:
        DEFAULT['motions'] = [m for m in a.motions.split(',') if m in pa.MOTIONS] or DEFAULT['motions']
    IN_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    for d in OUT_DIR.iterdir():                         # 지난번에 처리 중에 꺼졌던 것은 다시
        st = read_json(d / 'status.json') if d.is_dir() else None
        if st and st.get('state') in ('queued', 'processing'):
            (d / 'status.json').unlink()
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=watcher, daemon=True).start()
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    print(f'열기: http://127.0.0.1:{a.port}   input: {IN_DIR}   output: {OUT_DIR}', flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
