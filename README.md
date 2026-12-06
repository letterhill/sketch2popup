# sketch2popup : 손그림 → 종이 팝업 애니메이션

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/letterhill/sketch2popup/blob/main/submission/demo_colab.ipynb)

<p align="center">
  <img src="docs/images/34619_turn.gif" height="200" alt="turn">
  <img src="docs/images/34619_dance.gif" height="200" alt="dance">
  <img src="docs/images/28975_jumpjack.gif" height="200" alt="jumpjack">
  <img src="docs/images/28975_wave.gif" height="200" alt="wave">
</p>
<p align="center"><sub>사진 한 장과 캐릭터 상자만으로 만든 결과. 왼쪽부터 <code>turn</code> · <code>dance</code> (노란 크레용 그림), <code>jumpjack</code> · <code>wave</code> (줄 공책 그림)</sub></p>

아이가 그린 듯한 손그림 캐릭터 한 장을 넣으면 캐릭터를 오려내고, 관절을 찾고, 두께가 있는 종이 카드처럼 3D 공간에 세워 팔다리까지 움직이는 애니메이션(GIF·WebP)을 만듭니다.

- 학습한 모델이나 포즈 추정 모델 없이 OpenCV 고전 영상처리 + 기하 계산만 사용해 GPU 필요 없음
- 실행 방법은 세 가지: **Colab 노트북**(설치 없이, `submission/demo_colab.ipynb`), **명령 한 줄**(`submission/demo.py`), **로컬 웹 앱**(`submission/app.py`, localhost)
- 실행 코드는 모두 [`submission/`](submission) 폴더에 있음

---

## 0. 프로젝트 소개

**문제.** 아이 그림은 보통 줄 공책·모눈 종이 위에, 그림자가 지거나 다른 물건과 함께 가볍게 찍힙니다. 이런 사진에서는 밝기 기준 하나로 잉크와 종이를 나누는 단순한 방법이 캐릭터를 제대로 오려내지 못하고, 오려내기가 틀리면 관절 찾기와 애니메이션도 함께 틀어집니다. 기존 시스템(Animated Drawings)은 학습된 검출기에 기대고, 오려낸 그림을 종이 인형처럼 평면 위에서만 움직입니다.

**방법.** 학습 없이 네 단계로 처리합니다.

| 단계 | 하는 일 |
|---|---|
| ① 전처리 | 여러 크기의 top-hat 변환으로 그림자·조명을 고르게 하고, 그림을 망가뜨리지 않게 안전장치를 둔 채 공책 줄을 지움 |
| ② 분할 | 회색조와 채널 최솟값 두 가지로 잉크를 찾아 옅은 색 선도 살리고, 끊긴 윤곽을 이어 캐릭터 마스크를 만듦 |
| ③ 관절 추정 | 마스크만으로 16관절을 찾음. 뼈대(세선화) 규칙과 모양이 비슷한 그림들의 관절을 관절마다 다른 비율로 섞음 |
| ④ 팝업 애니메이션 | 그림을 두꺼운 종이 카드로 3D에 세우고 원근·종이 옆면·바닥 그림자를 더해, 캐릭터가 종이에서 일어나 움직이는 것처럼 보이게 함 |

![처리 과정: 옅은 노란 크레용 그림](docs/images/process_34619.jpg)
![처리 과정: 줄 공책 그림](docs/images/process_28975.jpg)
<p align="center"><sub>처리 과정. 왼쪽부터 원본 사진 → 분할 마스크 → 관절과 팔다리 가중치(색 = 뼈) → 3D 팝업 장면. 위: 옅은 노란 크레용으로 칠한 그림, 아래: 줄 공책에 그린 그림 (줄을 지운 그림을 카드 앞면으로 씀)</sub></p>

**결과.** Amateur Drawings 데이터셋에서 마스크를 검수한 테스트 사진 600장 (깨끗한 종이 · 그림자 · 복잡한 배경 각 200장):

| 평가 | 비교 기준 | 우리 방법 |
|---|---|---|
| 캐릭터 분할 · 평균 IoU | 0.526 (전처리 없음) | **0.867** |
| 관절 추정 · PCK@0.1 | 0.585 (평균 자세를 상자에 놓음) | **0.750** |

**데이터.** 예시 그림 2장(`submission/examples/`)과 `submission/pose_db.npz` 는 Meta 의 [Amateur Drawings Dataset](https://github.com/facebookresearch/AnimatedDrawings) (MIT 라이선스) 에서 가져왔습니다.

---

## 1. 바로 실행하기

### (1) Colab 노트북 — 설치 없이 (가장 간단)
위의 **Open In Colab** 버튼 (또는 [`submission/demo_colab.ipynb`](submission/demo_colab.ipynb) 를 Colab 에서 열기) → 메뉴 `런타임 → 모두 실행` (Ctrl+F9). 기본 CPU 런타임이면 되고 GPU 는 필요 없음.

| 셀 | 하는 일 | 시간 |
|---|---|---|
| 1. 코드 받기 | 이 저장소를 `git clone` 하고 `submission/` 으로 이동 | 몇 초 |
| 2. 패키지 확인 | OpenCV·NumPy·SciPy·Pillow 중 없는 것만 설치 (Colab 에는 이미 있음) | 몇 초 |
| 3. 데모 실행 | 예시 2장 × 움직임 3개 (`dance, jumpjack, wave`) → `submission/results/` | 약 3~5분 |
| 4. 결과 보기 | 그림마다 처리 과정·관절 추정 그림과 움직임별 GIF 를 노트북 안에 출력 | 몇 초 |
| 5. (선택) 내 그림 | `UPLOAD = True` 로 바꾸고 실행 → 그림 올리기. `BBOX` 에 캐릭터 상자를 적으면 더 정확 | |

- 움직임을 바꾸려면 3번 셀의 `MOTIONS` 를 고침 (8종, 아래 3절 표)
- `git clone` 한 저장소의 `submission/demo_colab.ipynb` 를 로컬 Jupyter 로 열면 코드 받기를 건너뛰고 그 폴더의 코드를 그대로 씀

### (2) 로컬에서 실행 준비 — 저장소 받기 → 가상환경 → 설치
Python 3.10 이상과 Git 이 필요 (Python 3.11.9 · Windows 11 · OpenCV 5.0 에서 확인).
```bash
# 1) 저장소 받기
git clone https://github.com/letterhill/sketch2popup.git
cd sketch2popup/submission          # 실행 코드가 있는 폴더. 아래 (3)·(4) 의 명령은 모두 여기서 실행

# 2) 가상환경 만들기
python -m venv .venv

# 3) 가상환경 켜기
.venv\Scripts\Activate.ps1          # Windows PowerShell
# .venv\Scripts\activate.bat         # Windows 명령 프롬프트(cmd)
# source .venv/bin/activate          # macOS · Linux

# 4) 패키지 설치 (opencv-python-headless, numpy, scipy, Pillow)
pip install -r requirements.txt
```
- 다음에 다시 실행할 때는 `cd sketch2popup/submission` 후 3) 가상환경 켜기만 하면 됨
- PowerShell 에서 `Activate.ps1` 이 막히면 그 창에서만 `Set-ExecutionPolicy -Scope Process Bypass` 후 다시 켜기

### (3) 명령 한 줄 실행 — `demo.py`
`sketch2popup/submission` 폴더에서 가상환경을 켠 상태로 실행.
```bash
python demo.py                                        # 예시 2장 × 움직임 3개 → results/
python demo.py my_drawing.png                         # 내 그림 (상자 = 그림 전체에서 가장자리 4% 를 뺀 것)
python demo.py my_drawing.png --bbox 40 20 300 460    # 캐릭터 둘레 상자 X Y W H (원본 픽셀)
python demo.py my_drawing.png --motions dance,wave,turn,jelly # 캐릭터에 부여하는 움직임 이름
python demo.py my_drawing.png --joints my_joints.json # 관절을 직접 줄 때 ({이름: [x, y]}, 원본 좌표)
python demo.py --joints examples/joints.json          # 예시 2장을 눈으로 보고 손으로 찍은 관절로
```
`my_drawing.png` 자리에는 내 그림 파일의 경로를 넣음 (예: `C:/Users/me/Pictures/cat.jpg`, `~/Pictures/cat.jpg`).

- 실행 시 생성되는 결과
`sketch2popup/submission/results/{그림 이름}/`

| 파일 | 내용 |
|---|---|
| `{움직임}.gif` | 흰 배경 애니메이션 (세로 최대 360px, 어디서나 재생) |
| `{움직임}.webp` | **배경 투명** 애니메이션 (세로 360px, 브라우저에서 재생) |
| `process.png` | 원본 · 분할 마스크 · 관절 + 팔다리 가중치 · 3D 장면 |
| `joints.png` | 뼈대(세선화)·끝점과 찾은 관절 |
| `mask.png` · `original.png` | 분할 마스크, 긴 변 512px 로 줄인 원본 |
| `joints.json` | 쓴 관절 좌표 (줄인 원본 기준, `scale_to_original` 을 곱하면 원래 크기) |

- 속도: 그림 한 장에 움직임 3개 약 1분~1분 30초 (노트북 CPU). `results/` 는 저장소에 올리지 않았으므로 실행하면 새로 생김

### (4) 웹 앱 — `app.py`
`sketch2popup/submission` 폴더에서 가상환경을 켠 상태로 실행.
```bash
python app.py                  # 브라우저로 http://127.0.0.1:8000 열기 (이 PC 에서만 열림)
```
1. 그림을 끌어오거나 골라서 올림
2. 캐릭터 둘레에 상자를 그림 (안 그리면 그림 전체). 배경이 복잡한 그림일수록 상자가 중요
3. 움직임을 고르고 `애니메이션 만들기` → 진행 막대가 차면 결과 카드에서 바로 재생, GIF·과정 그림 내려받기
4. 관절이 엉뚱하면 `관절이 이상하면 고치기` → 점을 끌어 옮기고 `저장하고 다시 만들기` (아래 4절)
5. 필요 없으면 `지우기` (원본과 결과를 모두 지움, 되돌릴 수 없음)

- `submission/input/` 폴더에 그림 파일을 직접 넣어도 2초 안에 알아채서 똑같이 처리 → `submission/output/{이름}/`
- 한 번에 하나씩 차례로 처리 (움직임 하나에 20~30초)

---

## 2. 폴더 구성
```
sketch2popup/
├─ README.md               이 문서
├─ docs/images/            이 문서의 그림 (결과 GIF 4개·처리 과정 2장, 3.8MB)
└─ submission/             실행 코드 전체
   ├─ README.md            submission 폴더만 받았을 때의 실행 안내
   ├─ requirements.txt     필요한 패키지
   ├─ demo_colab.ipynb     Colab 노트북 (코드 받기 → 패키지 확인 → 데모 실행 → 결과 GIF 출력)
   ├─ demo.py              명령 한 줄 데모 (서버 없이 그림 → 애니메이션)
   ├─ app.py               웹 앱 (올리기·대기열·관절 고치기·지우기)
   ├─ app/index.html       웹 앱 화면 (한 파일, 외부 라이브러리 없음)
   ├─ seg_j.py             캐릭터 분할 J (팀 노트북 '전처리_분할_최종' 의 [core] 셀을 모은 사본)
   ├─ joint_from_mask.py   마스크 → 관절 16개 자동 추정
   ├─ pose_db.npz          관절 추정용 '비슷한 그림' 표 (dev 967장 × 좌우 뒤집기, 430KB)
   ├─ limb_rig.py          관절 → 메시·가중치 → 팔다리 변형 (2D 리그)
   ├─ popup_anim.py        3D 종이 카드 렌더링, 움직임 8종, GIF 저장 (+ 단독 CLI)
   └─ examples/            예시 그림 2장 (Amateur Drawings 데이터셋) + 캐릭터 상자 examples.json + 손으로 찍은 관절 joints.json
```
실행하면 `submission/results/` (demo.py·Colab), `submission/input/`·`submission/output/` (웹 앱) 이 생김.

---

## 3. 처리 흐름
아래 파일은 모두 `submission/` 안에 있음.
```
그림 + 캐릭터 상자
 │  긴 변 512px 로 줄임 (분할 J 를 맞춘 데이터셋 크기)
 ▼
① 분할 J (seg_j.py, 팀 공통)            → 캐릭터 마스크 (+ 공책 줄을 지운 컬러 그림)
 │  선으로만 그린 그림에서 윤곽선만 잡히면 안쪽까지 채움 (fill_mask)
 ▼
② 관절 자동 추정 (joint_from_mask.py)   → 16관절 + 머리 방향 점
 │  뼈대(세선화) 규칙 + 비슷한 그림 16장의 관절을 관절마다 다른 비율로 섞음
 ▼
③ 팔다리 리그 (limb_rig.py)             → 메시 + 뼈마다 가중치
 │  움직임마다 프레임별 뼈 회전 → 그림을 변형
 ▼
④ 3D 종이 카드 (popup_anim.py)          → 원근 카메라로 투영, 옆면·그림자 합성
 ▼
GIF (흰 배경) · WebP (투명)
```

### ① 캐릭터 분할 (`seg_j.py`)
팀의 분할 방법 J 를 그대로 씀 (노트북 코드를 수정 없이 모은 사본). 상자 안에서 캐릭터 마스크를 만들고, 공책 줄이 있는 그림은 줄을 지운 컬러 그림도 돌려줌 → 카드 앞면 그림으로 씀.

### ② 관절 자동 추정 (`joint_from_mask.py`)
관절 이름은 Animated Drawings 16관절과 같음: `root, hip, torso, neck, {right,left}_{shoulder,elbow,hand}, {right,left}_{hip,knee,foot}` (right/left 는 캐릭터 기준). 정면으로 서서 팔다리가 몸 밖으로 나온 그림을 가정.

### ③ 팔다리 리그 (`limb_rig.py`)
- 메시: 윤곽 + 안쪽 격자 + 관절 → 들로네 삼각분할 → 마스크 밖 삼각형 제거 (팔과 몸 사이 빈틈을 건너지 않게)
- 가중치: 뼈마다 메시를 따라 잰 거리(측지 거리, dijkstra) → softmin. 목·어깨·골반 다각형 안은 무조건 몸통
- 종이 인형처럼 떼기: 머리와 팔에 걸친 삼각형은 꼭짓점을 복제해 팔 쪽으로 → 팔을 머리 옆으로 들어도 얼굴이 늘어나지 않음
- 프레임마다: 부모를 따라가는 뼈 회전(정기구학) → 꼭짓점 = 가중치 합 (linear blend skinning) → 삼각형별 역방향 아핀으로 `cv2.remap`. 그리는 순서 몸통 → 다리 → 머리 → 팔

### ④ 3D 종이 카드 (`popup_anim.py`)
- 바닥 평면 위에 카드의 발을 원점에 세우고, 정면 위 20° 에서 내려다보는 원근 카메라
- 프레임마다 포즈(앞뒤 기울기·좌우 회전·옆 기울기·점프·찌그러짐) → 카드 평면에서 화면으로 가는 호모그래피
  1. 바닥 그림자: 평행광으로 카드를 바닥에 투영 → 블러, 반투명
  2. 옆면(종이 두께): 카드 법선 방향으로 밀린 실루엣 10여 겹. 모두 같은 색이라 Π(1−알파) 로 한 번에 합성 (층마다 합성한 것과 결과가 같고 3배 빠름)
  3. 앞면: (팔다리가 변형된) 그림을 `cv2.warpPerspective`. 뒤가 보이면 종이 뒷면 색
- 시간 순서 (30fps, 약 5초): 바닥에 누워 있음 → 팝업북처럼 탁 일어섬 → 동작 3번 → 다시 접혀 누움. 처음과 끝이 같아 반복 재생해도 끊기지 않음
- 느낌: 박자마다 통통 점프 (공중에서 길쭉, 착지하면 납작해지는 squash & stretch), 아래팔·정강이·머리가 0.05초 늦게 따라옴

| 움직임 | 관절 필요 | 동작 |
|---|---|---|
| `bounce` | 아니요 | 좌우로 살짝 돌면서 크게 통통 점프 |
| `turn` | 아니요 | 좌우로 ±42° 돌기 (원근과 두께가 가장 잘 보임) |
| `sway` | 아니요 | 발을 축으로 기울며 흔들기 |
| `jelly` | 아니요 | 발은 고정, 위로 갈수록 크게 출렁임 |
| `wave` | 예 | 한 손 들고 흔들기, 머리 갸웃 |
| `march` | 예 | 제자리 걷기 |
| `jumpjack` | 예 | 팔 벌려 뛰기 |
| `dance` | 예 | 팔 번갈아 올리며 엉덩이 흔들기 |

---

## 4. 웹 앱 기능 (`submission/app.py` + `submission/app/index.html`)
| 기능 | 설명 |
|---|---|
| 올리기 | 끌어오기 또는 파일 고르기 → 캔버스에서 캐릭터 상자 그리기 → 움직임 고르기 |
| 대기열 | 올린 순서대로 하나씩 처리, 카드마다 진행 단계와 막대 표시 (2초마다 갱신) |
| 결과 | 움직임 칩을 눌러 바꿔 재생 (투명 WebP), GIF·과정 그림·뼈대·마스크 링크 |
| 관절 고치기| 그림 위 16개 점(머리 가운데 포함)을 끌어 옮김. 주황 = 캐릭터의 오른쪽, 파랑 = 왼쪽, 회색 = 몸통. 가장 가까운 점을 잡음, 점이 겹치면 목록에서 이름을 고른 뒤 옮길 곳을 누름, 화살표 키(Shift = 크게), 되돌리기, `자동 관절로` 되돌리기. 저장하면 그 관절로 다시 만듦 |
| 지우기 | 확인 창 → 원본·설정·결과를 모두 지움. 만드는 중인 것은 끝난 뒤에 지울 수 있음 |
| 폴더 감시 | `submission/input/` 에 넣은 파일도 같은 방식으로 처리 |

- 고친 관절은 `submission/input/{이름}.json` 에 원본 좌표로 저장되어 상자·움직임을 바꿔 다시 만들어도 유지
