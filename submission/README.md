# 손그림 → 3D 종이 팝업 애니메이션

손그림 캐릭터 사진 한 장에서 캐릭터를 오려내고 관절을 찾은 뒤, 두께 있는 종이 카드처럼 3D 공간에 세워 팔다리를 움직이는 애니메이션(GIF·WebP)을 만듭니다.

- 학습 모델 없이 OpenCV 고전 영상처리와 기하 계산만 사용 (GPU 불필요)
- 그림에는 음영을 넣지 않고, 입체감은 원근·카드 옆면·바닥 그림자로만 표현

## 1. 실행

**Colab 노트북 (`demo_colab.ipynb`, 설치 없이)**
[Colab에서 열기](https://colab.research.google.com/github/letterhill/sketch2popup/blob/main/submission/demo_colab.ipynb)를 누르고 `런타임 → 모두 실행`을 누르면 코드 받기 → 패키지 확인 → 데모 실행 → 결과(처리 과정·관절·애니메이션 GIF) 출력까지 노트북 안에서 차례로 진행됩니다. GPU는 필요 없고 약 3~5분 걸립니다. 압축을 푼 이 폴더에서 Jupyter로 열면 코드 받기를 건너뛰고 바로 실행합니다.

**직접 실행**
```bash
pip install -r requirements.txt   # Python 3.10 이상
```

**데모 (`demo.py`)**
```bash
python demo.py                                      # 예시 2장 → results/
python demo.py my_drawing.png --bbox 40 20 300 460  # 내 그림 + 캐릭터 상자 X Y W H
python demo.py my_drawing.png --motions dance,wave  # 움직임 지정
python demo.py my_drawing.png --joints joints.json  # 관절 직접 지정 {이름: [x, y]}
```
결과는 `results/{그림 이름}/`에 움직임별 GIF(흰 배경)·WebP(투명 배경), 처리 과정(`process.png`), 관절(`joints.png`, `joints.json`), 마스크(`mask.png`)로 저장됩니다. 그림 한 장에 움직임 3개 기준 약 1분 걸립니다.

**웹 앱 (`app.py`)**
```bash
python app.py    # http://127.0.0.1:8000
```
그림 올리기 → 캐릭터 상자 그리기 → 움직임 고르기 → `애니메이션 만들기`. 관절이 틀리면 `관절이 이상하면 고치기`에서 점을 끌어 옮긴 뒤 다시 만들 수 있고, `지우기`로 결과를 삭제합니다. `input/` 폴더에 넣은 그림도 자동으로 처리됩니다.

## 2. 폴더 구성
```
submission/
├─ demo_colab.ipynb        Colab 노트북 (코드 받기 → 설치 → 데모 → 결과 GIF)
├─ demo.py, app.py, app/   데모와 웹 앱
├─ seg_j.py                캐릭터 분할 (팀 공통 방법 J)
├─ joint_from_mask.py      관절 16개 자동 추정 (+ pose_db.npz: 비슷한 그림 표)
├─ limb_rig.py             팔다리 리그 (메시·가중치·변형)
├─ popup_anim.py           3D 종이 카드 렌더링, 움직임 8종
├─ examples/               예시 그림 2장 (Amateur Drawings)
└─ results/                demo.py 결과
```

## 3. 처리 흐름
1. **분할** (`seg_j.py`): 상자 안에서 캐릭터 마스크를 만들고, 공책 줄이 있으면 줄을 지운 컬러 그림을 카드 앞면으로 씁니다.
2. **관절 추정** (`joint_from_mask.py`): 마스크의 뼈대(세선화)에서 16관절을 찾고, 모양이 비슷한 그림 16장의 관절과 섞습니다. 정면으로 선 사람 모양을 가정합니다.
3. **팔다리 리그** (`limb_rig.py`): 삼각형 메시에 메시를 따라 잰 거리로 뼈마다 가중치를 주고, 프레임마다 뼈를 돌려 그림을 변형합니다. 머리와 팔을 떼어 놓아 팔을 들어도 얼굴이 늘어나지 않습니다.
4. **3D 카드** (`popup_anim.py`): 정면 위 20°의 원근 카메라로 바닥 그림자, 종이 옆면, 앞면 순으로 그립니다. 누워 있다가 팝업북처럼 일어나 동작을 3번 하고 다시 접힙니다 (30fps, 약 5초).

| 움직임 | 관절 필요 | 동작 |
|---|---|---|
| `bounce` · `turn` · `sway` · `jelly` | 아니요 | 통통 튀기 · 좌우로 돌기 · 흔들기 · 출렁이기 |
| `wave` · `march` · `jumpjack` · `dance` | 예 | 손 흔들기 · 제자리 걷기 · 팔 벌려 뛰기 · 춤추기 |
