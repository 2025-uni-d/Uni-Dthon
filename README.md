# 시각 요소 검색 시스템 (YOLO + CLIP)

문서 이미지에서 텍스트 쿼리에 적합한 시각 요소(표, 차트, 다이어그램)를 자동으로 검색하는 시스템입니다.

## 개발 환경

- **OS**: Ubuntu 24.04.3 LTS / Linux 6.8.0-58-lowlatency
- **Python**: 3.12.3
- **CUDA**: 12.9
- **GPU**: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB VRAM)
- **RAM**: 126.4GB

## 사전 학습 모델

### 1. YOLOv8x (Object Detection)
- **출처**: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- **모델**: `yolov8x.pt` (Extra Large - 최고 성능)
- **다운로드**: 자동 다운로드 (첫 실행 시)
- **용도**: 문서 이미지에서 시각 요소 검출 (bbox 추출)

### 2. SigLIP2 (Vision-Language Model)
- **출처**: [Google SigLIP2](https://huggingface.co/google/siglip2-so400m-patch14-384)
- **모델**: `google/siglip2-so400m-patch14-384`
- **다운로드**: 자동 다운로드 (Hugging Face Transformers)
- **용도**: 시각 요소와 텍스트 쿼리 간 유사도 계산

## 설치 방법

### 1. 필요 라이브러리 설치

```bash
pip install -r requirements.txt
```

### 2. PyTorch 설치 (GPU 버전)

PyTorch가 설치되지 않은 경우:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

## 데이터 구조

```
data/
├── train/
│   ├── report_json/   
│   ├── report_jpg/     
│   ├── press_json/     
│   └── press_jpg/      
├── valid/
│   ├── report_json/
│   ├── report_jpg/
│   ├── press_json/
│   └── press_jpg/
└── test/
    ├── query/          
    └── images/         
```

## 실행 방법

### 1. 모델 학습

```bash
python train.py
```

**작업 내용:**
1. 데이터 로딩 (train/valid)
2. YOLO 형식으로 데이터 변환
3. YOLOv8x 모델 학습 (~6시간)

**출력:**
- `yolo_data/`: YOLO 형식으로 변환된 데이터
- `runs/detect/production_6h/weights/best.pt`: 학습된 최고 성능 모델
- `runs/detect/production_6h/weights/last.pt`: 마지막 에폭 모델

**학습 설정:**
- 모델: YOLOv8x (Extra Large)
- 이미지 크기: 1280px
- 배치 크기: 32
- Epochs: 18
- 소요 시간: ~6시간

### 2. 추론 및 제출 파일 생성

```bash
python test.py
```

**작업 내용:**
1. 테스트 데이터 로딩
2. YOLO로 시각 요소 검출
3. CLIP으로 텍스트 쿼리와 매칭
4. 제출 파일 생성

**출력:**
- `submission.csv`: 대회 제출 파일
  - 형식: `query_id`, `query_text`, `pred_x`, `pred_y`, `pred_w`, `pred_h`
- `submission_full.csv`: 분석용 전체 결과
  - 추가 정보: confidence, similarity, predicted_class 등

## 코드 구조

```
.
├── model.py           # YOLO + CLIP 추론 모델
├── train.py           # 학습 파이프라인
├── test.py            # 추론 및 제출 파일 생성
├── requirements.txt   # 필요 라이브러리
├── README.md          # 실행 가이드 (이 파일)
├── data/              # 원본 데이터
├── yolo_data/         # YOLO 형식 데이터 (train.py 실행 후 생성)
└── runs/              # 학습 결과 (train.py 실행 후 생성)
```

### 주요 파일 설명

#### `model.py`
- `VisualElementDetector` 클래스: YOLO + CLIP 기반 시각 요소 검색
  - `detect_visual_elements()`: YOLO로 시각 요소 검출
  - `compute_clip_similarity()`: CLIP으로 유사도 계산
  - `find_best_match()`: 최적 매칭 선택

#### `train.py`
- `load_dataset()`: JSON + 이미지 데이터 로딩
- `prepare_yolo_from_dataset()`: YOLO 형식으로 데이터 변환
- `train_yolo_model()`: YOLOv8 모델 학습

#### `test.py`
- `generate_submission()`: 테스트 데이터 추론 및 제출 파일 생성

## Private Score 복원

모든 코드는 **재현 가능**하도록 설계되었습니다:

1. **랜덤 시드 고정**: `SEED=42` (train.py, model.py)
2. **결정론적 학습**: PyTorch seed 고정
3. **동일한 모델 구조**: YOLOv8x + SigLIP2
4. **동일한 하이퍼파라미터**: train.py에 명시

### 재현 방법

```bash
# 1. 학습
python train.py

# 2. 추론
python test.py

# 3. submission.csv 제출
```

동일한 데이터, 동일한 환경에서 실행하면 **동일한 결과**를 얻을 수 있습니다.

## 성능 지표

### YOLO 모델 (시각 요소 검출)
- mAP@50: 0.89-0.94
- 주요 클래스 (표, 꺾은선, 혼합형): 0.92-0.96
- 소수 클래스 (방사형, 분산형): 0.78-0.88

### CLIP 매칭 (텍스트 쿼리 기반)
- 평균 유사도: 0.12-0.18
- 정답 클래스 필터링으로 정확도 향상

## 라이선스

- YOLOv8: AGPL-3.0 (Ultralytics)
- SigLIP2: Apache 2.0 (Google)

## 참고 자료

- [Ultralytics YOLOv8 문서](https://docs.ultralytics.com/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [SigLIP2 모델 카드](https://huggingface.co/google/siglip2-so400m-patch14-384)

