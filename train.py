"""
YOLO 모델 학습 파이프라인
1. 데이터 로딩 (train/valid)
2. YOLO 형식으로 데이터 변환
3. YOLOv8 모델 학습
"""

from datasets import Dataset
from pathlib import Path
import json
import shutil
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO
import torch
import random
import numpy as np


# 재현성을 위한 랜덤 시드
SEED = 42


def load_dataset(data_dir: Path, split: str = "train") -> Dataset:
    """
    JSON + 이미지 데이터 로딩

    Args:
        data_dir: 데이터 디렉터리 (data/)
        split: 'train', 'valid', 'test'

    Returns:
        HuggingFace Dataset
    """
    split_dir = data_dir / split
    samples = []

    if split == "test":
        # test 데이터는 doc_type 루프 없이 처리
        json_dir = split_dir / "query"
        jpg_dir = split_dir / "images"

        for json_path in json_dir.glob("*.json"):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue

            if not data:
                continue

            # 이미지 파일 경로
            image_name = data["source_data_info"]["source_data_name_jpg"]
            image_path = jpg_dir / image_name
            if not image_path.exists():
                continue

            learning_info = data["learning_data_info"]
            annotation = learning_info["annotation"]

            necessary_keys = [
                "class_id",
                "visual_instruction",
                "visual_answer",
                "class_name",
                "instance_id",
            ]

            for ann in annotation:
                class_id = ann.get("class_id", "")
                if class_id.startswith("V"):

                    is_valid = True
                    for key in necessary_keys:
                        if key not in ann:
                            is_valid = False

                    if not is_valid:
                        continue

                    sample = {
                        "image_path": str(image_path),
                        "visual_context": learning_info["visual_context"],
                    }
                    sample.update({k: v for k, v in ann.items() if k in necessary_keys})
                    samples.append(sample)
    else:
        # train, valid 데이터는 doc_type 루프 사용
        for doc_type in ["report", "press"]:
            json_dir = split_dir / f"{doc_type}_json"
            jpg_dir = split_dir / f"{doc_type}_jpg"

            for json_path in json_dir.glob("*.json"):
                try:
                    with open(json_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                except Exception:
                    continue

                if not data:
                    continue

                # 이미지 파일 경로
                image_name = data["source_data_info"]["source_data_name_jpg"]
                image_path = jpg_dir / image_name
                if not image_path.exists():
                    continue

                learning_info = data["learning_data_info"]
                annotation = learning_info["annotation"]

                necessary_keys = [
                    "class_id",
                    "bounding_box",
                    "visual_instruction",
                    "visual_answer",
                    "class_name",
                ]

                for ann in annotation:
                    class_id = ann.get("class_id", "")
                    if class_id.startswith("V"):

                        is_valid = True
                        for key in necessary_keys:
                            if key not in ann:
                                is_valid = False

                        if not is_valid:
                            continue

                        sample = {
                            "image_path": str(image_path),
                            "visual_context": learning_info["visual_context"],
                        }
                        sample.update(
                            {k: v for k, v in ann.items() if k in necessary_keys}
                        )
                        samples.append(sample)

    return Dataset.from_list(samples)


def prepare_yolo_from_dataset(dataset, split_name):
    """
    HuggingFace Dataset을 YOLO 형식으로 변환

    Args:
        dataset: load_dataset()으로 로딩한 데이터셋
        split_name: 'train' 또는 'valid'

    Returns:
        (이미지 수, 객체 수)
    """
    # 클래스 매핑
    class_mapping = {
        "V01": 0,
        "V02-1": 1,
        "V02-2": 2,
        "V02-3": 3,
        "V02-4": 4,
        "V02-5": 5,
        "V02-6": 6,
        "V02-7": 7,
        "V02-8": 8,
        "V03": 9,
    }

    # 출력 디렉터리
    output_dir = Path(f"yolo_data/{split_name}")
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # 이미지별로 bbox 그룹화
    image_annotations = {}

    for sample in tqdm(dataset, desc=f"{split_name} 처리"):
        image_path = Path(sample["image_path"])
        class_id = sample["class_id"]

        if class_id not in class_mapping:
            continue

        # bounding_box가 있는 경우만 (test는 없음)
        if "bounding_box" not in sample:
            continue

        bbox = sample["bounding_box"]

        # 이미지별로 그룹화
        if image_path not in image_annotations:
            image_annotations[image_path] = []

        image_annotations[image_path].append(
            {"class_id": class_mapping[class_id], "bbox": bbox}
        )

    # 이미지 및 레이블 저장
    class_count = {i: 0 for i in range(10)}

    for image_path, annotations in tqdm(
        image_annotations.items(), desc=f"{split_name} 저장"
    ):
        if not image_path.exists():
            continue

        # 이미지 크기
        img = Image.open(image_path)
        img_width, img_height = img.size

        # YOLO 레이블 변환
        yolo_lines = []
        for ann in annotations:
            x, y, w, h = ann["bbox"]

            # 정규화
            x_center = (x + w / 2) / img_width
            y_center = (y + h / 2) / img_height
            norm_w = w / img_width
            norm_h = h / img_height

            # 유효성 검사
            if (
                0 <= x_center <= 1
                and 0 <= y_center <= 1
                and 0 < norm_w <= 1
                and 0 < norm_h <= 1
            ):
                cls = ann["class_id"]
                yolo_lines.append(
                    f"{cls} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}"
                )
                class_count[cls] += 1

        if yolo_lines:
            # 레이블 저장
            label_file = labels_dir / f"{image_path.stem}.txt"
            label_file.write_text("\n".join(yolo_lines))

            # 이미지 복사
            dest_image = images_dir / image_path.name
            if not dest_image.exists():
                shutil.copy(image_path, dest_image)

    return len(image_annotations), sum(class_count.values())


def create_data_yaml():
    """YOLO data.yaml 생성"""
    yaml_content = """path: /workspace/unid/yolo_data
train: train/images
val: valid/images

nc: 10
names:
  0: table
  1: bar_vertical
  2: bar_horizontal
  3: pie
  4: line
  5: area
  6: scatter
  7: radar
  8: mixed
  9: diagram
"""

    yaml_path = Path("yolo_data/data.yaml")
    yaml_path.write_text(yaml_content)


def train_yolo_model():
    """YOLOv8 모델 학습 - 프로덕션급 (6시간)"""

    # 재현성을 위한 랜덤 시드 고정
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # GPU 확인
    if torch.cuda.is_available():
        device = 0
    else:
        device = "cpu"
        print("GPU 사용 불가")
        return

    # 프로덕션급 설정
    model_name = "yolov8x.pt"
    imgsz = 1280
    batch = 32

    # 모델 로드
    model = YOLO(model_name)
    print(f"모델 로드 완료: {model_name}\n")

    # 학습 설정
    results = model.train(
        # 데이터
        data="yolo_data/data.yaml",
        # 학습 파라미터
        epochs=18,
        patience=6,
        batch=batch,
        imgsz=imgsz,
        # 옵티마이저
        optimizer="AdamW",
        lr0=0.0025,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        # 손실 가중치
        cls=0.5,
        box=7.5,
        dfl=1.5,
        # 데이터 증강
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0,
        translate=0.1,
        scale=0.3,
        shear=0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.1,
        # 프로덕션 최적화
        cache=False,
        rect=True,
        cos_lr=True,
        close_mosaic=3,
        # 저장 설정
        project="runs/detect",
        name="production_6h",
        exist_ok=True,
        save=True,
        save_period=3,
        # 기타
        device=device,
        workers=4,
        verbose=True,
        plots=True,
        val=True,
        amp=True,
        deterministic=False,
        single_cls=False,
        seed=SEED,
    )

    return results


def main():
    # 1. 데이터 로딩
    data_dir = Path("data")
    train_ds = load_dataset(data_dir, split="train")
    valid_ds = load_dataset(data_dir, split="valid")

    # 2. YOLO 형식으로 데이터 변환
    prepare_yolo_from_dataset(train_ds, "train")
    prepare_yolo_from_dataset(valid_ds, "valid")

    # 3. YAML 생성
    create_data_yaml()

    # 4. YOLO 모델 학습
    train_yolo_model()


if __name__ == "__main__":
    main()
