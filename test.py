"""
테스트 데이터 추론 및 제출 파일 생성
- YOLO + CLIP 모델로 시각 요소 검색
- submission.csv 생성
"""

from pathlib import Path
import pandas as pd
from tqdm import tqdm
from model import VisualElementDetector
from train import load_dataset


def generate_submission(
    yolo_model_path: str = "runs/detect/production_6h/weights/best.pt",
    clip_model_name: str = "google/siglip2-so400m-patch14-384",
    data_dir: str = "data",
    output_path: str = "submission.csv",
):
    """
    테스트 데이터에 대해 추론하고 제출 파일 생성

    Args:
        yolo_model_path: 학습된 YOLO 모델 경로
        clip_model_name: CLIP 모델 이름
        data_dir: 데이터 디렉터리
        output_path: 제출 파일 경로
    """
    # 1. 테스트 데이터 로딩
    test_ds = load_dataset(Path(data_dir), split="test")

    # 2. 모델 초기화
    detector = VisualElementDetector(
        yolo_model_path=yolo_model_path, clip_model_name=clip_model_name
    )

    # 3. 추론
    results = []

    for idx, test_sample in enumerate(tqdm(test_ds, desc="추론 중")):
        # instance_id 확인
        if "instance_id" not in test_sample:
            continue

        # 필수 정보 추출
        query_id = test_sample["instance_id"]
        query_text = test_sample.get("visual_instruction", "")
        visual_answer = test_sample.get("visual_answer", "")
        class_name = test_sample.get("class_name", "")
        gt_class = test_sample.get("class_id", None)
        image_path = test_sample["image_path"]

        # 추론
        match_result = detector.find_best_match(
            image_path=image_path,
            query_text=query_text,
            visual_answer=visual_answer,
            class_name=class_name,
            gt_class=gt_class,
            conf=0.20,
            imgsz=1280,
        )

        # 결과 저장
        result = {
            "query_id": query_id,
            "query_text": query_text,
            "pred_x": match_result["bbox"][0],
            "pred_y": match_result["bbox"][1],
            "pred_w": match_result["bbox"][2],
            "pred_h": match_result["bbox"][3],
            "confidence": match_result["confidence"],
            "similarity": match_result["similarity"],
            "predicted_class": match_result["class_id"],
            "gt_class": gt_class if gt_class else "unknown",
        }
        results.append(result)

    # 4. 제출 파일 생성
    results_df = pd.DataFrame(results)

    # 제출용 DataFrame (필수 컬럼만)
    submission_df = results_df[
        ["query_id", "query_text", "pred_x", "pred_y", "pred_w", "pred_h"]
    ].copy()

    # 저장
    submission_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"행 수: {len(submission_df)}")

    return submission_df


def main():
    """메인 실행"""
    # YOLO 모델 경로 확인
    yolo_model_path = "runs/detect/production_6h/weights/best.pt"

    # 제출 파일 생성
    generate_submission(yolo_model_path=yolo_model_path)


if __name__ == "__main__":
    main()
