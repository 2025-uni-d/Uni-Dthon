"""
시각 요소 검색 모델 (YOLO + CLIP)
- YOLO: 이미지에서 시각 요소 검출 (bbox)
- CLIP: 텍스트 쿼리와 시각 요소 매칭
"""

from ultralytics import YOLO
from transformers import AutoModel, AutoProcessor
import torch
import cv2
import numpy as np
from PIL import Image
from typing import Dict, List, Optional


class VisualElementDetector:
    """YOLO + CLIP 기반 시각 요소 검색 모델"""

    # 클래스 매핑
    CLASS_MAPPING = {
        0: "V01",  # 표
        1: "V02-1",  # 세로막대
        2: "V02-2",  # 가로막대
        3: "V02-3",  # 원형
        4: "V02-4",  # 꺾은선
        5: "V02-5",  # 영역형
        6: "V02-6",  # 분산형
        7: "V02-7",  # 방사형
        8: "V02-8",  # 혼합형
        9: "V03",  # 다이어그램
    }

    # 클래스별 최적 confidence threshold (검증 데이터 기반 조정)
    CLASS_CONF_THRESHOLDS = {
        "V01": 0.18,  # 표
        "V02-1": 0.20,  # 세로막대
        "V02-2": 0.20,  # 가로막대
        "V02-3": 0.22,  # 원형
        "V02-4": 0.18,  # 꺾은선
        "V02-5": 0.20,  # 영역형
        "V02-6": 0.22,  # 분산형
        "V02-7": 0.25,  # 방사형 (소수 클래스, 더 높은 threshold)
        "V02-8": 0.18,  # 혼합형
        "V03": 0.20,  # 다이어그램
    }

    def __init__(
        self,
        yolo_model_path: str,
        clip_model_name: str = "google/siglip2-so400m-patch14-384",
        device: str = None,
    ):
        """
        Args:
            yolo_model_path: YOLO 모델 경로 (.pt 파일)
            clip_model_name: CLIP 모델 이름 (Hugging Face)
            device: 실행 디바이스 ('cuda', 'cpu', None=자동감지)
        """
        # 디바이스 설정
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"디바이스: {self.device}")

        # YOLO 모델 로드
        self.yolo_model = YOLO(yolo_model_path)

        # CLIP 모델 로드
        self.clip_model = AutoModel.from_pretrained(clip_model_name)
        self.clip_processor = AutoProcessor.from_pretrained(clip_model_name)
        self.clip_model = self.clip_model.to(self.device)

    def detect_visual_elements(
        self,
        image_path: str,
        conf: float = 0.20,
        imgsz: int = 1280,
        target_class: Optional[str] = None,
    ) -> List[Dict]:
        """
        YOLO로 이미지에서 시각 요소 검출 (클래스별 threshold 적용)

        Args:
            image_path: 이미지 파일 경로
            conf: 기본 confidence threshold (YOLO 추론용, 낮게 설정)
            imgsz: 이미지 크기
            target_class: 타겟 클래스 (있으면 해당 클래스에 더 집중)

        Returns:
            검출된 시각 요소 리스트 [{"bbox": [x,y,w,h], "class_id": str, "confidence": float}, ...]
        """
        # YOLO 추론: 낮은 threshold로 모든 후보 검출
        # (클래스별 필터링은 검출 후 수행)
        min_threshold = (
            min(self.CLASS_CONF_THRESHOLDS.values())
            if self.CLASS_CONF_THRESHOLDS
            else conf
        )
        yolo_conf = min(conf, min_threshold * 0.9)  # 가장 낮은 클래스 threshold의 90%

        results = self.yolo_model.predict(
            image_path,
            imgsz=imgsz,
            conf=yolo_conf,
            iou=0.6,
            max_det=50,
            verbose=False,
        )

        boxes = results[0].boxes
        visual_elements = []

        for box in boxes:
            # float로 유지 (정밀도 보존)
            x1, y1, x2, y2 = map(float, box.xyxy[0].cpu().numpy())
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = self.CLASS_MAPPING[class_id]

            # 클래스별 threshold로 필터링
            class_threshold = self.CLASS_CONF_THRESHOLDS.get(class_name, conf)
            if confidence < class_threshold:
                continue

            visual_elements.append(
                {
                    "bbox": [x1, y1, x2 - x1, y2 - y1],  # [x, y, w, h] (float)
                    "xyxy": [x1, y1, x2, y2],  # [x1, y1, x2, y2] (float)
                    "class_id": class_name,
                    "confidence": confidence,
                }
            )

        return visual_elements

    def compute_clip_similarity(
        self, image_path: str, visual_elements: List[Dict], text: str
    ) -> List[Dict]:
        """
        CLIP으로 각 시각 요소와 텍스트 간 유사도 계산

        Args:
            image_path: 원본 이미지 경로
            visual_elements: YOLO로 검출된 시각 요소 리스트
            text: 매칭할 텍스트 쿼리

        Returns:
            유사도가 추가된 시각 요소 리스트
        """
        # 이미지 로드
        image = cv2.imread(image_path)

        # 텍스트 임베딩 계산
        with torch.no_grad():
            text_inputs = self.clip_processor(
                text=[text],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=64,
            ).to(self.device)
            text_embedding = self.clip_model.get_text_features(**text_inputs)
            text_embedding = text_embedding / text_embedding.norm(dim=-1, keepdim=True)

        # 각 시각 요소의 이미지 임베딩 계산 및 유사도 측정
        for elem in visual_elements:
            x1, y1, x2, y2 = elem["xyxy"]

            # 이미지 crop (crop 시에만 int로 변환)
            cropped_img = image[int(y1) : int(y2), int(x1) : int(x2)]
            cropped_rgb = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(cropped_rgb)

            # 이미지 임베딩
            with torch.no_grad():
                image_inputs = self.clip_processor(
                    images=pil_img, return_tensors="pt"
                ).to(self.device)
                image_embedding = self.clip_model.get_image_features(**image_inputs)
                image_embedding = image_embedding / image_embedding.norm(
                    dim=-1, keepdim=True
                )

            # 유사도 계산 (코사인 유사도)
            similarity = torch.cosine_similarity(image_embedding, text_embedding).item()
            elem["similarity"] = similarity

        return visual_elements

    def find_best_match(
        self,
        image_path: str,
        query_text: str,
        visual_answer: str,
        class_name: str,
        gt_class: Optional[str] = None,
        conf: float = 0.20,
        imgsz: int = 1280,
    ) -> Dict:
        """
        이미지에서 쿼리에 가장 적합한 시각 요소 찾기

        Args:
            image_path: 이미지 경로
            query_text: 쿼리 텍스트 (제출용)
            visual_answer: CLIP 매칭용 텍스트
            class_name: 클래스 이름
            gt_class: 정답 클래스 (있으면 필터링에 활용)
            conf: YOLO confidence threshold
            imgsz: YOLO 이미지 크기

        Returns:
            {"bbox": [x,y,w,h], "confidence": float, "similarity": float, "class_id": str}
            검출 실패 시 bbox=[0,0,0,0]
        """
        try:
            # 1. YOLO로 시각 요소 검출 (클래스별 threshold 적용)
            visual_elements = self.detect_visual_elements(
                image_path, conf, imgsz, target_class=gt_class
            )

            if len(visual_elements) == 0:
                return {
                    "bbox": [0, 0, 0, 0],
                    "confidence": 0.0,
                    "similarity": 0.0,
                    "class_id": "not_detected",
                }

            # 2. CLIP으로 유사도 계산
            combined_text = f"{class_name}. {visual_answer}"
            visual_elements = self.compute_clip_similarity(
                image_path, visual_elements, combined_text
            )

            # 3. 최적 매칭 선택 (gt_class 기반 필터링)
            if gt_class and len(visual_elements) > 1:
                # 정답 클래스만 필터링
                candidates = [v for v in visual_elements if v["class_id"] == gt_class]

                if len(candidates) > 0:
                    # 같은 클래스 중 최고 유사도 선택
                    best_match = max(candidates, key=lambda x: x["similarity"])
                else:
                    # 해당 클래스 검출 안됨 → fallback: 전체 중 최고 유사도
                    best_match = max(visual_elements, key=lambda x: x["similarity"])
            else:
                # 요소 1개거나 gt_class 없으면 전체 중 최고 유사도
                best_match = max(visual_elements, key=lambda x: x["similarity"])

            return {
                "bbox": best_match["bbox"],
                "confidence": best_match["confidence"],
                "similarity": best_match["similarity"],
                "class_id": best_match["class_id"],
            }

        except Exception as e:
            print(f"오류 발생 ({image_path}): {e}")
            return {
                "bbox": [0, 0, 0, 0],
                "confidence": 0.0,
                "similarity": 0.0,
                "class_id": "error",
            }
