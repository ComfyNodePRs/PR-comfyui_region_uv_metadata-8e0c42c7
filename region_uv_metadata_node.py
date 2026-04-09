import json
import os
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, ImageSequence
from huggingface_hub import snapshot_download
from tqdm.auto import tqdm as base_tqdm
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Sam2Model,
    Sam2Processor,
)

import comfy.model_management
import comfy.utils
import folder_paths
import node_helpers
try:
    from comfy.cli_args import args as comfy_cli_args
except Exception:  # pragma: no cover - ComfyUI runtime provides this.
    comfy_cli_args = None


PLUGIN_DIR = Path(__file__).resolve().parent
LOCAL_MODELS_DIR = PLUGIN_DIR / "models"
DEFAULT_GROUNDING_MODEL = "IDEA-Research/grounding-dino-tiny"
DEFAULT_SAM2_MODEL = "facebook/sam2.1-hiera-small"
COMFY_PROGRESS_TOTAL = 1000
REGION_UV_METADATA_IMAGE_TYPE = "REGION_UV_METADATA_IMAGE"


def _tensor_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    image_np = image_tensor.detach().cpu().numpy()
    image_np = np.clip(image_np * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(image_np, mode="RGB")


def _pil_to_tensor(image: Image.Image) -> torch.Tensor:
    image_np = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    dtype = comfy.model_management.intermediate_dtype()
    return torch.from_numpy(image_np)[None,].to(dtype=dtype)


def _normalize_prompt(text: str) -> str:
    prompt = text.strip().lower()
    if not prompt:
        raise ValueError("Target text must not be empty.")
    if not prompt.endswith("."):
        prompt += "."
    return prompt


def _split_targets_text(raw_targets: str) -> List[str]:
    normalized = raw_targets.replace("\r", "\n")
    for separator in ["，", "、", ";", "；", "\n", "\t"]:
        normalized = normalized.replace(separator, ",")
    return [item.strip() for item in normalized.split(",") if item.strip()]


def _parse_targets(raw_targets: str) -> List[str]:
    if not raw_targets or not raw_targets.strip():
        raise ValueError("targets_json must not be empty.")

    try:
        parsed = json.loads(raw_targets)
        if isinstance(parsed, str):
            targets = [parsed.strip()]
        elif isinstance(parsed, list):
            targets = [str(item).strip() for item in parsed if str(item).strip()]
        else:
            raise ValueError("JSON payload must be a string or an array of strings.")
    except json.JSONDecodeError:
        targets = _split_targets_text(raw_targets)

    deduped: List[str] = []
    seen = set()
    for target in targets:
        key = target.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(target)

    if not deduped:
        raise ValueError("No valid targets were provided.")

    return deduped


def _resolve_model_source(env_name: str, local_dir_name: str, default_repo: str) -> str:
    env_value = os.getenv(env_name)
    if env_value:
        return env_value

    local_dir = LOCAL_MODELS_DIR / local_dir_name
    if local_dir.exists() and any(local_dir.iterdir()):
        return str(local_dir)

    return default_repo


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _squeeze_mask(mask: Any) -> np.ndarray:
    mask_array = np.asarray(mask)
    while mask_array.ndim > 2:
        mask_array = mask_array[0]
    return mask_array.astype(np.float32)


def _extract_polygon_bounds(polygon_uv: Sequence[Sequence[float]], width: int, height: int) -> Optional[Tuple[int, int, int, int]]:
    if not polygon_uv:
        return None

    xs = [int(round(point[0] * max(width - 1, 1))) for point in polygon_uv]
    ys = [int(round(point[1] * max(height - 1, 1))) for point in polygon_uv]
    return min(xs), min(ys), max(xs), max(ys)


def _polygon_uv_to_points(polygon_uv: Sequence[Sequence[float]], width: int, height: int) -> Optional[np.ndarray]:
    if not polygon_uv:
        return None

    points = []
    max_x = max(width - 1, 1)
    max_y = max(height - 1, 1)
    for point in polygon_uv:
        x = int(round(float(point[0]) * max_x))
        y = int(round(float(point[1]) * max_y))
        points.append([x, y])

    if len(points) < 2:
        return None

    return np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))


def _color_for_label(label: str) -> Tuple[int, int, int]:
    seed = sum(ord(ch) for ch in label)
    colors = [
        (46, 204, 113),
        (52, 152, 219),
        (241, 196, 15),
        (230, 126, 34),
        (231, 76, 60),
        (26, 188, 156),
    ]
    return colors[seed % len(colors)]


def _draw_regions_preview(
    image: Image.Image,
    regions: Dict[str, List[Dict[str, Any]]],
    line_thickness: int = 2,
    font_scale: float = 0.7,
) -> Image.Image:
    canvas = np.array(image.convert("RGB"), copy=True)
    height, width = canvas.shape[:2]

    for label, entries in regions.items():
        color = _color_for_label(label)
        for entry_index, entry in enumerate(entries, start=1):
            polygon_uv = entry.get("polygon_uv", [])
            points = _polygon_uv_to_points(polygon_uv, width, height)
            if points is None:
                continue

            cv2.polylines(canvas, [points], True, color, thickness=max(1, line_thickness), lineType=cv2.LINE_AA)

            bounds = _extract_polygon_bounds(polygon_uv, width, height)
            if bounds is None:
                continue

            min_x, min_y, _, _ = bounds
            similarity = float(entry.get("score", 0.0))
            text = f"{label} #{entry_index} {similarity:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(
                text,
                cv2.FONT_HERSHEY_SIMPLEX,
                max(font_scale, 0.3),
                max(1, line_thickness),
            )
            text_x = max(min_x, 0)
            text_y = max(min_y - 8, text_h + 4)
            cv2.rectangle(
                canvas,
                (text_x - 2, text_y - text_h - baseline - 2),
                (text_x + text_w + 4, text_y + baseline + 2),
                color,
                thickness=-1,
            )
            cv2.putText(
                canvas,
                text,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(font_scale, 0.3),
                (0, 0, 0),
                thickness=max(1, line_thickness),
                lineType=cv2.LINE_AA,
            )

    return Image.fromarray(canvas)


def _batch_payload_to_json(batch_payloads: List[Dict[str, List[Dict[str, Any]]]]) -> str:
    if len(batch_payloads) == 1:
        payload: Any = batch_payloads[0]
    else:
        payload = [
            {"batch_index": index, "regions": regions}
            for index, regions in enumerate(batch_payloads)
        ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _build_region_uv_image_bundle(
    image: torch.Tensor,
    metadata_field: str,
    payload_json: str,
) -> Dict[str, Any]:
    return {
        "image": image.clone(),
        "metadata_field": metadata_field,
        "metadata_value": json.loads(payload_json),
    }


def _decode_metadata_payload(raw_value: Any) -> Any:
    if raw_value is None:
        return None
    if isinstance(raw_value, str):
        return json.loads(raw_value)
    return raw_value


def _read_embedded_metadata(image: Image.Image, metadata_field: str) -> Any:
    payload = _read_comfy_embedded_payload(image)
    if metadata_field in payload:
        return payload.get(metadata_field)
    return None


def _extract_metadata_field_from_embedded_value(raw_value: Any, metadata_field: str) -> Any:
    if raw_value is None:
        return None

    if isinstance(raw_value, bytes):
        for encoding in ("utf-8", "utf-16", "latin-1"):
            try:
                raw_value = raw_value.decode(encoding)
                break
            except Exception:
                continue

    if isinstance(raw_value, str):
        try:
            raw_value = json.loads(raw_value)
        except json.JSONDecodeError:
            return None

    if isinstance(raw_value, dict) and metadata_field in raw_value:
        return raw_value[metadata_field]

    return None


def _coerce_embedded_json_value(raw_value: Any) -> Any:
    if raw_value is None:
        return None

    if isinstance(raw_value, bytes):
        for encoding in ("utf-8", "utf-16", "latin-1"):
            try:
                raw_value = raw_value.decode(encoding)
                break
            except Exception:
                continue

    if isinstance(raw_value, str):
        try:
            return json.loads(raw_value)
        except json.JSONDecodeError:
            return None

    return raw_value if isinstance(raw_value, dict) else None


def _read_comfy_embedded_payload(image: Image.Image) -> Dict[str, Any]:
    payload: Dict[str, Any] = {}

    info = getattr(image, "info", None)
    if isinstance(info, dict):
        for key, value in info.items():
            payload[key] = value

    exif = None
    getexif = getattr(image, "getexif", None)
    if callable(getexif):
        try:
            exif = getexif()
        except Exception:
            exif = None

    if exif:
        for tag_id in (0x010E, 0x9286):  # ImageDescription, UserComment
            parsed_value = _coerce_embedded_json_value(exif.get(tag_id))
            if isinstance(parsed_value, dict):
                payload.update(parsed_value)

    return payload


def _metadata_disabled() -> bool:
    return bool(getattr(comfy_cli_args, "disable_metadata", False))


def _build_png_metadata(prompt: Any, extra_pnginfo: Optional[Dict[str, Any]]):
    from PIL.PngImagePlugin import PngInfo

    metadata = PngInfo()
    if prompt is not None:
        metadata.add_text("prompt", json.dumps(prompt))
    if extra_pnginfo is not None:
        for key, value in extra_pnginfo.items():
            metadata.add_text(key, json.dumps(value, ensure_ascii=False))
    return metadata


def _build_webp_exif(prompt: Any, extra_pnginfo: Optional[Dict[str, Any]]) -> bytes:
    exif_payload: Dict[str, Any] = {}
    if prompt is not None:
        exif_payload["prompt"] = prompt
    if extra_pnginfo is not None:
        exif_payload.update(extra_pnginfo)
    if not exif_payload:
        return b""

    exif = Image.Exif()
    serialized = json.dumps(exif_payload, ensure_ascii=False)
    exif[0x010E] = serialized  # ImageDescription
    try:
        exif[0x9286] = serialized.encode("utf-8")  # UserComment
    except Exception:
        pass
    return exif.tobytes()


def _normalize_region_entries(region_entries: Any) -> List[Dict[str, Any]]:
    if not isinstance(region_entries, list):
        raise ValueError("Region entries must be a list.")

    normalized: List[Dict[str, Any]] = []
    for entry in region_entries:
        if not isinstance(entry, dict):
            raise ValueError("Each region entry must be an object.")

        similarity = entry.get("score")
        polygon_uv = entry.get("polygon_uv")
        if similarity is None or not isinstance(polygon_uv, list):
            raise ValueError("Each region entry must contain 'score' and 'polygon_uv'.")

        normalized.append(
            {
                "score": float(similarity),
                "polygon_uv": polygon_uv,
            }
        )
    return normalized


def _extract_regions_from_metadata_payload(payload: Any) -> Dict[str, List[Dict[str, Any]]]:
    if isinstance(payload, dict):
        if "regions" in payload and isinstance(payload["regions"], dict):
            return {
                str(key): _normalize_region_entries(value)
                for key, value in payload["regions"].items()
            }
        return {
            str(key): _normalize_region_entries(value)
            for key, value in payload.items()
            if isinstance(value, list)
        }

    if isinstance(payload, list) and payload:
        first = payload[0]
        if isinstance(first, dict) and "regions" in first and isinstance(first["regions"], dict):
            return {
                str(key): _normalize_region_entries(value)
                for key, value in first["regions"].items()
            }

    raise ValueError("Unsupported metadata payload format.")


class NodeProgressTracker:
    def __init__(self, unique_id: Optional[str] = None) -> None:
        self._bar = comfy.utils.ProgressBar(COMFY_PROGRESS_TOTAL, node_id=unique_id)
        self._last_value = 0

    def update_fraction(self, fraction: float) -> None:
        fraction = min(max(fraction, 0.0), 1.0)
        value = int(round(fraction * COMFY_PROGRESS_TOTAL))
        if value < self._last_value:
            value = self._last_value
        self._last_value = value
        self._bar.update_absolute(value, COMFY_PROGRESS_TOTAL)

    def update_range(self, start_fraction: float, end_fraction: float, inner_fraction: float) -> None:
        start_fraction = min(max(start_fraction, 0.0), 1.0)
        end_fraction = min(max(end_fraction, start_fraction), 1.0)
        inner_fraction = min(max(inner_fraction, 0.0), 1.0)
        self.update_fraction(start_fraction + ((end_fraction - start_fraction) * inner_fraction))

    def finish(self) -> None:
        self.update_fraction(1.0)


class ComfyDownloadTqdm(base_tqdm):
    progress_tracker: Optional[NodeProgressTracker] = None
    start_fraction: float = 0.0
    end_fraction: float = 0.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sync_progress()

    def update(self, n=1):
        result = super().update(n)
        self._sync_progress()
        return result

    def refresh(self, *args, **kwargs):
        result = super().refresh(*args, **kwargs)
        self._sync_progress()
        return result

    def close(self):
        self._sync_progress(force_complete=True)
        return super().close()

    def _sync_progress(self, force_complete: bool = False) -> None:
        tracker = self.__class__.progress_tracker
        if tracker is None:
            return

        if force_complete:
            tracker.update_range(self.__class__.start_fraction, self.__class__.end_fraction, 1.0)
            return

        total = getattr(self, "total", 0) or 0
        n = getattr(self, "n", 0) or 0
        fraction = 0.0 if total <= 0 else float(n) / float(total)
        tracker.update_range(self.__class__.start_fraction, self.__class__.end_fraction, fraction)


class RegionModelRuntime:
    def __init__(self) -> None:
        self._lock = Lock()
        self._loaded = False
        self.device: Optional[str] = None
        self.grounding_processor = None
        self.grounding_model = None
        self.sam2_processor = None
        self.sam2_model = None

    def _download_snapshot_if_needed(
        self,
        source: str,
        local_dir_name: str,
        progress: Optional[NodeProgressTracker],
        start_fraction: float,
        end_fraction: float,
    ) -> str:
        if os.path.exists(source):
            return source

        local_dir = LOCAL_MODELS_DIR / local_dir_name
        local_dir.mkdir(parents=True, exist_ok=True)
        if any(local_dir.iterdir()):
            return str(local_dir)

        ComfyDownloadTqdm.progress_tracker = progress
        ComfyDownloadTqdm.start_fraction = start_fraction
        ComfyDownloadTqdm.end_fraction = end_fraction
        try:
            snapshot_download(
                repo_id=source,
                local_dir=str(local_dir),
                tqdm_class=ComfyDownloadTqdm,
            )
        finally:
            ComfyDownloadTqdm.progress_tracker = None
        return str(local_dir)

    def load(self, progress: Optional[NodeProgressTracker] = None) -> None:
        if self._loaded:
            if progress is not None:
                progress.update_fraction(0.4)
            return

        with self._lock:
            if self._loaded:
                if progress is not None:
                    progress.update_fraction(0.4)
                return

            self.device = _pick_device()
            grounding_source = _resolve_model_source(
                env_name="COMFY_REGION_GROUNDING_MODEL",
                local_dir_name="grounding-dino-tiny",
                default_repo=DEFAULT_GROUNDING_MODEL,
            )
            sam2_source = _resolve_model_source(
                env_name="COMFY_REGION_SAM2_MODEL",
                local_dir_name="sam2.1-hiera-small",
                default_repo=DEFAULT_SAM2_MODEL,
            )

            grounding_source = self._download_snapshot_if_needed(
                source=grounding_source,
                local_dir_name="grounding-dino-tiny",
                progress=progress,
                start_fraction=0.0,
                end_fraction=0.16,
            )
            if progress is not None:
                progress.update_fraction(0.20)

            sam2_source = self._download_snapshot_if_needed(
                source=sam2_source,
                local_dir_name="sam2.1-hiera-small",
                progress=progress,
                start_fraction=0.16,
                end_fraction=0.32,
            )
            if progress is not None:
                progress.update_fraction(0.36)

            self.grounding_processor = AutoProcessor.from_pretrained(grounding_source)
            if progress is not None:
                progress.update_fraction(0.38)

            self.grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(
                grounding_source
            ).to(self.device)
            if progress is not None:
                progress.update_fraction(0.40)

            self.sam2_processor = Sam2Processor.from_pretrained(sam2_source)
            if progress is not None:
                progress.update_fraction(0.42)

            self.sam2_model = Sam2Model.from_pretrained(sam2_source).to(self.device)
            if progress is not None:
                progress.update_fraction(0.44)

            self.grounding_model.eval()
            self.sam2_model.eval()
            self._loaded = True

    def detect_best_box(
        self,
        image: Image.Image,
        target: str,
        box_threshold: float,
        text_threshold: float,
        max_detections: int,
    ) -> List[Tuple[List[float], float]]:
        prompt = _normalize_prompt(target)
        inputs = self.grounding_processor(
            images=image,
            text=prompt,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.grounding_model(**inputs)

        results = self.grounding_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[image.size[::-1]],
        )

        boxes = results[0]["boxes"]
        scores = results[0]["scores"]
        if len(boxes) == 0:
            return []

        sorted_indices = torch.argsort(scores, descending=True)
        detections: List[Tuple[List[float], float]] = []
        for index in sorted_indices[:max(1, max_detections)]:
            detection_index = int(index.item())
            detections.append(
                (
                    boxes[detection_index].cpu().tolist(),
                    float(scores[detection_index].item()),
                )
            )
        return detections

    def segment_box(self, image: Image.Image, box: Sequence[float]) -> np.ndarray:
        input_boxes = [[list(box)]]
        inputs = self.sam2_processor(
            images=image,
            input_boxes=input_boxes,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.sam2_model(**inputs, multimask_output=False)

        masks = self.sam2_processor.post_process_masks(
            outputs.pred_masks.detach().cpu(),
            inputs["original_sizes"],
        )[0]
        return _squeeze_mask(masks)


class UVPolygonExtractor:
    @staticmethod
    def mask_to_polygon(
        mask: np.ndarray,
        simplify_factor: float,
        min_area_ratio: float,
    ) -> List[List[float]]:
        if mask.ndim != 2:
            raise ValueError("Mask must be 2D after squeezing.")

        binary_mask = (mask > 0).astype(np.uint8)
        height, width = binary_mask.shape
        total_area = height * width
        min_area = total_area * min_area_ratio

        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            return []

        valid_contours = [contour for contour in contours if cv2.contourArea(contour) >= min_area]
        if not valid_contours:
            return []

        contour = max(valid_contours, key=cv2.contourArea)
        epsilon = simplify_factor * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        polygon: List[List[float]] = []
        for point in approx:
            x, y = point[0]
            polygon.append([float(x) / float(width), float(y) / float(height)])

        return polygon


runtime = RegionModelRuntime()


class GroundedRegionUVMetadata:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "targets_json": (
                    "STRING",
                    {
                        "default": "person, car",
                        "multiline": True,
                    },
                ),
                "metadata_field": (
                    "STRING",
                    {
                        "default": "region_uv_vertices",
                        "multiline": False,
                    },
                ),
                "box_threshold": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                    },
                ),
                "text_threshold": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                    },
                ),
                "max_detections_per_target": (
                    "INT",
                    {
                        "default": 3,
                        "min": 0,
                        "max": 30,
                        "step": 1,
                    },
                ),
                "polygon_simplify": (
                    "FLOAT",
                    {
                        "default": 0.005,
                        "min": 0.0,
                        "max": 0.2,
                        "step": 0.001,
                    },
                ),
                "min_area_ratio": (
                    "FLOAT",
                    {
                        "default": 0.001,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.0005,
                    },
                ),
                "line_thickness": (
                    "INT",
                    {
                        "default": 2,
                        "min": 0,
                        "max": 12,
                        "step": 1,
                    },
                ),
                "font_scale": (
                    "FLOAT",
                    {
                        "default": 0.7,
                        "min": 0.3,
                        "max": 3.0,
                        "step": 0.05,
                    },
                ),
            },
            "hidden": {
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = (REGION_UV_METADATA_IMAGE_TYPE, "IMAGE", "STRING")
    RETURN_NAMES = ("metadata_image", "preview_image", "metadata_json")
    FUNCTION = "write_region_metadata"
    CATEGORY = "Image/Metadata"

    def write_region_metadata(
        self,
        image: torch.Tensor,
        targets_json: str,
        metadata_field: str,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        max_detections_per_target: int = 3,
        polygon_simplify: float = 0.005,
        min_area_ratio: float = 0.001,
        line_thickness: int = 2,
        font_scale: float = 0.7,
        extra_pnginfo: Optional[Dict[str, Any]] = None,
        unique_id: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], torch.Tensor, str]:
        if image.ndim != 4:
            raise ValueError("ComfyUI IMAGE input must be a 4D tensor [B, H, W, C].")

        metadata_field = metadata_field.strip()
        if not metadata_field:
            raise ValueError("metadata_field must not be empty.")

        max_detections_per_target = max(1, int(max_detections_per_target))
        min_area_ratio = min(max(float(min_area_ratio), 0.0), 1.0)
        line_thickness = max(1, int(line_thickness))
        font_scale = max(0.3, float(font_scale))

        progress = NodeProgressTracker(unique_id=unique_id)
        runtime.load(progress=progress)
        targets = _parse_targets(targets_json)

        total_region_steps = max(image.shape[0] * len(targets) * 2, 1)
        completed_steps = 0
        batch_payloads: List[Dict[str, List[Dict[str, Any]]]] = []
        preview_tensors: List[torch.Tensor] = []

        for batch_index in range(image.shape[0]):
            pil_image = _tensor_to_pil(image[batch_index])
            target_payload: Dict[str, List[Dict[str, Any]]] = {}

            for target in targets:
                detections = runtime.detect_best_box(
                    image=pil_image,
                    target=target,
                    box_threshold=box_threshold,
                    text_threshold=text_threshold,
                    max_detections=max_detections_per_target,
                )
                completed_steps += 1
                progress.update_range(0.45, 0.95, completed_steps / total_region_steps)

                entries: List[Dict[str, Any]] = []
                for box, score in detections:
                    mask = runtime.segment_box(pil_image, box)
                    polygon_uv = UVPolygonExtractor.mask_to_polygon(
                        mask=mask,
                        simplify_factor=polygon_simplify,
                        min_area_ratio=min_area_ratio,
                    )
                    if polygon_uv:
                        entries.append(
                            {
                                "score": round(float(score), 6),
                                "polygon_uv": polygon_uv,
                            }
                        )

                target_payload[target] = entries
                completed_steps += 1
                progress.update_range(0.45, 0.95, completed_steps / total_region_steps)

            preview_image = _draw_regions_preview(
                pil_image,
                target_payload,
                line_thickness=line_thickness,
                font_scale=font_scale,
            )
            preview_tensors.append(_pil_to_tensor(preview_image))
            batch_payloads.append(target_payload)

        payload_json = _batch_payload_to_json(batch_payloads)

        if isinstance(extra_pnginfo, dict):
            extra_pnginfo[metadata_field] = json.loads(payload_json)

        metadata_image_bundle = _build_region_uv_image_bundle(
            image=image,
            metadata_field=metadata_field,
            payload_json=payload_json,
        )
        preview_batch = torch.cat(preview_tensors, dim=0) if len(preview_tensors) > 1 else preview_tensors[0]
        progress.finish()
        return (metadata_image_bundle, preview_batch, payload_json)


class PreviewRegionUVMetadataFromImage:
    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        files = folder_paths.filter_files_content_types(files, ["image"])
        return {
            "required": {
                "image": (sorted(files), {"image_upload": True}),
                "metadata_field": (
                    "STRING",
                    {
                        "default": "region_uv_vertices",
                        "multiline": False,
                    },
                ),
                "line_thickness": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 12,
                        "step": 1,
                    },
                ),
                "font_scale": (
                    "FLOAT",
                    {
                        "default": 0.7,
                        "min": 0.3,
                        "max": 3.0,
                        "step": 0.05,
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "BOOLEAN")
    RETURN_NAMES = ("image", "preview_image", "metadata_json", "has_metadata")
    FUNCTION = "preview_metadata"
    CATEGORY = "Image/Metadata"

    def preview_metadata(
        self,
        image: str,
        metadata_field: str,
        line_thickness: int = 2,
        font_scale: float = 0.7,
    ) -> Tuple[torch.Tensor, torch.Tensor, str, bool]:
        image_path = folder_paths.get_annotated_filepath(image)
        pil_image = node_helpers.pillow(Image.open, image_path)
        pil_image = node_helpers.pillow(ImageOps.exif_transpose, pil_image)

        display_frame = next(ImageSequence.Iterator(pil_image))
        display_frame = node_helpers.pillow(ImageOps.exif_transpose, display_frame).convert("RGB")
        image_tensor = _pil_to_tensor(display_frame)

        metadata_payload = _read_embedded_metadata(pil_image, metadata_field)

        if metadata_payload is None:
            return (image_tensor, image_tensor.clone(), "", False)

        parsed_payload = _decode_metadata_payload(metadata_payload)
        regions = _extract_regions_from_metadata_payload(parsed_payload)
        preview_image = _draw_regions_preview(
            display_frame,
            regions,
            line_thickness=line_thickness,
            font_scale=font_scale,
        )
        preview_tensor = _pil_to_tensor(preview_image)
        return (
            image_tensor,
            preview_tensor,
            json.dumps(parsed_payload, ensure_ascii=False, indent=2),
            True,
        )

    @classmethod
    def IS_CHANGED(cls, image: str, metadata_field: str, line_thickness: int = 2, font_scale: float = 0.7):
        image_path = folder_paths.get_annotated_filepath(image)
        stat = os.stat(image_path)
        return f"{stat.st_mtime_ns}:{stat.st_size}:{metadata_field}:{line_thickness}:{font_scale}"

    @classmethod
    def VALIDATE_INPUTS(cls, image: str, metadata_field: str, line_thickness: int = 2, font_scale: float = 0.7):
        if not folder_paths.exists_annotated_filepath(image):
            return f"Invalid image file: {image}"
        if not metadata_field.strip():
            return "metadata_field must not be empty."
        return True


class PreviewComfyPromptWorkflowFromImage:
    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        files = folder_paths.filter_files_content_types(files, ["image"])
        return {
            "required": {
                "image": (sorted(files), {"image_upload": True}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN", "BOOLEAN")
    RETURN_NAMES = ("prompt_json", "workflow_json", "has_prompt", "has_workflow")
    FUNCTION = "preview_embedded_prompt_workflow"
    CATEGORY = "Image/Metadata"

    def preview_embedded_prompt_workflow(self, image: str) -> Tuple[str, str, bool, bool]:
        image_path = folder_paths.get_annotated_filepath(image)
        pil_image = node_helpers.pillow(Image.open, image_path)
        pil_image = node_helpers.pillow(ImageOps.exif_transpose, pil_image)
        embedded_payload = _read_comfy_embedded_payload(pil_image)

        prompt_payload = embedded_payload.get("prompt")
        workflow_payload = embedded_payload.get("workflow")

        prompt_json = ""
        workflow_json = ""
        has_prompt = prompt_payload is not None
        has_workflow = workflow_payload is not None

        if has_prompt:
            prompt_json = json.dumps(prompt_payload, ensure_ascii=False, indent=2)
        if has_workflow:
            workflow_json = json.dumps(workflow_payload, ensure_ascii=False, indent=2)

        return (prompt_json, workflow_json, has_prompt, has_workflow)

    @classmethod
    def IS_CHANGED(cls, image: str):
        image_path = folder_paths.get_annotated_filepath(image)
        stat = os.stat(image_path)
        return f"{stat.st_mtime_ns}:{stat.st_size}"

    @classmethod
    def VALIDATE_INPUTS(cls, image: str):
        if not folder_paths.exists_annotated_filepath(image):
            return f"Invalid image file: {image}"
        return True


class SaveRegionUVMetadataImage:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "metadata_image": (REGION_UV_METADATA_IMAGE_TYPE,),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "ComfyUI",
                        "multiline": False,
                    },
                ),
                "image_format": (
                    ["png", "webp"],
                    {
                        "default": "webp",
                    },
                ),
                "webp_quality": (
                    "INT",
                    {
                        "default": 95,
                        "min": 1,
                        "max": 100,
                        "step": 1,
                    },
                ),
                "webp_lossless": (
                    "BOOLEAN",
                    {
                        "default": False,
                    },
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "Image/Metadata"

    def save_images(
        self,
        metadata_image: Dict[str, Any],
        filename_prefix: str = "ComfyUI",
        image_format: str = "png",
        webp_quality: int = 95,
        webp_lossless: bool = False,
        prompt: Any = None,
        extra_pnginfo: Optional[Dict[str, Any]] = None,
    ):
        images = metadata_image["image"]
        metadata_field = str(metadata_image["metadata_field"])
        metadata_value = metadata_image["metadata_value"]
        if image_format not in {"png", "webp"}:
            image_format = "webp"

        merged_extra_pnginfo: Dict[str, Any] = {}
        if isinstance(extra_pnginfo, dict):
            merged_extra_pnginfo.update(extra_pnginfo)
        merged_extra_pnginfo[metadata_field] = metadata_value

        filename_prefix += self.prefix_append
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix,
            self.output_dir,
            images[0].shape[1],
            images[0].shape[0],
        )

        results = []
        for batch_number, image in enumerate(images):
            img = _tensor_to_pil(image)
            filename_with_batch_num = filename.replace("%batch_num%", str(batch_number))
            file = f"{filename_with_batch_num}_{counter:05}_.{image_format}"
            output_path = os.path.join(full_output_folder, file)

            save_kwargs: Dict[str, Any] = {}
            if not _metadata_disabled():
                if image_format == "png":
                    save_kwargs["pnginfo"] = _build_png_metadata(prompt, merged_extra_pnginfo)
                    save_kwargs["compress_level"] = 4
                else:
                    exif_bytes = _build_webp_exif(prompt, merged_extra_pnginfo)
                    if exif_bytes:
                        save_kwargs["exif"] = exif_bytes

            if image_format == "png":
                img.save(output_path, **save_kwargs)
            else:
                img.save(
                    output_path,
                    format="WEBP",
                    quality=int(webp_quality),
                    lossless=bool(webp_lossless),
                    method=6,
                    **save_kwargs,
                )

            results.append(
                {
                    "filename": file,
                    "subfolder": subfolder,
                    "type": self.type,
                }
            )
            counter += 1

        return {"ui": {"images": results}}


NODE_CLASS_MAPPINGS = {
    "GroundedRegionUVMetadata": GroundedRegionUVMetadata,
    "PreviewRegionUVMetadataFromImage": PreviewRegionUVMetadataFromImage,
    "PreviewComfyPromptWorkflowFromImage": PreviewComfyPromptWorkflowFromImage,
    "SaveRegionUVMetadataImage": SaveRegionUVMetadataImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GroundedRegionUVMetadata": "Detect Region UV + Build Metadata Image",
    "PreviewRegionUVMetadataFromImage": "Read Region UV Metadata From Image",
    "PreviewComfyPromptWorkflowFromImage": "Read Comfy Prompt/Workflow From Image",
    "SaveRegionUVMetadataImage": "Save Metadata Image As PNG/WEBP",
}
