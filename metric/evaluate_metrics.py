#!/usr/bin/env python3
"""Evaluate EntityStory outputs with CLIP-T, DS, presence, completeness, and AES.

The evaluator is deliberately manifest-driven: every method is evaluated
against the same scene caption and required-entity list.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:  # Keep --validate-only and lightweight tests dependency-light.
    def tqdm(iterable: Iterable[Any], **_: Any) -> Iterable[Any]:
        return iterable


VALID_ROLES = {"main", "support", "object"}
ALL_METRICS = {
    "clip_t",
    "main_ds",
    "supp_ds",
    "obj_p",
    "entity_comp",
    "aes",
}


@dataclass(frozen=True)
class RequiredEntity:
    entity_id: str
    role: str
    query: str


@dataclass(frozen=True)
class Scene:
    story_id: str
    scene_id: str
    caption: str
    images: dict[str, Path]
    entities: tuple[RequiredEntity, ...]


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "unnamed"


def json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def finite_mean(values: Iterable[float | None]) -> float | None:
    kept = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return mean(kept) if kept else None


def load_manifest(path: Path, allow_missing_images: bool = False) -> tuple[list[str], list[Scene]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("manifest.schema_version must be 1")
    methods = raw.get("methods")
    if not isinstance(methods, list) or not methods or len(set(methods)) != len(methods):
        raise ValueError("manifest.methods must be a non-empty list of unique names")

    scenes: list[Scene] = []
    seen_scene_keys: set[tuple[str, str]] = set()
    root = path.parent
    for story in raw.get("stories", []):
        story_id = str(story.get("story_id", "")).strip()
        if not story_id:
            raise ValueError("Every story requires a non-empty story_id")
        for scene_raw in story.get("scenes", []):
            scene_id = str(scene_raw.get("scene_id", "")).strip()
            key = (story_id, scene_id)
            if not scene_id or key in seen_scene_keys:
                raise ValueError(f"Missing or duplicate scene key: {key}")
            seen_scene_keys.add(key)
            caption = str(scene_raw.get("caption", "")).strip()
            if not caption:
                raise ValueError(f"{key}: caption cannot be empty")
            image_map = scene_raw.get("images", {})
            unknown = set(image_map) - set(methods)
            if unknown:
                raise ValueError(f"{key}: images contain unknown methods: {sorted(unknown)}")
            images: dict[str, Path] = {}
            for method in methods:
                value = image_map.get(method)
                if not value:
                    if allow_missing_images:
                        continue
                    raise ValueError(f"{key}: no image path for method {method!r}")
                image_path = Path(value)
                if not image_path.is_absolute():
                    image_path = (root / image_path).resolve()
                if not image_path.is_file():
                    if allow_missing_images:
                        continue
                    raise FileNotFoundError(f"{key}, {method}: {image_path}")
                images[method] = image_path

            entities: list[RequiredEntity] = []
            entity_ids: set[str] = set()
            for entity_raw in scene_raw.get("entities", []):
                entity_id = str(entity_raw.get("entity_id", "")).strip()
                role = str(entity_raw.get("role", "")).strip().lower()
                query = str(entity_raw.get("query", "")).strip()
                if not entity_id or entity_id in entity_ids:
                    raise ValueError(f"{key}: missing or duplicate entity_id {entity_id!r}")
                if role not in VALID_ROLES:
                    raise ValueError(f"{key}/{entity_id}: role must be one of {sorted(VALID_ROLES)}")
                if not query:
                    raise ValueError(f"{key}/{entity_id}: query cannot be empty")
                entity_ids.add(entity_id)
                entities.append(RequiredEntity(entity_id, role, query))
            if not entities:
                raise ValueError(f"{key}: at least one required entity is needed")
            scenes.append(Scene(story_id, scene_id, caption, images, tuple(entities)))
    if not scenes:
        raise ValueError("Manifest contains no scenes")
    return [str(m) for m in methods], scenes


def select_target_scenes(
    methods: Sequence[str],
    scenes: Sequence[Scene],
    target_method: str | None,
) -> list[Scene]:
    """Fix the target set without taking the intersection of all methods."""
    if target_method is None:
        return list(scenes)
    if target_method not in methods:
        raise ValueError(
            f"--target-method {target_method!r} is not in manifest.methods: {list(methods)}"
        )
    selected = [scene for scene in scenes if target_method in scene.images]
    if not selected:
        raise ValueError(
            f"--target-method {target_method!r} has no available images in the manifest"
        )
    return selected


def image_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


class ClipTextScorer:
    def __init__(self, device: str, model_id: str, cache_dir: str | None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        self.model = CLIPModel.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            use_safetensors=True,
        ).to(device).eval()
        self.max_text_length = self.model.config.text_config.max_position_embeddings

    def __call__(self, image: Image.Image, text: str) -> float:
        inputs = self.processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_text_length,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
            image_features = outputs.image_embeds
            text_features = outputs.text_embeds
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            return float((image_features * text_features).sum().item())


class AestheticScorer:
    def __init__(self, device: str, checkpoint: Path, cache_dir: str | None):
        import open_clip
        import torch
        from torch import nn

        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"AES checkpoint not found: {checkpoint}. "
                "Download sac+logos+ava1-l14-linearMSE.pth first."
            )
        self.torch = torch
        self.device = device
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", cache_dir=cache_dir
        )
        self.clip_model = self.clip_model.to(device).eval()
        self.predictor = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {str(k).removeprefix("layers."): v for k, v in state.items()}
        self.predictor.load_state_dict(state, strict=True)
        self.predictor = self.predictor.to(device).eval()

    def __call__(self, image: Image.Image) -> float:
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            features = self.clip_model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)
            return float(self.predictor(features.float()).squeeze().item())


@dataclass
class Detection:
    entity: RequiredEntity
    score: float
    box: tuple[float, float, float, float] | None

    @property
    def present(self) -> bool:
        return self.box is not None


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


class GroundingDinoDetector:
    """Run one referring expression per entity and enforce one-to-one boxes."""

    def __init__(
        self,
        device: str,
        model_id: str,
        cache_dir: str | None,
        box_threshold: float,
        text_threshold: float,
        max_candidates: int,
        duplicate_iou: float,
    ):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, cache_dir=cache_dir
        ).to(device).eval()
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_candidates = max_candidates
        self.duplicate_iou = duplicate_iou

    def _query(self, image: Image.Image, query: str) -> list[tuple[float, tuple[float, ...]]]:
        prompt = query.rstrip(" .") + "."
        inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.inference_mode():
            outputs = self.model(**inputs)

        post_process = self.processor.post_process_grounded_object_detection
        threshold_parameter = (
            "threshold"
            if "threshold" in inspect.signature(post_process).parameters
            else "box_threshold"
        )
        result = post_process(
            outputs=outputs,
            input_ids=inputs["input_ids"],
            text_threshold=self.text_threshold,
            target_sizes=[(image.height, image.width)],
            **{threshold_parameter: self.box_threshold},
        )[0]
        candidates = [
            (float(score), tuple(float(x) for x in box.tolist()))
            for score, box in zip(result["scores"], result["boxes"])
        ]
        return sorted(candidates, reverse=True)[: self.max_candidates]

    def __call__(self, image: Image.Image, entities: Sequence[RequiredEntity]) -> list[Detection]:
        from scipy.optimize import linear_sum_assignment

        per_entity = [self._query(image, entity.query) for entity in entities]
        clusters: list[list[tuple[int, float, tuple[float, ...]]]] = []
        for entity_index, candidates in enumerate(per_entity):
            for score, box in candidates:
                target = None
                for cluster in clusters:
                    representative = max(cluster, key=lambda item: item[1])[2]
                    if box_iou(box, representative) >= self.duplicate_iou:
                        target = cluster
                        break
                if target is None:
                    target = []
                    clusters.append(target)
                target.append((entity_index, score, box))

        if not clusters:
            return [Detection(entity, 0.0, None) for entity in entities]
        scores = np.zeros((len(entities), len(clusters)), dtype=np.float64)
        boxes: dict[tuple[int, int], tuple[float, ...]] = {}
        for cluster_index, cluster in enumerate(clusters):
            for entity_index, score, box in cluster:
                if score > scores[entity_index, cluster_index]:
                    scores[entity_index, cluster_index] = score
                    boxes[(entity_index, cluster_index)] = box
        rows, cols = linear_sum_assignment(-scores)
        assigned: dict[int, tuple[float, tuple[float, ...]]] = {}
        for row, col in zip(rows.tolist(), cols.tolist()):
            if scores[row, col] > 0:
                assigned[row] = (float(scores[row, col]), boxes[(row, col)])
        return [
            Detection(entity, *assigned[index]) if index in assigned else Detection(entity, 0.0, None)
            for index, entity in enumerate(entities)
        ]


class DreamSimScorer:
    def __init__(self, device: str, cache_dir: str | None):
        import torch
        from dreamsim import dreamsim

        self.torch = torch
        self.device = device
        kwargs = {"pretrained": True, "device": device}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self.model, self.preprocess = dreamsim(**kwargs)
        self.model.eval()

    def similarity(self, a: Image.Image, b: Image.Image) -> float:
        ta = self.preprocess(a).to(self.device)
        tb = self.preprocess(b).to(self.device)
        with self.torch.inference_mode():
            distance = float(self.model(ta, tb).reshape(-1)[0].item())
        return 1.0 - distance


def expanded_crop(image: Image.Image, box: Sequence[float], margin: float) -> Image.Image:
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    x1 = max(0, x1 - width * margin)
    y1 = max(0, y1 - height * margin)
    x2 = min(image.width, x2 + width * margin)
    y2 = min(image.height, y2 + height * margin)
    return image.crop((round(x1), round(y1), round(x2), round(y2)))


def metric_requested(requested: set[str], *names: str) -> bool:
    return any(name in requested for name in names)


def bootstrap_ci(
    values: Sequence[float],
    repetitions: int,
    seed: int,
) -> tuple[float | None, float | None]:
    if not values or repetitions <= 0:
        return None, None
    rng = random.Random(seed)
    estimates = [
        mean(rng.choices(values, k=len(values)))
        for _ in range(repetitions)
    ]
    estimates.sort()
    lo = estimates[int(0.025 * (repetitions - 1))]
    hi = estimates[int(0.975 * (repetitions - 1))]
    return lo, hi


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args: argparse.Namespace) -> None:
    manifest_path = Path(args.manifest).resolve()
    methods, scenes = load_manifest(manifest_path, args.allow_missing_images)
    scenes = select_target_scenes(methods, scenes, args.target_method)
    requested = set(args.metrics)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    if args.validate_only:
        availability = {
            method: sum(method in scene.images for scene in scenes)
            for method in methods
        }
        print(f"Manifest is valid: {len(methods)} methods, {len(scenes)} target scenes")
        if args.target_method:
            print(f"Target scenes selected by available images from: {args.target_method}")
        for method in methods:
            print(f"  {method}: {availability[method]}/{len(scenes)} available")
        return

    cache_dir = str(Path(args.cache_dir).resolve()) if args.cache_dir else None
    clip = (
        ClipTextScorer(args.device, args.clip_model, cache_dir)
        if "clip_t" in requested
        else None
    )
    aes = (
        AestheticScorer(args.device, Path(args.aes_checkpoint), cache_dir)
        if "aes" in requested
        else None
    )
    detector = (
        GroundingDinoDetector(
            args.device,
            args.detector_model,
            cache_dir,
            args.box_threshold,
            args.text_threshold,
            args.max_detection_candidates,
            args.duplicate_iou,
        )
        if metric_requested(requested, "main_ds", "supp_ds", "obj_p", "entity_comp")
        else None
    )
    dreamsim = (
        DreamSimScorer(args.device, cache_dir)
        if metric_requested(requested, "main_ds", "supp_ds")
        else None
    )

    scene_rows: list[dict[str, Any]] = []
    detection_rows: list[dict[str, Any]] = []
    crop_paths: dict[tuple[str, str, str, str], Path | None] = {}
    entity_roles: dict[tuple[str, str], str] = {}
    entity_expected_scenes: dict[tuple[str, str], set[str]] = defaultdict(set)
    available_scene_ids: dict[tuple[str, str], set[str]] = defaultdict(set)

    # Entity occurrence comes from the fixed target set, not from the subset
    # of methods that happen to have an image for a scene.
    for scene in scenes:
        for method in methods:
            if method in scene.images:
                available_scene_ids[(method, scene.story_id)].add(scene.scene_id)
        for entity in scene.entities:
            entity_key = (scene.story_id, entity.entity_id)
            old_role = entity_roles.setdefault(entity_key, entity.role)
            if old_role != entity.role:
                raise ValueError(
                    f"{entity_key}: role changes from {old_role!r} to {entity.role!r}"
                )
            entity_expected_scenes[entity_key].add(scene.scene_id)

    jobs = [(method, scene) for method in methods for scene in scenes if method in scene.images]
    for method, scene in tqdm(jobs, desc="Per-image metrics"):
        image = image_rgb(scene.images[method])
        row: dict[str, Any] = {
            "method": method,
            "story_id": scene.story_id,
            "scene_id": scene.scene_id,
            "image_path": str(scene.images[method]),
            "clip_t": clip(image, scene.caption) if clip else None,
            "aes": aes(image) if aes else None,
            "obj_p": None,
            "entity_comp": None,
        }
        detections = detector(image, scene.entities) if detector else []
        if detections:
            object_detections = [d for d in detections if d.entity.role == "object"]
            if "obj_p" in requested:
                row["obj_p"] = (
                    sum(d.present for d in object_detections) / len(object_detections)
                    if object_detections
                    else None
                )
            if "entity_comp" in requested:
                row["entity_comp"] = sum(d.present for d in detections) / len(detections)
            for detection in detections:
                entity = detection.entity
                crop_path: Path | None = None
                if detection.box is not None and entity.role in {"main", "support"}:
                    crop = expanded_crop(image, detection.box, args.crop_margin)
                    crop_path = (
                        output
                        / "crops"
                        / safe_name(method)
                        / safe_name(scene.story_id)
                        / safe_name(scene.scene_id)
                        / f"{safe_name(entity.entity_id)}.jpg"
                    )
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    crop.save(crop_path, quality=95)
                crop_paths[(method, scene.story_id, scene.scene_id, entity.entity_id)] = crop_path
                detection_rows.append(
                    {
                        "method": method,
                        "story_id": scene.story_id,
                        "scene_id": scene.scene_id,
                        "entity_id": entity.entity_id,
                        "role": entity.role,
                        "query": entity.query,
                        "present": int(detection.present),
                        "score": detection.score,
                        "box_xyxy": json.dumps(detection.box) if detection.box else "",
                        "crop_path": str(crop_path) if crop_path else "",
                    }
                )
        scene_rows.append(row)

    ds_entity_rows: list[dict[str, Any]] = []
    ds_by_story_method_role: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    if dreamsim:
        for method in methods:
            for (story_id, entity_id), expected in sorted(entity_expected_scenes.items()):
                role = entity_roles[(story_id, entity_id)]
                if role not in {"main", "support"}:
                    continue
                # A missing method image is excluded. If the image exists but
                # the entity is not detected, that pair remains valid and gets
                # score 0 so detector failures cannot inflate DS.
                scene_ids = sorted(
                    expected & available_scene_ids.get((method, story_id), set())
                )
                if len(scene_ids) < 2:
                    continue
                pair_scores: list[float] = []
                undetected_pairs = 0
                for i, scene_a in enumerate(scene_ids):
                    for scene_b in scene_ids[i + 1 :]:
                        path_a = crop_paths.get((method, story_id, scene_a, entity_id))
                        path_b = crop_paths.get((method, story_id, scene_b, entity_id))
                        if path_a is None or path_b is None:
                            pair_scores.append(0.0)
                            undetected_pairs += 1
                        else:
                            pair_scores.append(
                                dreamsim.similarity(image_rgb(path_a), image_rgb(path_b))
                            )
                entity_score = mean(pair_scores)
                ds_by_story_method_role[(method, story_id, role)].append(entity_score)
                ds_entity_rows.append(
                    {
                        "method": method,
                        "story_id": story_id,
                        "entity_id": entity_id,
                        "role": role,
                        "expected_scenes": len(scene_ids),
                        "pair_count": len(pair_scores),
                        "undetected_pair_count": undetected_pairs,
                        "ds": entity_score,
                    }
                )

    per_story: list[dict[str, Any]] = []
    grouped_scenes: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in scene_rows:
        grouped_scenes[(row["method"], row["story_id"])].append(row)
    for (method, story_id), rows in sorted(grouped_scenes.items()):
        per_story.append(
            {
                "method": method,
                "story_id": story_id,
                "scene_count": len(rows),
                "clip_t": finite_mean(r["clip_t"] for r in rows),
                "main_ds": finite_mean(ds_by_story_method_role.get((method, story_id, "main"), [])),
                "supp_ds": finite_mean(ds_by_story_method_role.get((method, story_id, "support"), [])),
                "obj_p": finite_mean(r["obj_p"] for r in rows),
                "entity_comp": finite_mean(r["entity_comp"] for r in rows),
                "aes": finite_mean(r["aes"] for r in rows),
            }
        )

    summary_rows: list[dict[str, Any]] = []
    paper_rows: list[dict[str, Any]] = []
    for method in methods:
        method_stories = [r for r in per_story if r["method"] == method]
        available_count = sum(method in scene.images for scene in scenes)
        main_pair_count = sum(
            int(r["pair_count"])
            for r in ds_entity_rows
            if r["method"] == method and r["role"] == "main"
        )
        supp_pair_count = sum(
            int(r["pair_count"])
            for r in ds_entity_rows
            if r["method"] == method and r["role"] == "support"
        )
        paper_row: dict[str, Any] = {
            "method": method,
            "target_scenes": len(scenes),
            "available_scenes": available_count,
            "availability_rate": available_count / len(scenes),
            "main_ds_pairs": main_pair_count,
            "supp_ds_pairs": supp_pair_count,
        }
        for metric in ["clip_t", "main_ds", "supp_ds", "obj_p", "entity_comp", "aes"]:
            values = [
                float(r[metric])
                for r in method_stories
                if r[metric] is not None and math.isfinite(float(r[metric]))
            ]
            metric_mean = finite_mean(values)
            lo, hi = bootstrap_ci(
                values,
                args.bootstrap_repetitions,
                args.bootstrap_seed,
            )
            summary_rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "mean": metric_mean,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "story_count": len(values),
                    "target_scene_count": len(scenes),
                    "available_scene_count": available_count,
                    "valid_pair_count": (
                        main_pair_count
                        if metric == "main_ds"
                        else supp_pair_count
                        if metric == "supp_ds"
                        else None
                    ),
                }
            )
            paper_row[metric] = metric_mean
        paper_rows.append(paper_row)

    write_csv(
        output / "scene_metrics.csv",
        scene_rows,
        ["method", "story_id", "scene_id", "image_path", "clip_t", "obj_p", "entity_comp", "aes"],
    )
    write_csv(
        output / "detections.csv",
        detection_rows,
        [
            "method", "story_id", "scene_id", "entity_id", "role", "query",
            "present", "score", "box_xyxy", "crop_path",
        ],
    )
    write_csv(
        output / "entity_ds.csv",
        ds_entity_rows,
        [
            "method", "story_id", "entity_id", "role", "expected_scenes",
            "pair_count", "undetected_pair_count", "ds",
        ],
    )
    write_csv(
        output / "story_metrics.csv",
        per_story,
        ["method", "story_id", "scene_count", "clip_t", "main_ds", "supp_ds", "obj_p", "entity_comp", "aes"],
    )
    write_csv(
        output / "summary_with_ci.csv",
        summary_rows,
        [
            "method", "metric", "mean", "ci95_low", "ci95_high",
            "story_count", "target_scene_count", "available_scene_count",
            "valid_pair_count",
        ],
    )
    write_csv(
        output / "paper_table.csv",
        paper_rows,
        [
            "method", "target_scenes", "available_scenes", "availability_rate",
            "main_ds_pairs", "supp_ds_pairs",
            "clip_t", "main_ds", "supp_ds", "obj_p", "entity_comp", "aes",
        ],
    )
    json_dump(
        output / "run_metadata.json",
        {
            "manifest": str(manifest_path),
            "methods": methods,
            "target_method": args.target_method,
            "target_scene_count": len(scenes),
            "available_scene_count_by_method": {
                method: sum(method in scene.images for scene in scenes)
                for method in methods
            },
            "requested_metrics": sorted(requested),
            "device": args.device,
            "models": {
                "clip": args.clip_model,
                "detector": args.detector_model,
                "dreamsim": "dreamsim default pretrained model",
                "aes_checkpoint": str(Path(args.aes_checkpoint).resolve()),
            },
            "thresholds": {
                "box": args.box_threshold,
                "text": args.text_threshold,
                "duplicate_iou": args.duplicate_iou,
            },
            "missing_image_policy": "skip the missing method image; do not add a zero",
            "missing_detection_policy": (
                "presence=0; an available-image DS pair with an undetected entity=0"
            ),
            "aggregation": "scene -> story macro average -> dataset macro average",
        },
    )
    print(f"Finished. Paper-ready means: {output / 'paper_table.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--metrics", nargs="+", choices=sorted(ALL_METRICS), default=sorted(ALL_METRICS))
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--allow-missing-images", action="store_true")
    parser.add_argument(
        "--target-method",
        default=None,
        help=(
            "Define the fixed target set using scenes where this method has an "
            "available image. Other methods may be missing and are evaluated "
            "only on their available images within that fixed set."
        ),
    )
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch16")
    parser.add_argument("--detector-model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--aes-checkpoint", default="weights/sac+logos+ava1-l14-linearMSE.pth")
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--duplicate-iou", type=float, default=0.70)
    parser.add_argument("--max-detection-candidates", type=int, default=5)
    parser.add_argument("--crop-margin", type=float, default=0.10)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=2027)
    args = parser.parse_args()
    if not (0 <= args.box_threshold <= 1 and 0 <= args.text_threshold <= 1):
        parser.error("Detection thresholds must be between 0 and 1")
    if not (0 <= args.duplicate_iou <= 1):
        parser.error("--duplicate-iou must be between 0 and 1")
    if args.max_detection_candidates < 1:
        parser.error("--max-detection-candidates must be >= 1")
    if args.crop_margin < 0:
        parser.error("--crop-margin must be non-negative")
    return args


if __name__ == "__main__":
    evaluate(parse_args())