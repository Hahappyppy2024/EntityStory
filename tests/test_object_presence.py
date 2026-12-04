from evaluation.object_presence import compute_object_presence


def test_object_presence_is_macro_averaged() -> None:
    matrix = {
        "S1": {"objects": ["lamp", "book"]},
        "S2": {"objects": ["red bag"]},
        "S3": {"objects": []},
    }
    detections = {
        "S1": {"detected_objects": ["lamp"]},
        "S2": {"detected_objects": ["bag"]},
        "S3": {"detected_objects": []},
    }

    result = compute_object_presence(matrix, detections)

    assert result["evaluated_scenes"] == 2
    assert result["overall_obj_p"] == 0.75
    assert result["per_scene_scores"]["S3"]["excluded_from_mean"] is True
