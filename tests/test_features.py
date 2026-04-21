from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from features import build_pipeline


def test_build_pipeline_has_fit():
    pipeline = build_pipeline()
    assert hasattr(pipeline, "fit")
    assert hasattr(pipeline, "predict")
