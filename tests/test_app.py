"""Application-level tests for Streamlit UI module imports, navigation, and all 7 sections."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

import app
from src.config import ProjectConfig


def test_app_module_exposes_seven_sections() -> None:
    assert len(app.SECTIONS) == 7
    assert app.SECTIONS == [
        "Overview",
        "Dataset Explorer",
        "CNN Architecture",
        "Training Dashboard",
        "Model Evaluation",
        "Image Prediction",
        "Model Information",
    ]


def test_get_checkpoint_if_available_returns_none_when_missing(tmp_path: Path) -> None:
    cfg = ProjectConfig(data_dir=tmp_path / "data", models_dir=tmp_path / "models", device="cpu")
    assert app.get_checkpoint_if_available(cfg) is None


def test_streamlit_app_navigates_all_seven_sections() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert "Image Classification with Convolutional Neural Networks" in at.title[0].value

    expected_titles = {
        "Overview": "Image Classification with Convolutional Neural Networks",
        "Dataset Explorer": "Dataset Explorer",
        "CNN Architecture": "CNN Architecture",
        "Training Dashboard": "Training Dashboard",
        "Model Evaluation": "Model Evaluation",
        "Image Prediction": "Image Prediction",
        "Model Information": "Model Information",
    }

    for section, expected_title in expected_titles.items():
        at.sidebar.radio[0].set_value(section).run()
        assert not at.exception, f"Exception in section {section}: {at.exception}"
        assert len(at.title) >= 1
        assert at.title[0].value == expected_title
