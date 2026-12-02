import sys
from types import SimpleNamespace

from camera_processor.helpers import yolo_backend


def test_is_jetson_requires_arm64_and_nvidia_release(monkeypatch):
    monkeypatch.setattr(yolo_backend.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(
        yolo_backend.Path,
        "is_file",
        lambda path: path.name == "nv_tegra_release",
    )

    assert yolo_backend.is_jetson()

    monkeypatch.setattr(yolo_backend.platform, "machine", lambda: "x86_64")
    assert not yolo_backend.is_jetson()


def test_cpu_backend_forces_onnx_inference_to_cpu():
    received = {}

    def predict(source, **kwargs):
        received["source"] = source
        received.update(kwargs)
        return ["result"]

    model = yolo_backend.CpuOnnxYolo(predict)

    assert model("frame", device="cuda", verbose=False) == ["result"]
    assert received == {
        "source": "frame",
        "device": "cpu",
        "verbose": False,
    }


def test_loader_selects_cpu_onnx_backend_off_jetson(monkeypatch):
    loaded = {}

    class FakeYolo:
        def __init__(self, model_path, task):
            loaded["model_path"] = model_path
            loaded["task"] = task

    monkeypatch.setattr(yolo_backend, "is_jetson", lambda: False)
    monkeypatch.setitem(
        sys.modules,
        "ultralytics",
        SimpleNamespace(YOLO=FakeYolo),
    )

    model = yolo_backend.load_yolo_model("best.onnx", "detect")

    assert isinstance(model, yolo_backend.CpuOnnxYolo)
    assert loaded == {"model_path": "best.onnx", "task": "detect"}


def test_loader_uses_configured_engine_directory_on_jetson(
    monkeypatch,
    tmp_path,
):
    loaded = {}

    class FakeTensorRTYolo:
        def __init__(self, model_path, task, engine_dir):
            loaded["model_path"] = model_path
            loaded["task"] = task
            loaded["engine_dir"] = engine_dir

    monkeypatch.setattr(yolo_backend, "is_jetson", lambda: True)
    monkeypatch.setattr(yolo_backend, "TensorRTYolo", FakeTensorRTYolo)
    monkeypatch.setenv("CAMERA_TENSORRT_ENGINE_DIR", str(tmp_path))

    model = yolo_backend.load_yolo_model("best.onnx", "detect")

    assert isinstance(model, FakeTensorRTYolo)
    assert loaded == {
        "model_path": "best.onnx",
        "task": "detect",
        "engine_dir": tmp_path,
    }
