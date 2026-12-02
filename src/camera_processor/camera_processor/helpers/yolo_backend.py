import ast
import ctypes
import ctypes.util
import os
import platform
from pathlib import Path
from typing import Any, List, Optional, Tuple


class CpuOnnxYolo:
    backend_name = "ONNX Runtime CPU"

    def __init__(self, model: Any) -> None:
        self._model = model

    def __call__(self, source: Any, **kwargs: Any) -> Any:
        kwargs["device"] = "cpu"
        return self._model(source, **kwargs)


def is_jetson() -> bool:
    return (
        platform.machine().lower() in {"aarch64", "arm64"}
        and Path("/etc/nv_tegra_release").is_file()
    )


def load_yolo_model(model_path: str, task: str) -> Any:
    if is_jetson():
        engine_dir = Path(
            os.environ.get(
                "CAMERA_TENSORRT_ENGINE_DIR",
                str(Path.cwd() / ".cache" / "tensorrt"),
            )
        )
        return TensorRTYolo(model_path, task, engine_dir)

    from ultralytics import YOLO

    return CpuOnnxYolo(YOLO(model_path, task=task))


class TensorRTYolo:
    backend_name = "TensorRT FP16"

    def __init__(self, model_path: str, task: str, engine_dir: Path) -> None:
        import numpy as np
        import onnxruntime as ort
        import tensorrt as trt
        import torch
        from ultralytics.data.augment import LetterBox
        from ultralytics.engine.results import Results
        from ultralytics.utils import ops
        from ultralytics.utils.nms import non_max_suppression

        self._np = np
        self._torch = torch
        self._letterbox_type = LetterBox
        self._results_type = Results
        self._ops = ops
        self._non_max_suppression = non_max_suppression
        self.task = task

        metadata_session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        metadata = metadata_session.get_modelmeta().custom_metadata_map
        del metadata_session

        if metadata.get("task", task) != task:
            raise ValueError(
                f"Expected a {task} model, but {model_path} metadata declares "
                f"{metadata.get('task')!r}."
            )
        try:
            names = ast.literal_eval(metadata["names"])
        except (KeyError, ValueError, SyntaxError) as exc:
            raise ValueError(
                f"Could not read class names from ONNX metadata: {model_path}"
            ) from exc
        if not isinstance(names, dict):
            raise ValueError(
                f"Invalid class names in ONNX metadata: {model_path}"
            )
        self.names = names

        self.end2end = metadata.get("end2end", "False").lower() == "true"
        self.kpt_shape: Optional[Tuple[int, ...]] = None
        if task == "pose":
            try:
                self.kpt_shape = tuple(ast.literal_eval(metadata["kpt_shape"]))
            except (KeyError, ValueError, SyntaxError) as exc:
                raise ValueError(
                    "Could not read keypoint shape from ONNX metadata: "
                    f"{model_path}"
                ) from exc

        engine_path = engine_dir / f"{Path(model_path).stem}_fp16.engine"
        if not engine_path.is_file():
            raise FileNotFoundError(
                f"TensorRT engine not found: {engine_path}. "
                "Build the matching FP16 engine on this Jetson first."
            )

        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        self._engine = runtime.deserialize_cuda_engine(
            engine_path.read_bytes()
        )
        if self._engine is None:
            raise RuntimeError(
                f"TensorRT could not load engine: {engine_path}"
            )
        self._runtime = runtime
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError(
                f"Could not create TensorRT context: {engine_path}"
            )

        inputs = []
        outputs = []
        for index in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(index)
            mode = self._engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                inputs.append(name)
            else:
                outputs.append(name)
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(
                "Expected a TensorRT engine with exactly one input "
                "and one output."
            )
        self._input_name, self._output_name = inputs[0], outputs[0]

        self._input_shape = tuple(
            int(dim) for dim in self._engine.get_tensor_shape(self._input_name)
        )
        if (
            len(self._input_shape) != 4
            or self._input_shape[0] != 1
            or self._input_shape[1] != 3
            or any(dim <= 0 for dim in self._input_shape)
        ):
            raise RuntimeError(
                f"Expected a static [1, 3, height, width] input, got "
                f"{self._input_shape}."
            )
        if not self._context.set_input_shape(
            self._input_name, self._input_shape
        ):
            raise RuntimeError(
                f"TensorRT rejected input shape {self._input_shape}."
            )

        self._output_shape = tuple(
            int(dim)
            for dim in self._context.get_tensor_shape(self._output_name)
        )
        if not self._output_shape or any(
            dim <= 0 for dim in self._output_shape
        ):
            raise RuntimeError(
                f"Invalid TensorRT output shape: {self._output_shape}"
            )

        self._input_host = np.empty(
            self._input_shape,
            dtype=trt.nptype(self._engine.get_tensor_dtype(self._input_name)),
        )
        self._output_host = np.empty(
            self._output_shape,
            dtype=trt.nptype(self._engine.get_tensor_dtype(self._output_name)),
        )
        self._cuda = self._load_cuda_runtime()
        self._input_device = ctypes.c_void_p()
        self._output_device = ctypes.c_void_p()
        try:
            self._check_cuda(
                self._cuda.cudaMalloc(
                    ctypes.byref(self._input_device), self._input_host.nbytes
                ),
                "allocate input buffer",
            )
            self._check_cuda(
                self._cuda.cudaMalloc(
                    ctypes.byref(self._output_device), self._output_host.nbytes
                ),
                "allocate output buffer",
            )
            if not self._context.set_tensor_address(
                self._input_name, self._input_device.value
            ):
                raise RuntimeError(
                    "TensorRT rejected the input buffer address."
                )
            if not self._context.set_tensor_address(
                self._output_name, self._output_device.value
            ):
                raise RuntimeError(
                    "TensorRT rejected the output buffer address."
                )
        except Exception:
            if self._input_device.value:
                self._cuda.cudaFree(self._input_device)
            if self._output_device.value:
                self._cuda.cudaFree(self._output_device)
            raise

    @staticmethod
    def _load_cuda_runtime() -> Any:
        library = ctypes.util.find_library("cudart")
        if library is None:
            raise RuntimeError("CUDA runtime library cudart was not found.")

        cuda = ctypes.CDLL(library)
        cuda.cudaMalloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
        ]
        cuda.cudaMalloc.restype = ctypes.c_int
        cuda.cudaFree.argtypes = [ctypes.c_void_p]
        cuda.cudaFree.restype = ctypes.c_int
        cuda.cudaMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        cuda.cudaMemcpy.restype = ctypes.c_int
        cuda.cudaDeviceSynchronize.argtypes = []
        cuda.cudaDeviceSynchronize.restype = ctypes.c_int
        cuda.cudaGetErrorString.argtypes = [ctypes.c_int]
        cuda.cudaGetErrorString.restype = ctypes.c_char_p
        return cuda

    def _check_cuda(self, status: int, operation: str) -> None:
        if status != 0:
            message = self._cuda.cudaGetErrorString(status).decode(
                "utf-8", errors="replace"
            )
            raise RuntimeError(f"CUDA failed to {operation}: {message}")

    def __call__(self, source: Any, **kwargs: Any) -> List[Any]:
        if not isinstance(source, self._np.ndarray) or source.ndim != 3:
            raise ValueError("TensorRT inference expects one HxWxC image.")
        if source.shape[2] != 3:
            raise ValueError(
                "TensorRT inference expects a three-channel image."
            )

        height, width = self._input_shape[2:]
        letterbox = self._letterbox_type(
            new_shape=(height, width),
            auto=False,
            stride=32,
        )
        image = letterbox(image=source)
        image = image[..., ::-1].transpose(2, 0, 1)
        self._input_host[...] = self._np.ascontiguousarray(
            image[None],
            dtype=self._input_host.dtype,
        )
        self._input_host /= 255.0

        self._check_cuda(
            self._cuda.cudaMemcpy(
                self._input_device,
                ctypes.c_void_p(self._input_host.ctypes.data),
                self._input_host.nbytes,
                1,
            ),
            "copy input to GPU",
        )
        if not self._context.execute_async_v3(stream_handle=0):
            raise RuntimeError("TensorRT inference execution failed.")
        self._check_cuda(
            self._cuda.cudaDeviceSynchronize(),
            "synchronize inference",
        )
        self._check_cuda(
            self._cuda.cudaMemcpy(
                ctypes.c_void_p(self._output_host.ctypes.data),
                self._output_device,
                self._output_host.nbytes,
                2,
            ),
            "copy output from GPU",
        )

        predictions = self._torch.from_numpy(
            self._output_host.astype(self._np.float32, copy=True)
        )
        detections = self._non_max_suppression(
            predictions,
            conf_thres=float(kwargs.get("conf", 0.25)),
            iou_thres=float(kwargs.get("iou", 0.5)),
            classes=kwargs.get("classes"),
            agnostic=bool(kwargs.get("agnostic_nms", False)),
            max_det=int(kwargs.get("max_det", 300)),
            nc=0 if self.task == "detect" else len(self.names),
            end2end=self.end2end,
        )

        results = []
        for prediction in detections:
            prediction = prediction.clone()
            if self.task == "pose":
                if self.kpt_shape is None:
                    raise RuntimeError(
                        "Pose model metadata has no keypoint shape."
                    )
                boxes = prediction[:, :6]
                keypoints = prediction[:, 6:].view(-1, *self.kpt_shape)
                boxes[:, :4] = self._ops.scale_boxes(
                    self._input_shape[2:],
                    boxes[:, :4],
                    source.shape[:2],
                )
                keypoints = self._ops.scale_coords(
                    self._input_shape[2:],
                    keypoints,
                    source.shape[:2],
                )
                results.append(
                    self._results_type(
                        orig_img=source,
                        path="",
                        names=self.names,
                        boxes=boxes,
                        keypoints=keypoints,
                    )
                )
            else:
                prediction[:, :4] = self._ops.scale_boxes(
                    self._input_shape[2:],
                    prediction[:, :4],
                    source.shape[:2],
                )
                results.append(
                    self._results_type(
                        orig_img=source,
                        path="",
                        names=self.names,
                        boxes=prediction,
                    )
                )
        return results
