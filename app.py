"""KServe Open Inference Protocol v2 over HTTP for ONNX Model Zoo MNIST-12."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

MODEL = "mnist"
VERSION = "1"
SHA256 = "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd"
INPUT = {"name": "image", "datatype": "FP32", "shape": [1, 1, 28, 28]}
OUTPUT = {"name": "logits", "datatype": "FP32", "shape": [1, 10]}
METADATA = {"name": MODEL, "versions": [VERSION], "platform": "onnx_onnxv1",
            "inputs": [INPUT], "outputs": [OUTPUT]}
MAX_BODY = 1024 * 1024
FP32_MAX = float(np.finfo(np.float32).max)


def load_weights():
    data = Path(__file__).with_name("model").joinpath("mnist-12.onnx").read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise RuntimeError("Unexpected MNIST-12 weights")
    graph = onnx.load_model_from_string(data)
    onnx.checker.check_model(graph)
    return {t.name: onnx.numpy_helper.to_array(t) for t in graph.graph.initializer}


weights = load_weights()


def block(x, kernel, bias, pool):
    """5x5 SAME_UPPER convolution, bias, ReLU and non-overlapping MaxPool."""
    patches = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, ((0, 0), (2, 2), (2, 2))), (5, 5), axis=(1, 2)
    )
    channels, h, w = patches.shape[:3]
    rows = patches.transpose(1, 2, 0, 3, 4).reshape(h * w, channels * 25)
    features = kernel.reshape(len(kernel), -1) @ rows.T
    activations = np.maximum(features.reshape(-1, h, w) + bias, 0)
    # ONNX ceil_mode=0 drops trailing pixels for the second 14x14 -> 4x4 pool.
    ph, pw = h // pool, w // pool
    cropped = activations[:, :ph * pool, :pw * pool]
    return cropped.reshape(-1, ph, pool, pw, pool).max(axis=(2, 4))


def predict(values):
    w = weights
    x = np.asarray(values, dtype=np.float32).reshape(1, 28, 28)
    with np.errstate(over="ignore", invalid="ignore"):
        x = block(x, w["Parameter5"], w["Parameter6"], 2)
        x = block(x, w["Parameter87"], w["Parameter88"], 3)
        y = x.reshape(1, 256) @ w["Parameter193"].reshape(256, 10) + w["Parameter194"]
    if not np.isfinite(y).all():
        raise ValueError("FP32 overflow during inference")
    return y.ravel().tolist()


# No request is accepted until every worker has loaded and exercised the graph.
predict([0.0] * 784)
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.exception_handler(HTTPException)
async def http_error(request, exc):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code,
                        headers=exc.headers)


@app.get("/v2")
@app.get("/v2/")
async def server():
    return {"name": MODEL, "version": "1.0", "extensions": ["model_repository"]}


@app.get("/v2/health/live")
async def live():
    return {"live": True}


@app.get("/v2/health/ready")
async def ready():
    return {"ready": True, "live": True}


@app.get("/v2/models")
async def models():
    return {"models": [METADATA]}


@app.post("/v2/repository/index")
@app.get("/v2/repository/index")
async def index():
    return [{"name": MODEL, "version": VERSION, "state": "READY"}]


def check_model(name, version):
    if name != MODEL or version != VERSION:
        raise HTTPException(404, "Unknown model or version")


@app.get("/v2/models/{name}")
async def metadata(name: str):
    return await version_metadata(name, VERSION)


@app.get("/v2/models/{name}/versions/{version}")
async def version_metadata(name: str, version: str):
    check_model(name, version)
    return METADATA


@app.get("/v2/models/{name}/ready")
async def model_ready(name: str):
    return await version_ready(name, VERSION)


@app.get("/v2/models/{name}/versions/{version}/ready")
async def version_ready(name: str, version: str):
    check_model(name, version)
    return {"name": MODEL, "ready": True}


def validate_parameters(obj):
    params = obj.get("parameters", {})
    if not isinstance(params, dict) or any(
        type(v) not in (int, float, str, bool) or
        (type(v) is float and not math.isfinite(v)) for v in params.values()
    ):
        raise ValueError("Expected parameters with scalar values")


def flatten(data, dims):
    if not dims:
        if type(data) not in (int, float) or not -FP32_MAX <= data <= FP32_MAX:
            raise ValueError("Expected finite FP32 pixels")
        yield data
        return
    if not isinstance(data, list) or len(data) != dims[0]:
        raise ValueError("Input data does not match shape")
    for item in data:
        yield from flatten(item, dims[1:])


def validate(payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")
    if "id" in payload:
        if not isinstance(payload["id"], str):
            raise ValueError("Expected a string id")
        payload["id"].encode("utf-8")
    validate_parameters(payload)
    tensors = payload.get("inputs")
    if not isinstance(tensors, list) or len(tensors) != 1 or not isinstance(tensors[0], dict):
        raise ValueError("Expected one input tensor")
    tensor = tensors[0]
    validate_parameters(tensor)
    if tensor.get("name") != INPUT["name"] or tensor.get("datatype") != INPUT["datatype"]:
        raise ValueError("Expected input image of type FP32")
    shape = tensor.get("shape")
    if shape != INPUT["shape"] or any(type(d) is not int for d in shape):
        raise ValueError("Expected shape [1,1,28,28]")
    if "outputs" in payload:
        out = payload["outputs"]
        if (not isinstance(out, list) or len(out) != 1 or not isinstance(out[0], dict)
                or out[0].get("name") != OUTPUT["name"]):
            raise ValueError("Only output logits is available")
        validate_parameters(out[0])
    data = tensor.get("data")
    dims = [784] if isinstance(data, list) and len(data) == 784 else shape
    return list(flatten(data, dims))


def reject_constant(token):
    raise ValueError("Invalid JSON number")


async def read_json(request):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY:
            raise HTTPException(413, "Request exceeds 1 MiB")
        body.extend(chunk)
    try:
        return json.loads(body.decode("utf-8"), parse_constant=reject_constant)
    except (ValueError, RecursionError):
        raise HTTPException(400, "Invalid JSON") from None


@app.post("/v2/models/{name}/infer")
async def infer(name: str, request: Request):
    return await version_infer(name, VERSION, request)


@app.post("/v2/models/{name}/versions/{version}/infer")
async def version_infer(name: str, version: str, request: Request):
    check_model(name, version)
    payload = await read_json(request)
    try:
        logits = predict(validate(payload))
    except (ValueError, OverflowError) as error:
        raise HTTPException(400, str(error)) from None
    response = {"model_name": MODEL, "model_version": VERSION,
                "outputs": [{**OUTPUT, "data": logits}]}
    if "id" in payload:
        response["id"] = payload["id"]
    return JSONResponse(response)
