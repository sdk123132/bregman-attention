"""LambdaFlow FastAPI 服务封装。"""
import asyncio
from typing import List, Dict, Any, Optional

import torch
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from lambda_flow.inference import LambdaFlowInference
from lambda_flow.core.config import LambdaFlowConfig

app = FastAPI(title="Λ-Flow API", version="1.1.0")

# ============================================================================
# Global Model Cache
# ============================================================================

_model_cache: Dict[str, LambdaFlowInference] = {}
_default_checkpoint = "lambda_0.1_checkpoint.pt"


def _get_inference(checkpoint: Optional[str] = None, device: str = "auto") -> LambdaFlowInference:
    """获取推理实例，支持缓存。"""
    ckpt = checkpoint or _default_checkpoint
    cache_key = f"{ckpt}_{device}"
    if cache_key not in _model_cache:
        try:
            _model_cache[cache_key] = LambdaFlowInference(ckpt, device=device)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to load model {ckpt}: {str(exc)}",
            )
    return _model_cache[cache_key]


# ============================================================================
# Pydantic Schemas
# ============================================================================

class PredictRequest(BaseModel):
    text: str = Field(..., description="输入文本", max_length=4096)
    lambda_scale: float = 0.1
    checkpoint: str = _default_checkpoint
    device: str = "auto"


class PredictResponse(BaseModel):
    next_token_probs: Dict[str, float]
    perplexity: float
    uncertainty_map: List[Dict[str, Any]]
    ood_score: float
    hallucination_risk: str


class DetectRequest(BaseModel):
    texts: List[str] = Field(..., description="待检测文本列表", max_length=64)
    signal_type: str = "auto"
    checkpoint: str = _default_checkpoint
    device: str = "auto"
    max_text_length: int = 512


class DetectResponse(BaseModel):
    results: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str


class ModelInfoResponse(BaseModel):
    checkpoint_path: str
    lambda_scale: float
    num_layers: int
    num_params: int
    sparse_strategy: str
    device: str
    model_class: str


# ============================================================================
# Endpoints
# ============================================================================

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """对输入文本进行预测并返回 next_token 概率、PPL、不确定性图、OOD 分数和幻觉风险。"""
    try:
        inference = _get_inference(request.checkpoint, request.device)
    except HTTPException:
        raise

    if len(request.text) > 4096:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Input text too long (max 4096 chars).",
        )

    try:
        loop = asyncio.get_event_loop()

        # 执行推理（在线程池中运行 CPU/GPU 密集型任务）
        outputs = await loop.run_in_executor(None, inference._run, request.text)

        # next_token_probs：最后一个位置的 top-10 概率
        logits = outputs["logits"]  # [1, S, V]
        last_logits = logits[0, -1, :]  # [V]
        probs = torch.softmax(last_logits, dim=-1)
        top_k = torch.topk(probs, k=10)
        next_token_probs = {
            inference.tokenizer.decode([idx.item()]): val.item()
            for idx, val in zip(top_k.indices, top_k.values)
        }

        # PPL
        loss = outputs["loss"]
        ppl = torch.exp(loss).item() if loss is not None else 0.0

        # 不确定性图
        uncertainty_map = await loop.run_in_executor(
            None, inference.get_uncertainty_map, request.text
        )
        layers_list = uncertainty_map.get("layers", [])

        # OOD 分数
        ood_result = await loop.run_in_executor(
            None, inference.get_ood_score, request.text, "auto"
        )
        ood_score = ood_result["ood_score"]

        # 幻觉风险
        hallucination_risk = await loop.run_in_executor(
            None, inference.get_hallucination_risk, request.text
        )

        return PredictResponse(
            next_token_probs=next_token_probs,
            perplexity=ppl,
            uncertainty_map=layers_list,
            ood_score=ood_score,
            hallucination_risk=hallucination_risk,
        )

    except torch.cuda.OutOfMemoryError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GPU OOM. Please reduce input length or try again later.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(exc)}",
        )


@app.post("/detect", response_model=DetectResponse)
async def detect(request: DetectRequest):
    """批量 OOD 检测。返回每条文本的 OOD 分数、风险等级、信号分解。"""
    try:
        inference = _get_inference(request.checkpoint, request.device)
    except HTTPException:
        raise

    if len(request.texts) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty text list.",
        )

    if len(request.texts) > 64:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Too many texts (max 64).",
        )

    try:
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            inference.batch_detect,
            request.texts,
            4,
            request.max_text_length,
        )
        return DetectResponse(results=results)

    except torch.cuda.OutOfMemoryError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GPU OOM. Please reduce batch size or input length.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Detection error: {str(exc)}",
        )


@app.get("/health", response_model=HealthResponse)
async def health():
    """服务健康检查。"""
    loaded = len(_model_cache) > 0
    device = "unknown"
    if loaded:
        # 取任意缓存模型的设备信息
        device = str(next(iter(_model_cache.values())).device)
    return HealthResponse(
        status="ok" if loaded else "initializing",
        model_loaded=loaded,
        device=device,
    )


@app.get("/model_info", response_model=ModelInfoResponse)
async def model_info(checkpoint: Optional[str] = None):
    """返回当前加载模型的信息（lambda_scale、层数、参数量、稀疏策略）。"""
    inference = _get_inference(checkpoint)
    info = inference.get_model_info()
    return ModelInfoResponse(**info)


# ============================================================================
# Startup
# ============================================================================

@app.on_event("startup")
async def load_default_model():
    """启动时预加载默认检查点。"""
    try:
        _get_inference(_default_checkpoint, "auto")
    except Exception as exc:
        # 启动失败不阻止服务启动，仅记录日志
        print(f"[WARNING] Failed to preload default model {_default_checkpoint}: {exc}")
