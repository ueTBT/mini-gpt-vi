"""FastAPI Server cung cấp API tương thích OpenAI (SSE Streaming) và phục vụ Web UI."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from serving.engine import (
    ConcurrencyLimitError,
    InferenceEngine,
    ServingConfig,
    UnknownModelError,
)
from serving.schemas import (
    AutoTuneInfo,
    AutoTuneRequest,
    AutoTuneResponse,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    ModelCard,
    ModelListResponse,
    NextTokenItem,
    NextTokenRequest,
    NextTokenResponse,
    UsageStats,
)

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


async def _bridge_sync_stream(
    sync_iter_factory: Callable[[], Iterator[dict[str, Any]]],
    formatter: Callable[[dict[str, Any]], str | None],
    stop_event: threading.Event,
) -> AsyncIterator[str]:
    """Chạy generator đồng bộ trên luồng worker và phát SSE qua ``asyncio.Queue``."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    def _worker() -> None:
        try:
            for item in sync_iter_factory():
                loop.call_soon_threadsafe(queue.put_nowait, ("item", item))
        except Exception as exc:  # noqa: BLE001
            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("end", None))

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    try:
        while True:
            kind, payload = await queue.get()
            if kind == "end":
                break
            if kind == "error":
                err = {"error": {"message": str(payload), "type": type(payload).__name__}}
                yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"
                break
            line = formatter(payload)
            if line:
                yield line
        yield "data: [DONE]\n\n"
    finally:
        stop_event.set()
        worker.join(timeout=2.0)


def _get_engine(request: Request) -> InferenceEngine:
    """Lấy ``InferenceEngine`` đã gắn vào ``app.state``."""
    engine: InferenceEngine | None = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Mô hình đang khởi tạo hoặc chưa sẵn sàng.")
    return engine


def _resolve_autotune_params(
    eng: InferenceEngine,
    prompt: str,
    mode: str,
    body: GenerateRequest | ChatCompletionRequest,
    *,
    default_category: str,
) -> tuple[int, bool, dict[str, Any], dict[str, Any] | None, AutoTuneInfo | None]:
    """Trả về ``(max_tokens, block_prompt_ngrams, decode_kwargs, at_dict, at_info)``."""
    max_tokens_val = body.max_new_tokens if isinstance(body, GenerateRequest) else body.max_tokens
    block_prompt_ngrams = getattr(body, "block_prompt_ngrams", False)
    decode_kwargs: dict[str, Any] = {
        "temperature": body.temperature,
        "top_k": body.top_k,
        "top_p": body.top_p,
        "min_p": body.min_p,
        "repetition_penalty": body.repetition_penalty,
        "no_repeat_ngram_size": body.no_repeat_ngram_size,
        "penalize_prompt": body.penalize_prompt,
        "candidate_category": default_category,
    }
    if not body.auto_tune:
        return max_tokens_val, block_prompt_ngrams, decode_kwargs, None, None

    at_dict = eng.recommend_autotune_for_prompt(prompt, mode=mode)
    decode_kwargs.update(
        {
            "temperature": at_dict["temperature"],
            "top_k": at_dict["top_k"],
            "top_p": at_dict["top_p"],
            "min_p": at_dict["min_p"],
            "repetition_penalty": at_dict["repetition_penalty"],
            "no_repeat_ngram_size": at_dict["no_repeat_ngram_size"],
            "penalize_prompt": at_dict["penalize_prompt"],
            "candidate_category": at_dict["category"],
        }
    )
    return (
        int(at_dict["max_tokens"]),
        bool(at_dict["block_prompt_ngrams"]),
        decode_kwargs,
        at_dict,
        AutoTuneInfo(**at_dict),
    )


def create_app(
    engine: InferenceEngine | None = None,
    config: ServingConfig | None = None,
    serve_static: bool | None = None,
) -> FastAPI:
    """Tạo thực thể FastAPI hoàn chỉnh cho cả chạy thực tế lẫn kiểm thử ``TestClient``."""
    resolved_cfg = config or ServingConfig.from_yaml()
    if serve_static is None:
        serve_static = os.environ.get("MINIGPT_SERVE_STATIC", "true").lower() not in {
            "0",
            "false",
            "no",
        }

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if engine is not None:
            app_instance.state.engine = engine
        else:
            app_instance.state.engine = InferenceEngine.from_config(resolved_cfg)
        yield

    app = FastAPI(
        title="Mini-GPT Tiếng Việt API",
        version="2.0.0",
        description="API suy luận Streaming SSE (tương thích OpenAI) cho Mini-GPT Tiếng Việt.",
        lifespan=lifespan,
    )
    if engine is not None:
        app.state.engine = engine

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        eng = _get_engine(request)
        return HealthResponse(device=eng.device, models_loaded=eng.model_ids)

    @app.get("/v1/models", response_model=ModelListResponse, tags=["models"])
    def list_models(request: Request) -> ModelListResponse:
        eng = _get_engine(request)
        cards = [ModelCard(**meta) for meta in eng.list_models()]
        return ModelListResponse(data=cards)

    @app.post("/v1/autotune", response_model=AutoTuneResponse, tags=["inference"])
    def recommend_autotune_endpoint(
        body: AutoTuneRequest, request: Request
    ) -> AutoTuneResponse:
        eng = _get_engine(request)
        rec = eng.recommend_autotune_for_prompt(body.prompt, mode=body.mode)
        return AutoTuneResponse(**rec)

    @app.post("/v1/generate", response_model=None, tags=["inference"])
    async def generate_text(body: GenerateRequest, request: Request) -> GenerateResponse | StreamingResponse:
        eng = _get_engine(request)
        max_new_tokens, block_prompt_ngrams, decode_kwargs, at_dict, at_info = (
            _resolve_autotune_params(
                eng,
                body.prompt,
                "completion",
                body,
                default_category="continuation",
            )
        )

        try:
            # Xác thực mô hình & prompt trước khi mở stream để trả 404/422 chuẩn xác
            eng.encode_prompt_for_completion(body.model, body.prompt, max_new_tokens)
        except UnknownModelError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        req_id = f"gen-{uuid.uuid4().hex[:12]}"
        created_ts = int(time.time())

        if not body.stream:
            try:
                res = await asyncio.to_thread(
                    eng.generate,
                    body.model,
                    body.prompt,
                    max_new_tokens=max_new_tokens,
                    block_prompt_ngrams=block_prompt_ngrams,
                    use_cache=body.use_cache,
                    best_of=body.best_of,
                    **decode_kwargs,
                )
            except ConcurrencyLimitError as exc:
                raise HTTPException(status_code=429, detail=str(exc)) from exc

            return GenerateResponse(
                id=req_id,
                created=created_ts,
                model=body.model,
                prompt=body.prompt,
                generated_text=res["generated_text"],
                finish_reason=res["finish_reason"],
                usage=UsageStats(
                    prompt_tokens=res["prompt_tokens"],
                    completion_tokens=res["completion_tokens"],
                    total_tokens=res["total_tokens"],
                    elapsed_sec=res["elapsed_sec"],
                    tokens_per_sec=res["tokens_per_sec"],
                    prompt_truncated=res["prompt_truncated"],
                ),
                auto_tune=at_info,
            )

        stop_event = threading.Event()

        def _make_iter() -> Iterator[dict[str, Any]]:
            return eng.stream_generate(
                body.model,
                body.prompt,
                max_new_tokens=max_new_tokens,
                block_prompt_ngrams=block_prompt_ngrams,
                use_cache=body.use_cache,
                best_of=body.best_of,
                stop_event=stop_event,
                **decode_kwargs,
            )

        def _fmt(item: dict[str, Any]) -> str:
            if item["event"] == "delta":
                payload: dict[str, Any] = {
                    "id": req_id,
                    "object": "text_completion.chunk",
                    "created": created_ts,
                    "model": body.model,
                    "text": item["text"],
                    "finish_reason": None,
                }
            else:
                payload = {
                    "id": req_id,
                    "object": "text_completion.chunk",
                    "created": created_ts,
                    "model": body.model,
                    "text": "",
                    "finish_reason": item["finish_reason"],
                    "usage": {
                        "prompt_tokens": item["prompt_tokens"],
                        "completion_tokens": item["completion_tokens"],
                        "total_tokens": item["total_tokens"],
                        "elapsed_sec": item["elapsed_sec"],
                        "tokens_per_sec": item["tokens_per_sec"],
                        "prompt_truncated": item["prompt_truncated"],
                    },
                    **({"auto_tune": at_dict} if at_dict is not None else {}),
                }
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _bridge_sync_stream(_make_iter, _fmt, stop_event),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    @app.post("/v1/chat/completions", response_model=None, tags=["inference"])
    async def chat_completions(
        body: ChatCompletionRequest, request: Request
    ) -> ChatCompletionResponse | StreamingResponse:
        eng = _get_engine(request)
        last_user_prompt = next(
            (m.content for m in reversed(body.messages) if m.role == "user" and m.content.strip()),
            body.messages[-1].content,
        )

        max_tokens, _, decode_kwargs, _, at_info = _resolve_autotune_params(
            eng,
            last_user_prompt,
            "chat",
            body,
            default_category="qa",
        )

        try:
            eng.encode_chat_prompt(body.model, body.messages, max_tokens)
        except UnknownModelError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created_ts = int(time.time())

        if not body.stream:
            try:
                res = await asyncio.to_thread(
                    eng.chat,
                    body.model,
                    body.messages,
                    max_tokens=max_tokens,
                    use_cache=body.use_cache,
                    best_of=body.best_of,
                    source_prompt=last_user_prompt,
                    **decode_kwargs,
                )
            except ConcurrencyLimitError as exc:
                raise HTTPException(status_code=429, detail=str(exc)) from exc

            return ChatCompletionResponse(
                id=req_id,
                created=created_ts,
                model=body.model,
                choices=[
                    ChatCompletionChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content=res["generated_text"]),
                        finish_reason=res["finish_reason"],
                    )
                ],
                usage=UsageStats(
                    prompt_tokens=res["prompt_tokens"],
                    completion_tokens=res["completion_tokens"],
                    total_tokens=res["total_tokens"],
                    elapsed_sec=res["elapsed_sec"],
                    tokens_per_sec=res["tokens_per_sec"],
                    prompt_truncated=res["prompt_truncated"],
                ),
                auto_tune=at_info,
            )

        stop_event = threading.Event()
        sent_role = False

        def _make_iter() -> Iterator[dict[str, Any]]:
            return eng.stream_chat(
                body.model,
                body.messages,
                max_tokens=max_tokens,
                use_cache=body.use_cache,
                best_of=body.best_of,
                source_prompt=last_user_prompt,
                stop_event=stop_event,
                **decode_kwargs,
            )

        def _fmt(item: dict[str, Any]) -> str:
            nonlocal sent_role
            if item["event"] == "delta":
                role_val = "assistant" if not sent_role else None
                sent_role = True
                chunk = ChatCompletionChunk(
                    id=req_id,
                    created=created_ts,
                    model=body.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0,
                            delta=ChatCompletionChunkDelta(role=role_val, content=item["text"]),
                            finish_reason=None,
                        )
                    ],
                )
            else:
                chunk = ChatCompletionChunk(
                    id=req_id,
                    created=created_ts,
                    model=body.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0,
                            delta=ChatCompletionChunkDelta(),
                            finish_reason=item["finish_reason"],
                        )
                    ],
                    usage=UsageStats(
                        prompt_tokens=item["prompt_tokens"],
                        completion_tokens=item["completion_tokens"],
                        total_tokens=item["total_tokens"],
                        elapsed_sec=item["elapsed_sec"],
                        tokens_per_sec=item["tokens_per_sec"],
                        prompt_truncated=item["prompt_truncated"],
                    ),
                    auto_tune=at_info,
                )
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

        return StreamingResponse(
            _bridge_sync_stream(_make_iter, _fmt, stop_event),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    @app.post("/v1/inspect/next-tokens", response_model=NextTokenResponse, tags=["inspection"])
    def inspect_next_tokens(body: NextTokenRequest, request: Request) -> NextTokenResponse:
        eng = _get_engine(request)
        try:
            res = eng.inspect_next_tokens(
                body.model,
                body.text,
                top_n=body.top_n,
                temperature=body.temperature,
                top_k=body.top_k,
                top_p=body.top_p,
                min_p=body.min_p,
                repetition_penalty=body.repetition_penalty,
                no_repeat_ngram_size=body.no_repeat_ngram_size,
                penalize_prompt=body.penalize_prompt,
                apply_sft_template=body.apply_sft_template,
                token_ids=body.token_ids,
                append_token_id=body.append_token_id,
                prompt_len=body.prompt_len,
            )
        except UnknownModelError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConcurrencyLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return NextTokenResponse(
            model=res["model"],
            prompt_tokens=res["prompt_tokens"],
            prompt_len=res["prompt_len"],
            token_ids=res["token_ids"],
            decoded_text=res["decoded_text"],
            generated_text=res["generated_text"],
            stopped_by_eos=res["stopped_by_eos"],
            candidates=[NextTokenItem(**c) for c in res["candidates"]],
        )

    web_dir = Path(__file__).resolve().parents[1] / "web"
    if serve_static and web_dir.is_dir():
        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(web_dir / "index.html")

        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web-ui")

    return app


app = create_app()
