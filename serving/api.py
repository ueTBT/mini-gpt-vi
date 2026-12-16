"""FastAPI Server cung cấp API tương thích OpenAI (SSE Streaming), Prometheus /metrics và Web UI."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from serving.engine import (
    ConcurrencyLimitError,
    InferenceEngine,
    ServiceOverloadedError,
    ServingConfig,
    UnknownModelError,
)
from serving.metrics import PROMETHEUS_CONTENT_TYPE
from serving.schemas import (
    AttentionHeadStat,
    AttentionInspectRequest,
    AttentionInspectResponse,
    AutoTuneInfo,
    AutoTuneRequest,
    AutoTuneResponse,
    BestOfWinnerInfo,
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
    TextCompletionChunk,
    TokenStepInfo,
    UsageStats,
)

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


async def _acquire_slot_or_503(eng: InferenceEngine, endpoint: str) -> None:
    """Xin slot bất đồng bộ; trả HTTP 503 + ``Retry-After`` ngay khi đầy hàng đợi hoặc hết chờ."""
    try:
        await eng.acquire_slot_async()
    except ServiceOverloadedError as exc:
        eng.metrics.inc_rejected(exc.reason)
        eng.metrics.inc_request(endpoint, 503)
        raise HTTPException(
            status_code=503,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc
    except ConcurrencyLimitError as exc:
        eng.metrics.inc_rejected("queue_timeout")
        eng.metrics.inc_request(endpoint, 503)
        raise HTTPException(
            status_code=503,
            detail=str(exc),
            headers={"Retry-After": "2"},
        ) from exc


async def _bridge_sync_stream(
    request: Request,
    eng: InferenceEngine,
    model_id: str,
    endpoint: str,
    sync_iter_factory: Callable[[], Iterator[dict[str, Any]]],
    formatter: Callable[[dict[str, Any]], str | None],
    stop_event: threading.Event,
) -> AsyncIterator[str]:
    """Chạy generator đồng bộ trên ``eng.executor``, theo dõi ngắt kết nối và không chặn event loop."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    def _worker() -> None:
        try:
            if stop_event.is_set():
                return
            for item in sync_iter_factory():
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(queue.put_nowait, ("item", item))
        except Exception as exc:  # noqa: BLE001
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
        finally:
            eng.release_slot()
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(queue.put_nowait, ("end", None))

    try:
        worker_future = loop.run_in_executor(eng.executor, _worker)
    except Exception:
        eng.release_slot()
        raise

    status_recorded = False
    try:
        while True:
            if await request.is_disconnected():
                stop_event.set()
                if not status_recorded:
                    eng.metrics.inc_request(endpoint, "cancelled")
                    status_recorded = True
                return
            try:
                kind, payload = await asyncio.wait_for(queue.get(), timeout=0.05)
            except TimeoutError:
                continue

            if kind == "end":
                break
            if kind == "error":
                if not status_recorded:
                    eng.metrics.inc_request(endpoint, 500)
                    status_recorded = True
                err = {"error": {"message": str(payload), "type": type(payload).__name__}}
                yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"
                break

            if payload.get("event") == "done":
                eng.metrics.observe_inference(
                    model=model_id,
                    endpoint=endpoint,
                    ttft_sec=payload.get("ttft_sec"),
                    tpot_sec=payload.get("tpot_sec"),
                    tokens_per_sec=payload.get("tokens_per_sec"),
                )
                final_status: str | int = (
                    "cancelled" if payload.get("finish_reason") == "cancelled" else 200
                )
                if not status_recorded:
                    eng.metrics.inc_request(endpoint, final_status)
                    status_recorded = True

            if await request.is_disconnected():
                stop_event.set()
                if not status_recorded:
                    eng.metrics.inc_request(endpoint, "cancelled")
                    status_recorded = True
                return

            line = formatter(payload)
            if line:
                yield line

        if not status_recorded:
            eng.metrics.inc_request(endpoint, 200)
            status_recorded = True
        yield "data: [DONE]\n\n"
    finally:
        stop_event.set()
        if not status_recorded:
            eng.metrics.inc_request(endpoint, "cancelled")
        _ = worker_future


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
    if not body.auto_tune or not eng.auto_tune_enabled:
        return max_tokens_val, block_prompt_ngrams, decode_kwargs, None, None

    at_dict = eng.recommend_autotune_for_prompt(prompt, mode=mode)
    clamped_max_tokens = min(int(at_dict["max_tokens"]), eng.max_output_tokens)
    at_dict["max_tokens"] = clamped_max_tokens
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
        clamped_max_tokens,
        bool(at_dict["block_prompt_ngrams"]),
        decode_kwargs,
        at_dict,
        AutoTuneInfo(**at_dict),
    )


def _build_usage_stats(payload: dict[str, Any]) -> UsageStats:
    """Chuyển đổi payload ``done`` từ InferenceEngine thành ``UsageStats`` chuẩn OpenAPI."""
    winner_raw = payload.get("best_of_winner")
    winner = BestOfWinnerInfo(**winner_raw) if isinstance(winner_raw, dict) else None
    return UsageStats(
        prompt_tokens=payload["prompt_tokens"],
        completion_tokens=payload["completion_tokens"],
        total_tokens=payload["total_tokens"],
        elapsed_sec=payload["elapsed_sec"],
        tokens_per_sec=payload["tokens_per_sec"],
        prompt_truncated=payload["prompt_truncated"],
        ttft_sec=payload.get("ttft_sec"),
        best_of_winner=winner,
        prompt_token_ids=payload.get("prompt_token_ids"),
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
        owns_engine = engine is None
        if owns_engine:
            app_instance.state.engine = InferenceEngine.from_config(resolved_cfg)
        else:
            app_instance.state.engine = engine
        try:
            yield
        finally:
            if owns_engine:
                app_instance.state.engine.shutdown(wait=False)

    app = FastAPI(
        title="Mini-GPT Tiếng Việt API",
        version="2.1.0",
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
    async def health(request: Request) -> HealthResponse:
        eng = _get_engine(request)
        return HealthResponse(device=eng.device, models_loaded=eng.model_ids)

    @app.get("/metrics", include_in_schema=False, tags=["system"])
    async def metrics(request: Request) -> Response:
        eng = _get_engine(request)
        return Response(content=eng.metrics.render(), media_type=PROMETHEUS_CONTENT_TYPE)

    @app.get("/v1/models", response_model=ModelListResponse, tags=["models"])
    async def list_models(request: Request) -> ModelListResponse:
        eng = _get_engine(request)
        cards = [ModelCard(**meta) for meta in eng.list_models()]
        return ModelListResponse(data=cards)

    @app.post("/v1/autotune", response_model=AutoTuneResponse, tags=["inference"])
    async def recommend_autotune_endpoint(
        body: AutoTuneRequest, request: Request
    ) -> AutoTuneResponse:
        eng = _get_engine(request)
        rec = eng.recommend_autotune_for_prompt(body.prompt, mode=body.mode)
        return AutoTuneResponse(**rec)

    @app.post("/v1/generate", response_model=None, tags=["inference"])
    async def generate_text(body: GenerateRequest, request: Request) -> GenerateResponse | StreamingResponse:
        endpoint = "/v1/generate"
        eng = _get_engine(request)
        max_new_tokens, block_prompt_ngrams, decode_kwargs, _, at_info = (
            _resolve_autotune_params(
                eng,
                body.prompt,
                "completion",
                body,
                default_category="continuation",
            )
        )

        try:
            # Xác thực mô hình, trần token và prompt / prefix_token_ids trước khi xin slot hàng đợi
            if body.prefix_token_ids is not None:
                eng.validate_prefix_token_ids(body.model, body.prefix_token_ids, max_new_tokens)
            else:
                eng.encode_prompt_for_completion(body.model, body.prompt, max_new_tokens)
        except UnknownModelError as exc:
            eng.metrics.inc_request(endpoint, 404)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError) as exc:
            eng.metrics.inc_request(endpoint, 422)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        await _acquire_slot_or_503(eng, endpoint)

        req_id = f"gen-{uuid.uuid4().hex[:12]}"
        created_ts = int(time.time())

        if not body.stream:
            loop = asyncio.get_running_loop()

            def _run_sync() -> dict[str, Any]:
                try:
                    return eng.generate(
                        body.model,
                        body.prompt,
                        max_new_tokens=max_new_tokens,
                        block_prompt_ngrams=block_prompt_ngrams,
                        use_cache=body.use_cache,
                        best_of=body.best_of,
                        prefix_token_ids=body.prefix_token_ids,
                        return_token_probs=body.return_token_probs,
                        top_logprobs=body.top_logprobs,
                        _slot_acquired=True,
                        **decode_kwargs,
                    )
                finally:
                    eng.release_slot()

            res = await loop.run_in_executor(eng.executor, _run_sync)
            eng.metrics.observe_inference(
                model=body.model,
                endpoint=endpoint,
                ttft_sec=res.get("ttft_sec"),
                tpot_sec=res.get("tpot_sec"),
                tokens_per_sec=res.get("tokens_per_sec"),
            )
            eng.metrics.inc_request(endpoint, 200)

            return GenerateResponse(
                id=req_id,
                created=created_ts,
                model=body.model,
                prompt=body.prompt,
                generated_text=res["generated_text"],
                finish_reason=res["finish_reason"],
                usage=_build_usage_stats(res),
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
                prefix_token_ids=body.prefix_token_ids,
                return_token_probs=body.return_token_probs,
                top_logprobs=body.top_logprobs,
                stop_event=stop_event,
                _slot_acquired=True,
                **decode_kwargs,
            )

        def _fmt(item: dict[str, Any]) -> str:
            if item["event"] == "delta":
                tok_raw = item.get("token_info")
                chunk = TextCompletionChunk(
                    id=req_id,
                    created=created_ts,
                    model=body.model,
                    text=item["text"],
                    finish_reason=None,
                    token_info=TokenStepInfo(**tok_raw) if isinstance(tok_raw, dict) else None,
                )
            else:
                chunk = TextCompletionChunk(
                    id=req_id,
                    created=created_ts,
                    model=body.model,
                    text="",
                    finish_reason=item["finish_reason"],
                    usage=_build_usage_stats(item),
                    auto_tune=at_info,
                )
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

        return StreamingResponse(
            _bridge_sync_stream(request, eng, body.model, endpoint, _make_iter, _fmt, stop_event),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    @app.post("/v1/chat/completions", response_model=None, tags=["inference"])
    async def chat_completions(
        body: ChatCompletionRequest, request: Request
    ) -> ChatCompletionResponse | StreamingResponse:
        endpoint = "/v1/chat/completions"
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
            if body.prefix_token_ids is not None:
                eng.validate_prefix_token_ids(body.model, body.prefix_token_ids, max_tokens)
            else:
                eng.encode_chat_prompt(body.model, body.messages, max_tokens)
        except UnknownModelError as exc:
            eng.metrics.inc_request(endpoint, 404)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError) as exc:
            eng.metrics.inc_request(endpoint, 422)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        await _acquire_slot_or_503(eng, endpoint)

        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created_ts = int(time.time())

        if not body.stream:
            loop = asyncio.get_running_loop()

            def _run_sync() -> dict[str, Any]:
                try:
                    return eng.chat(
                        body.model,
                        body.messages,
                        max_tokens=max_tokens,
                        use_cache=body.use_cache,
                        best_of=body.best_of,
                        source_prompt=last_user_prompt,
                        prefix_token_ids=body.prefix_token_ids,
                        return_token_probs=body.return_token_probs,
                        top_logprobs=body.top_logprobs,
                        _slot_acquired=True,
                        **decode_kwargs,
                    )
                finally:
                    eng.release_slot()

            res = await loop.run_in_executor(eng.executor, _run_sync)
            eng.metrics.observe_inference(
                model=body.model,
                endpoint=endpoint,
                ttft_sec=res.get("ttft_sec"),
                tpot_sec=res.get("tpot_sec"),
                tokens_per_sec=res.get("tokens_per_sec"),
            )
            eng.metrics.inc_request(endpoint, 200)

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
                usage=_build_usage_stats(res),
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
                prefix_token_ids=body.prefix_token_ids,
                return_token_probs=body.return_token_probs,
                top_logprobs=body.top_logprobs,
                stop_event=stop_event,
                _slot_acquired=True,
                **decode_kwargs,
            )

        def _fmt(item: dict[str, Any]) -> str:
            nonlocal sent_role
            if item["event"] == "delta":
                role_val = "assistant" if not sent_role else None
                sent_role = True
                tok_raw = item.get("token_info")
                chunk = ChatCompletionChunk(
                    id=req_id,
                    created=created_ts,
                    model=body.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            index=0,
                            delta=ChatCompletionChunkDelta(
                                role=role_val,
                                content=item["text"],
                                token_info=TokenStepInfo(**tok_raw)
                                if isinstance(tok_raw, dict)
                                else None,
                            ),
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
                    usage=_build_usage_stats(item),
                    auto_tune=at_info,
                )
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

        return StreamingResponse(
            _bridge_sync_stream(request, eng, body.model, endpoint, _make_iter, _fmt, stop_event),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    @app.post("/v1/inspect/next-tokens", response_model=NextTokenResponse, tags=["inspection"])
    async def inspect_next_tokens(body: NextTokenRequest, request: Request) -> NextTokenResponse:
        endpoint = "/v1/inspect/next-tokens"
        eng = _get_engine(request)
        try:
            eng.prepare_inspect_inputs(
                body.model,
                body.text,
                apply_sft_template=body.apply_sft_template,
                token_ids=body.token_ids,
                append_token_id=body.append_token_id,
                prompt_len=body.prompt_len,
            )
        except UnknownModelError as exc:
            eng.metrics.inc_request(endpoint, 404)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError) as exc:
            eng.metrics.inc_request(endpoint, 422)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        await _acquire_slot_or_503(eng, endpoint)
        loop = asyncio.get_running_loop()

        def _run_sync() -> dict[str, Any]:
            try:
                return eng.inspect_next_tokens(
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
                    _slot_acquired=True,
                )
            finally:
                eng.release_slot()

        res = await loop.run_in_executor(eng.executor, _run_sync)
        eng.metrics.inc_request(endpoint, 200)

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

    @app.post("/v1/inspect/attention", response_model=AttentionInspectResponse, tags=["inspection"])
    async def inspect_attention_endpoint(
        body: AttentionInspectRequest, request: Request
    ) -> AttentionInspectResponse:
        endpoint = "/v1/inspect/attention"
        eng = _get_engine(request)
        try:
            eng.prepare_attention_inputs(
                body.model,
                body.text,
                token_ids=body.token_ids,
                apply_sft_template=body.apply_sft_template,
                layer=body.layer,
                head=body.head,
            )
        except UnknownModelError as exc:
            eng.metrics.inc_request(endpoint, 404)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError) as exc:
            eng.metrics.inc_request(endpoint, 422)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        await _acquire_slot_or_503(eng, endpoint)
        loop = asyncio.get_running_loop()

        def _run_sync() -> dict[str, Any]:
            try:
                return eng.inspect_attention(
                    body.model,
                    body.text,
                    token_ids=body.token_ids,
                    apply_sft_template=body.apply_sft_template,
                    layer=body.layer,
                    head=body.head,
                    _slot_acquired=True,
                )
            finally:
                eng.release_slot()

        res = await loop.run_in_executor(eng.executor, _run_sync)
        eng.metrics.inc_request(endpoint, 200)
        return AttentionInspectResponse(
            model=res["model"],
            n_layer=res["n_layer"],
            n_head=res["n_head"],
            selected_layer=res["selected_layer"],
            selected_head=res["selected_head"],
            token_ids=res["token_ids"],
            token_labels=res["token_labels"],
            matrix=res["matrix"],
            representative_heads=[AttentionHeadStat(**h) for h in res["representative_heads"]],
            head_stats=[AttentionHeadStat(**h) for h in res["head_stats"]],
        )

    def _custom_openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        comp_schemas = schema.setdefault("components", {}).setdefault("schemas", {})
        for extra_model in (
            ChatCompletionResponse,
            GenerateResponse,
            ChatCompletionChunk,
            TextCompletionChunk,
            TokenStepInfo,
            BestOfWinnerInfo,
        ):
            name = extra_model.__name__
            json_schema = extra_model.model_json_schema(ref_template="#/components/schemas/{model}")
            defs = json_schema.pop("$defs", None)
            if isinstance(defs, dict):
                for def_name, def_val in defs.items():
                    comp_schemas.setdefault(def_name, def_val)
            comp_schemas[name] = json_schema
        app.openapi_schema = schema
        return schema

    app.openapi = _custom_openapi  # type: ignore[method-assign]

    root_web = Path(__file__).resolve().parents[1] / "web"
    dist_web = root_web / "dist"
    web_dir = dist_web if (dist_web / "index.html").is_file() else root_web
    if serve_static and web_dir.is_dir():
        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(web_dir / "index.html")

        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web-ui")

    return app


app = create_app()
