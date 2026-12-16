"""Bộ kiểm thử GĐ4 Backend & Hợp đồng Frontend (CPU): Steering, Attention Map, OpenAPI Drift, Human Eval."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving.api import create_app
from serving.engine import InferenceEngine
from serving.export_openapi import build_openapi_dict
from src.analysis.human_eval import prepare_tables, read_samples
from src.models.gpt import GPT, GPTConfig
from tests.test_v2_system import _train_tiny_vi_tokenizer


def _make_gd4_app(
    tmp_path: Path,
    *,
    max_attention_tokens: int = 16,
    serve_static: bool = True,
) -> tuple[InferenceEngine, GPT, TestClient]:
    tok = _train_tiny_vi_tokenizer(tmp_path / "tok.json", vocab_size=256)
    torch.manual_seed(42)
    sft_cfg = GPTConfig(
        vocab_size=256,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        dropout=0.0,
        arch="modern",
    )
    pre_cfg = GPTConfig(
        vocab_size=256,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        dropout=0.0,
        arch="classic",
    )
    sft_model = GPT(sft_cfg)
    pre_model = GPT(pre_cfg)
    engine = InferenceEngine.from_in_memory(
        {"mini-gpt-vi-sft": sft_model, "mini-gpt-vi-pretrain": pre_model},
        tokenizer=tok,  # type: ignore[arg-type]
        device="cpu",
        max_attention_tokens=max_attention_tokens,
    )
    app = create_app(engine=engine, serve_static=serve_static)
    return engine, sft_model, TestClient(app)


def test_prefix_token_ids_steering_validation_and_sse_token_probs(tmp_path: Path) -> None:
    """Mục 4.3: Kiểm chứng ``prefix_token_ids`` hợp lệ, chặn 422 khi vượt dải/block_size và trả ``token_info`` SSE."""
    engine, model, client = _make_gd4_app(tmp_path)
    with client:
        # 1. Sinh luồng bật return_token_probs=True trả prompt_token_ids và top_candidates từng bước
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "mini-gpt-vi-sft",
                "messages": [{"role": "user", "content": "Thủ đô của Việt Nam là gì?"}],
                "max_tokens": 5,
                "temperature": 0.7,
                "stream": True,
                "return_token_probs": True,
                "top_logprobs": 4,
            },
        ) as resp:
            assert resp.status_code == 200
            events = [
                json.loads(line.removeprefix("data:").strip())
                for line in resp.iter_lines()
                if line.startswith("data:") and line.strip() != "data: [DONE]"
            ]

        deltas = [e for e in events if e["choices"][0]["delta"].get("token_info") is not None]
        done_evt = events[-1]
        assert len(deltas) >= 1
        tok_info = deltas[0]["choices"][0]["delta"]["token_info"]
        assert 1 <= len(tok_info["top_candidates"]) <= 4
        assert isinstance(tok_info["token_id"], int)

        prompt_ids = done_evt["usage"]["prompt_token_ids"]
        assert isinstance(prompt_ids, list) and len(prompt_ids) >= 2
        assert isinstance(done_evt["usage"]["ttft_sec"], float)

        # 2. Rẽ nhánh trực tiếp bằng prefix_token_ids (không re-tokenize văn bản)
        alt_id = tok_info["top_candidates"][-1]["token_id"]
        branch_ids = [*prompt_ids, alt_id]
        r_branch = client.post(
            "/v1/generate",
            json={
                "model": "mini-gpt-vi-pretrain",
                "prefix_token_ids": branch_ids,
                "max_new_tokens": 4,
                "temperature": 0.0,
                "stream": False,
                "return_token_probs": True,
            },
        )
        assert r_branch.status_code == 200
        assert r_branch.json()["usage"]["prompt_token_ids"] == branch_ids

        # 3. Xác thực chặt dải ID [0, vocab_size), bool và độ dài <= block_size (422)
        bad_neg = client.post(
            "/v1/generate",
            json={"model": "mini-gpt-vi-pretrain", "prefix_token_ids": [-1], "max_new_tokens": 2},
        )
        assert bad_neg.status_code == 422

        bad_oob = client.post(
            "/v1/generate",
            json={
                "model": "mini-gpt-vi-pretrain",
                "prefix_token_ids": [model.config.vocab_size],
                "max_new_tokens": 2,
            },
        )
        assert bad_oob.status_code == 422

        bad_len = client.post(
            "/v1/chat/completions",
            json={
                "model": "mini-gpt-vi-sft",
                "messages": [{"role": "user", "content": "hi"}],
                "prefix_token_ids": [2] * (model.config.block_size + 1),
                "max_tokens": 2,
            },
        )
        assert bad_len.status_code == 422

        bad_bool = client.post(
            "/v1/generate",
            json={"model": "mini-gpt-vi-pretrain", "prefix_token_ids": [True, 2], "max_new_tokens": 2},
        )
        assert bad_bool.status_code == 422

        with pytest.raises(TypeError, match="số nguyên"):
            engine.validate_prefix_token_ids("mini-gpt-vi-sft", [False], 4)


def test_attention_inspect_endpoint_and_length_cap(tmp_path: Path) -> None:
    """Mục 4.5: ``POST /v1/inspect/attention`` trả ma trận causal (T, T) và chặn đầu vào vượt trần."""
    _, model, client = _make_gd4_app(tmp_path, max_attention_tokens=12)
    orig_sdpa = model.config.use_sdpa
    with client:
        r_ok = client.post(
            "/v1/inspect/attention",
            json={
                "model": "mini-gpt-vi-sft",
                "text": "Hà Nội là thủ đô",
                "layer": 1,
                "head": 2,
            },
        )
        assert r_ok.status_code == 200
        payload = r_ok.json()
        t_len = len(payload["token_ids"])
        assert payload["selected_layer"] == 1
        assert payload["selected_head"] == 2
        assert payload["n_layer"] == 2 and payload["n_head"] == 4
        assert len(payload["token_labels"]) == t_len
        assert len(payload["representative_heads"]) >= 1

        mat = np.asarray(payload["matrix"], dtype=float)
        assert mat.shape == (t_len, t_len)
        upper = np.triu(np.ones((t_len, t_len), dtype=bool), k=1)
        assert np.allclose(mat[upper], 0.0, atol=1e-4)
        assert np.allclose(mat.sum(axis=-1), 1.0, atol=1e-2)
        assert model.config.use_sdpa is orig_sdpa

        # Vượt max_attention_tokens=12 -> bắt buộc trả 422
        r_too_long = client.post(
            "/v1/inspect/attention",
            json={"model": "mini-gpt-vi-sft", "token_ids": [3] * 13},
        )
        assert r_too_long.status_code == 422


def test_openapi_schema_sync_and_sse_chunk_components() -> None:
    """Mục 4.2: Lược đồ ``web/openapi.json`` khớp 100% Python và chứa đủ schema SSE chunk."""
    openapi_file = REPO_ROOT / "web" / "openapi.json"
    assert openapi_file.is_file()
    live_schema = build_openapi_dict()
    saved_schema = json.loads(openapi_file.read_text(encoding="utf-8"))
    assert live_schema == saved_schema

    comp = saved_schema["components"]["schemas"]
    assert "ChatCompletionChunk" in comp
    assert "TextCompletionChunk" in comp
    assert "AttentionInspectResponse" in comp
    assert "TokenStepInfo" in comp
    assert "/v1/inspect/attention" in saved_schema["paths"]


def test_web_human_eval_json_export_compatible_with_member_c(tmp_path: Path) -> None:
    """Mục 4.7: JSON xuất từ Frontend đọc được trực tiếp bởi ``src/analysis/human_eval.py``."""
    web_export = {
        "exported_at": "2026-12-17T00:00:00.000Z",
        "schema_target": "src/analysis/human_eval.py:read_samples",
        "target_side": "right",
        "samples": [
            {
                "id": "WEB_0001",
                "category": "qa",
                "prompt": "Thủ đô của Việt Nam là thành phố nào?",
                "generated_text": "Thủ đô của Việt Nam là Hà Nội.",
                "preferred": "right",
                "fluency_1_5": 5,
                "coherence_1_5": 5,
                "grammar_1_5": 5,
                "notes": "Chuẩn xác.",
            }
        ],
    }
    out_json = tmp_path / "human_eval_web_samples.json"
    out_json.write_text(json.dumps(web_export, ensure_ascii=False, indent=2), encoding="utf-8")

    samples = read_samples(out_json)
    assert len(samples) == 1 and samples[0]["id"] == "WEB_0001"

    key_path, sheet_paths = prepare_tables(
        [f"mini-gpt-vi-sft={out_json}"],
        tmp_path / "sheets",
        annotators=["B"],
        seed=42,
    )
    assert key_path.is_file() and len(sheet_paths) == 1
