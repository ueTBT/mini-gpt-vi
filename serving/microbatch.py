"""Bộ lập lịch Micro-batching nhiều request đồng thời với left-padding & causal mask tường minh."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from src.models.gpt import GPT, apply_rope


def _batched_step_left_padded(
    model: GPT,
    token_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    attn_mask_bool: torch.Tensor,
    past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    """Lan truyền xuôi một bước (prefill hoặc decode) với padding mask tường minh."""
    B, T = token_ids.shape
    x = model.wte(token_ids)
    if model.wpe is not None:
        x = x + model.wpe(pos_ids)
    x = model.drop(x)

    new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer_idx, block in enumerate(model.blocks):
        attn = block.attn
        h = block.ln_1(x) if block.norm_style == "pre" else x
        qkv = attn.c_attn(h)
        q, k, v = qkv.split((attn.n_embd, attn.kv_dim, attn.kv_dim), dim=2)
        q = q.view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        k = k.view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = v.view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)

        if attn.q_norm is not None and attn.k_norm is not None:
            q = attn.q_norm(q)
            k = attn.k_norm(k)

        if attn.use_rope:
            cos = attn.rope_cos[pos_ids].unsqueeze(1)
            sin = attn.rope_sin[pos_ids].unsqueeze(1)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if past_kvs is not None:
            pk, pv = past_kvs[layer_idx]
            k = torch.cat((pk, k), dim=2)
            v = torch.cat((pv, v), dim=2)
        new_kvs.append((k, v))

        k_att = k if attn.n_rep == 1 else k.repeat_interleave(attn.n_rep, dim=1)
        v_att = v if attn.n_rep == 1 else v.repeat_interleave(attn.n_rep, dim=1)
        y = F.scaled_dot_product_attention(
            q,
            k_att,
            v_att,
            attn_mask=attn_mask_bool,
            dropout_p=0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, attn.n_embd)
        attn_out = attn.resid_dropout(attn.c_proj(y))
        if block.norm_style == "pre":
            x = x + attn_out
            x = x + block.mlp(block.ln_2(x))
        else:
            x = block.ln_1(x + attn_out)
            x = block.ln_2(x + block.mlp(x))

    logits = model.lm_head(model.ln_f(x[:, -1:, :]))
    return logits, new_kvs


def _build_left_padded_prefill_tensors(
    prompt_ids_list: list[list[int]],
    *,
    pad_token_id: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dựng bộ tensor ``(padded, pos_ids, valid_kv, prefill_mask, next_pos)`` cho prompt lệch độ dài."""
    B = len(prompt_ids_list)
    lengths = [len(p) for p in prompt_ids_list]
    if any(length <= 0 for length in lengths):
        raise ValueError("Mỗi prompt phải có ít nhất 1 token.")
    max_len = max(lengths)

    padded = torch.full((B, max_len), pad_token_id, dtype=torch.long, device=device)
    pos_ids = torch.zeros((B, max_len), dtype=torch.long, device=device)
    valid_kv = torch.zeros((B, max_len), dtype=torch.bool, device=device)
    prefill_mask = torch.zeros((B, 1, max_len, max_len), dtype=torch.bool, device=device)

    causal_sq = torch.tril(torch.ones((max_len, max_len), dtype=torch.bool, device=device))
    for idx_b, ids in enumerate(prompt_ids_list):
        p_len = len(ids)
        pad_len = max_len - p_len
        padded[idx_b, pad_len:] = torch.tensor(ids, dtype=torch.long, device=device)
        pos_ids[idx_b, pad_len:] = torch.arange(0, p_len, dtype=torch.long, device=device)
        valid_kv[idx_b, pad_len:] = True

        mask_b = causal_sq.clone()
        if pad_len > 0:
            # Ô pad chỉ tự chú ý chính nó để tránh NaN softmax, đồng thời không rò sang token thực
            mask_b[pad_len:, :pad_len] = False
            mask_b[:pad_len, :] = False
            diag_idx = torch.arange(pad_len, device=device)
            mask_b[diag_idx, diag_idx] = True
        prefill_mask[idx_b, 0] = mask_b

    next_pos = torch.tensor(lengths, dtype=torch.long, device=device)
    return padded, pos_ids, valid_kv, prefill_mask, next_pos


def batched_greedy_decode_left_padded(
    model: GPT,
    prompt_ids_list: list[list[int]],
    *,
    pad_token_id: int = 0,
    eos_token_id: int | None = None,
    max_new_tokens: int = 24,
) -> tuple[list[list[int]], int]:
    """Sinh greedy song song cho một batch prompt lệch độ dài với left-padding."""
    if not prompt_ids_list:
        return [], 0
    was_training = model.training
    model.eval()
    device = model.lm_head.weight.device
    try:
        B = len(prompt_ids_list)
        max_len = max(len(p) for p in prompt_ids_list)
        if max_len + max_new_tokens > model.config.block_size:
            raise ValueError(
                f"Tổng max_len ({max_len}) + max_new_tokens ({max_new_tokens}) "
                f"vượt block_size ({model.config.block_size})."
            )

        padded, pos_ids, valid_kv, prefill_mask, next_pos = _build_left_padded_prefill_tensors(
            prompt_ids_list, pad_token_id=pad_token_id, device=device
        )
        outputs: list[list[int]] = [list(p) for p in prompt_ids_list]
        finished = [False] * B
        generated_count = 0

        with torch.inference_mode():
            logits, past_kvs = _batched_step_left_padded(
                model, padded, pos_ids, prefill_mask, past_kvs=None
            )
            for step_idx in range(max_new_tokens):
                next_tok = torch.argmax(logits[:, -1, :], dim=-1)
                for idx_b, tok_id in enumerate(next_tok.tolist()):
                    if finished[idx_b]:
                        continue
                    outputs[idx_b].append(int(tok_id))
                    generated_count += 1
                    if eos_token_id is not None and int(tok_id) == eos_token_id:
                        finished[idx_b] = True
                if all(finished) or step_idx == max_new_tokens - 1:
                    break

                valid_kv = torch.cat(
                    (valid_kv, torch.ones((B, 1), dtype=torch.bool, device=device)), dim=1
                )
                decode_mask = valid_kv[:, None, None, :]
                step_pos = next_pos.clamp(max=model.config.block_size - 1).unsqueeze(1)
                logits, past_kvs = _batched_step_left_padded(
                    model, next_tok.unsqueeze(1), step_pos, decode_mask, past_kvs=past_kvs
                )
                next_pos = next_pos + 1

        return outputs, generated_count
    finally:
        model.train(was_training)


@dataclass
class MicroBatchRequest:
    """Một yêu cầu suy luận đưa vào hàng đợi gom batch của ``MicroBatchScheduler``."""

    prompt_ids: list[int]
    max_new_tokens: int
    temperature: float
    top_k: int | None
    top_p: float | None
    min_p: float | None
    repetition_penalty: float
    no_repeat_ngram_size: int
    penalize_prompt: bool
    block_prompt_ngrams: bool
    return_token_probs: bool
    top_logprobs: int
    stop_event: threading.Event | None = None
    out_queue: queue.Queue[tuple[str, Any]] = field(default_factory=queue.Queue)


class MicroBatchScheduler:
    """Bộ gom và thực thi micro-batch cho một mô hình ``GPT`` hỗ trợ streaming từng token."""

    def __init__(
        self,
        model: GPT,
        *,
        eos_token_id: int | None,
        pad_token_id: int = 0,
        max_batch_size: int = 8,
        window_ms: float = 15.0,
    ) -> None:
        self._model = model
        self._eos_token_id = eos_token_id
        self._pad_token_id = int(pad_token_id)
        self.max_batch_size = max(1, int(max_batch_size))
        self.window_ms = max(0.0, float(window_ms))

        self._cv = threading.Condition()
        self._pending: deque[MicroBatchRequest] = deque()
        self._closed = False
        self._stats_lock = threading.Lock()
        self._batches_executed = 0
        self._coalesced_batches = 0
        self._batched_requests_total = 0

        self._worker = threading.Thread(
            target=self._worker_loop,
            name=f"minigpt-microbatch-{id(self):x}",
            daemon=True,
        )
        self._worker.start()

    def stats(self) -> dict[str, int]:
        """Trả về bộ đếm batch đã chạy, batch gom >= 2 và tổng số request xử lý."""
        with self._stats_lock:
            return {
                "batches_executed": self._batches_executed,
                "coalesced_batches": self._coalesced_batches,
                "batched_requests_total": self._batched_requests_total,
            }

    def shutdown(self, wait: bool = False) -> None:
        """Dừng worker gom batch và đánh thức mọi request đang chờ."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        if wait and self._worker.is_alive():
            self._worker.join(timeout=5.0)

    def submit(
        self,
        *,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        min_p: float | None,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
        penalize_prompt: bool,
        block_prompt_ngrams: bool,
        return_token_probs: bool,
        top_logprobs: int,
        stop_event: threading.Event | None = None,
    ) -> Iterator[tuple[int, float | None, list[tuple[int, float]] | None]]:
        """Đưa yêu cầu vào hàng đợi micro-batch và ``yield`` từng token khi sinh xong."""
        req = MicroBatchRequest(
            prompt_ids=list(prompt_ids),
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=float(repetition_penalty),
            no_repeat_ngram_size=int(no_repeat_ngram_size),
            penalize_prompt=bool(penalize_prompt),
            block_prompt_ngrams=bool(block_prompt_ngrams),
            return_token_probs=bool(return_token_probs),
            top_logprobs=int(top_logprobs),
            stop_event=stop_event,
        )
        with self._cv:
            if self._closed:
                raise RuntimeError("MicroBatchScheduler đã đóng.")
            self._pending.append(req)
            self._cv.notify_all()

        while True:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                kind, payload = req.out_queue.get(timeout=0.05)
            except queue.Empty:
                if self._closed:
                    return
                continue
            if kind == "token":
                yield payload
            elif kind == "end":
                return
            elif kind == "error":
                raise payload

    def _collect_next_batch(self) -> list[MicroBatchRequest]:
        with self._cv:
            while not self._pending and not self._closed:
                self._cv.wait()
            if not self._pending and self._closed:
                return []

            batch: list[MicroBatchRequest] = [self._pending.popleft()]
            if self.max_batch_size > 1 and self.window_ms > 0.0 and not self._closed:
                deadline = time.monotonic() + (self.window_ms / 1000.0)
                while len(batch) < self.max_batch_size and not self._closed:
                    while self._pending and len(batch) < self.max_batch_size:
                        batch.append(self._pending.popleft())
                    if len(batch) >= self.max_batch_size:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    self._cv.wait(timeout=remaining)
            while self._pending and len(batch) < self.max_batch_size:
                batch.append(self._pending.popleft())
            return batch

    def _worker_loop(self) -> None:
        while True:
            raw_batch = self._collect_next_batch()
            if not raw_batch:
                if self._closed:
                    return
                continue

            active_batch: list[MicroBatchRequest] = []
            for req in raw_batch:
                if req.stop_event is not None and req.stop_event.is_set():
                    req.out_queue.put(("end", None))
                else:
                    active_batch.append(req)
            if not active_batch:
                continue

            with self._stats_lock:
                self._batches_executed += 1
                if len(active_batch) >= 2:
                    self._coalesced_batches += 1
                self._batched_requests_total += len(active_batch)

            if len(active_batch) == 1:
                self._run_single(active_batch[0])
            else:
                self._run_coalesced_batch(active_batch)

    def _run_single(self, req: MicroBatchRequest) -> None:
        device = self._model.lm_head.weight.device
        idx = torch.tensor([req.prompt_ids], dtype=torch.long, device=device)
        try:
            with torch.inference_mode():
                if req.return_token_probs:
                    for tid, cprob, cands in self._model.generate_stream_with_probs(
                        idx,
                        max_new_tokens=req.max_new_tokens,
                        temperature=req.temperature,
                        top_k=req.top_k,
                        top_p=req.top_p,
                        eos_token_id=self._eos_token_id,
                        use_cache=True,
                        repetition_penalty=req.repetition_penalty,
                        min_p=req.min_p,
                        no_repeat_ngram_size=req.no_repeat_ngram_size,
                        penalize_prompt=req.penalize_prompt,
                        block_prompt_ngrams=req.block_prompt_ngrams,
                        stop_event=req.stop_event,
                        yield_eos=True,
                        top_logprobs=req.top_logprobs,
                    ):
                        req.out_queue.put(("token", (tid, cprob, cands)))
                else:
                    for tid in self._model.generate_stream(
                        idx,
                        max_new_tokens=req.max_new_tokens,
                        temperature=req.temperature,
                        top_k=req.top_k,
                        top_p=req.top_p,
                        eos_token_id=self._eos_token_id,
                        use_cache=True,
                        repetition_penalty=req.repetition_penalty,
                        min_p=req.min_p,
                        no_repeat_ngram_size=req.no_repeat_ngram_size,
                        penalize_prompt=req.penalize_prompt,
                        block_prompt_ngrams=req.block_prompt_ngrams,
                        stop_event=req.stop_event,
                        yield_eos=True,
                    ):
                        req.out_queue.put(("token", (tid, None, None)))
        except BaseException as exc:  # noqa: BLE001
            req.out_queue.put(("error", exc))
        else:
            req.out_queue.put(("end", None))

    def _run_coalesced_batch(self, batch: list[MicroBatchRequest]) -> None:
        model = self._model
        was_training = model.training
        model.eval()
        device = model.lm_head.weight.device
        B = len(batch)
        prompt_lists = [req.prompt_ids for req in batch]
        prompt_lens = [len(p) for p in prompt_lists]
        max_steps = max(req.max_new_tokens for req in batch)
        dummy_fill_tok = self._eos_token_id if self._eos_token_id is not None else self._pad_token_id

        finished = [req.max_new_tokens <= 0 for req in batch]
        for idx_b, done_early in enumerate(finished):
            if done_early:
                batch[idx_b].out_queue.put(("end", None))

        if max_steps <= 0 or all(finished):
            model.train(was_training)
            return

        gen_counts = [0] * B
        seq_tokens: list[list[int]] = [list(p) for p in prompt_lists]

        try:
            for req in batch:
                model._validate_sampling_args(
                    req.top_k,
                    req.top_p,
                    req.repetition_penalty,
                    min_p=req.min_p,
                    no_repeat_ngram_size=req.no_repeat_ngram_size,
                )

            padded, pos_ids, valid_kv, prefill_mask, next_pos = _build_left_padded_prefill_tensors(
                prompt_lists, pad_token_id=self._pad_token_id, device=device
            )
            with torch.inference_mode():
                logits, past_kvs = _batched_step_left_padded(
                    model, padded, pos_ids, prefill_mask, past_kvs=None
                )

                for step_idx in range(max_steps):
                    step_tokens = [dummy_fill_tok] * B
                    for idx_b, req in enumerate(batch):
                        if finished[idx_b]:
                            continue
                        if req.stop_event is not None and req.stop_event.is_set():
                            finished[idx_b] = True
                            req.out_queue.put(("end", None))
                            continue

                        seq_t = torch.tensor([seq_tokens[idx_b]], dtype=torch.long, device=device)
                        adjusted = model._adjust_next_logits(
                            logits[idx_b : idx_b + 1, -1, :],
                            seq=seq_t,
                            prompt_len=prompt_lens[idx_b],
                            repetition_penalty=req.repetition_penalty,
                            no_repeat_ngram_size=req.no_repeat_ngram_size,
                            penalize_prompt=req.penalize_prompt,
                            block_prompt_ngrams=req.block_prompt_ngrams,
                        )
                        idx_next, probs = model._sample_next_token(
                            adjusted, req.temperature, req.top_k, req.top_p, req.min_p
                        )
                        tok_id = int(idx_next[0, 0].item())
                        step_tokens[idx_b] = tok_id

                        cprob: float | None = None
                        cands: list[tuple[int, float]] | None = None
                        if req.return_token_probs:
                            prob_vec = probs[0] if probs is not None else F.softmax(adjusted[0], dim=-1)
                            cprob = float(prob_vec[tok_id].item())
                            k_cand = min(req.top_logprobs, prob_vec.size(-1))
                            top_vals, top_idx = torch.topk(prob_vec, k=k_cand, dim=-1)
                            cands = [
                                (int(tid_v), float(p_v))
                                for tid_v, p_v in zip(top_idx.tolist(), top_vals.tolist(), strict=True)
                            ]

                        req.out_queue.put(("token", (tok_id, cprob, cands)))
                        seq_tokens[idx_b].append(tok_id)
                        gen_counts[idx_b] += 1

                        eos_hit = self._eos_token_id is not None and tok_id == self._eos_token_id
                        if eos_hit or gen_counts[idx_b] >= req.max_new_tokens:
                            finished[idx_b] = True
                            req.out_queue.put(("end", None))

                    if all(finished) or step_idx == max_steps - 1:
                        break

                    valid_kv = torch.cat(
                        (valid_kv, torch.ones((B, 1), dtype=torch.bool, device=device)), dim=1
                    )
                    decode_mask = valid_kv[:, None, None, :]
                    step_pos = next_pos.clamp(max=model.config.block_size - 1).unsqueeze(1)
                    next_tensor = torch.tensor(step_tokens, dtype=torch.long, device=device).unsqueeze(1)
                    logits, past_kvs = _batched_step_left_padded(
                        model, next_tensor, step_pos, decode_mask, past_kvs=past_kvs
                    )
                    next_pos = next_pos + 1
        except BaseException as exc:  # noqa: BLE001
            for idx_b, req in enumerate(batch):
                if not finished[idx_b]:
                    finished[idx_b] = True
                    req.out_queue.put(("error", exc))
        finally:
            model.train(was_training)
            for idx_b, req in enumerate(batch):
                if not finished[idx_b]:
                    finished[idx_b] = True
                    req.out_queue.put(("end", None))
