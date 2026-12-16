"""Lược đồ Pydantic v2 cho các endpoint FastAPI của Mini-GPT Tiếng Việt."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StrictInt, model_validator


class HealthResponse(BaseModel):
    """Phản hồi kiểm tra sức khỏe dịch vụ và danh sách mô hình đã sẵn sàng."""

    status: Literal["ok"] = "ok"
    device: str
    models_loaded: list[str]


class ModelCard(BaseModel):
    """Thông tin mô tả một mô hình được phục vụ."""

    id: str
    object: Literal["model"] = "model"
    mode: Literal["chat", "completion"]
    arch: str
    block_size: int
    vocab_size: int
    n_layer: int
    n_head: int
    n_embd: int
    n_params: int
    description: str = ""


class ModelListResponse(BaseModel):
    """Danh sách mô hình khả dụng tại ``GET /v1/models``."""

    object: Literal["list"] = "list"
    data: list[ModelCard]


class BestOfWinnerInfo(BaseModel):
    """Thông tin nhánh chiến thắng khi bật ``best_of > 1``."""

    candidate_index: int
    total_candidates: int
    temperature: float
    score: float


class UsageStats(BaseModel):
    """Thống kê số token vào/ra và hiệu năng của một lượt suy luận."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    elapsed_sec: float = 0.0
    tokens_per_sec: float = 0.0
    prompt_truncated: bool = False
    ttft_sec: float | None = None
    best_of_winner: BestOfWinnerInfo | None = None
    prompt_token_ids: list[int] | None = None


class AutoTuneRequest(BaseModel):
    """Yêu cầu gợi ý tham số giải mã tự động theo ngữ nghĩa câu prompt."""

    prompt: Annotated[str, Field(max_length=8192)] = ""
    mode: Literal["auto", "chat", "completion"] = "auto"


class AutoTuneInfo(BaseModel):
    """Thông tin bộ tham số Auto-Tune đã áp dụng."""

    category: str
    label: str
    reason: str
    recommended_mode: str
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    repetition_penalty: float
    no_repeat_ngram_size: int
    max_tokens: int
    penalize_prompt: bool
    block_prompt_ngrams: bool


AutoTuneResponse = AutoTuneInfo


class NextTokenItem(BaseModel):
    """Một token ứng viên kèm xác suất softmax sau lọc."""

    token_id: int
    token: str
    probability: float
    is_eos: bool = False


TokenCandidate = NextTokenItem


class TokenStepInfo(BaseModel):
    """Thông tin xác suất Top-N kèm theo cho một token vừa sinh trong luồng SSE."""

    token_id: int
    token: str
    probability: float
    top_candidates: list[NextTokenItem] = Field(default_factory=list)


class GenerateRequest(BaseModel):
    """Yêu cầu sinh văn bản tiếp nối tại ``POST /v1/generate``."""

    model_config = ConfigDict(populate_by_name=True)

    model: str = "mini-gpt-vi-pretrain"
    prompt: Annotated[str, Field(max_length=8192)] = ""
    max_new_tokens: Annotated[
        int,
        Field(
            ge=1,
            le=256,
            validation_alias=AliasChoices("max_new_tokens", "max_tokens"),
        ),
    ] = 128
    temperature: Annotated[float, Field(ge=0.0, le=2.0)] = 0.8
    top_k: Annotated[int | None, Field(ge=1, le=2000)] = 40
    top_p: Annotated[float | None, Field(gt=0.0, le=1.0)] = 0.9
    min_p: Annotated[float | None, Field(ge=0.0, le=1.0)] = None
    repetition_penalty: Annotated[float, Field(gt=0.0, le=5.0)] = 1.2
    no_repeat_ngram_size: Annotated[int, Field(ge=0, le=10)] = 3
    penalize_prompt: bool = False
    block_prompt_ngrams: bool = True
    use_cache: bool = True
    stream: bool = False
    auto_tune: bool = False
    best_of: Annotated[int, Field(ge=1, le=4)] = 1
    prefix_token_ids: Annotated[list[StrictInt] | None, Field(min_length=1, max_length=2048)] = None
    return_token_probs: bool = False
    top_logprobs: Annotated[int, Field(ge=1, le=10)] = 5

    @model_validator(mode="after")
    def _ensure_prompt_or_prefix_ids(self) -> GenerateRequest:
        if self.prefix_token_ids is None and len(self.prompt) < 1:
            raise ValueError("Cần truyền 'prompt' (>= 1 ký tự) hoặc 'prefix_token_ids'.")
        return self


class GenerateResponse(BaseModel):
    """Phản hồi không streaming của ``POST /v1/generate``."""

    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int
    model: str
    prompt: str
    generated_text: str
    finish_reason: Literal["stop", "length", "cancelled"]
    usage: UsageStats
    auto_tune: AutoTuneInfo | None = None


class TextCompletionChunk(BaseModel):
    """Payload SSE chunk phát về từ ``POST /v1/generate`` khi ``stream=True``."""

    id: str
    object: Literal["text_completion.chunk"] = "text_completion.chunk"
    created: int
    model: str
    text: str
    finish_reason: Literal["stop", "length", "cancelled"] | None = None
    token_info: TokenStepInfo | None = None
    usage: UsageStats | None = None
    auto_tune: AutoTuneInfo | None = None


class ChatMessage(BaseModel):
    """Một lượt tin nhắn trong hội thoại."""

    role: Literal["system", "user", "assistant"]
    content: Annotated[str, Field(max_length=8192)]


class ChatCompletionRequest(BaseModel):
    """Yêu cầu hoàn thành hội thoại tương thích chuẩn OpenAI tại ``POST /v1/chat/completions``."""

    model_config = ConfigDict(populate_by_name=True)

    model: str = "mini-gpt-vi-sft"
    messages: Annotated[list[ChatMessage], Field(min_length=1, max_length=64)]
    max_tokens: Annotated[
        int,
        Field(
            ge=1,
            le=256,
            validation_alias=AliasChoices("max_tokens", "max_new_tokens"),
        ),
    ] = 128
    temperature: Annotated[float, Field(ge=0.0, le=2.0)] = 0.7
    top_k: Annotated[int | None, Field(ge=1, le=2000)] = 40
    top_p: Annotated[float | None, Field(gt=0.0, le=1.0)] = 0.9
    min_p: Annotated[float | None, Field(ge=0.0, le=1.0)] = None
    repetition_penalty: Annotated[float, Field(gt=0.0, le=5.0)] = 1.2
    no_repeat_ngram_size: Annotated[int, Field(ge=0, le=10)] = 3
    penalize_prompt: bool = False
    use_cache: bool = True
    stream: bool = False
    auto_tune: bool = False
    best_of: Annotated[int, Field(ge=1, le=4)] = 1
    prefix_token_ids: Annotated[list[StrictInt] | None, Field(min_length=1, max_length=2048)] = None
    return_token_probs: bool = False
    top_logprobs: Annotated[int, Field(ge=1, le=10)] = 5


class ChatCompletionChoice(BaseModel):
    """Một lựa chọn phản hồi trong ``ChatCompletionResponse``."""

    index: int = 0
    message: ChatMessage
    finish_reason: Literal["stop", "length", "cancelled"]


class ChatCompletionResponse(BaseModel):
    """Phản hồi không streaming của ``POST /v1/chat/completions``."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageStats
    auto_tune: AutoTuneInfo | None = None


class ChatCompletionChunkDelta(BaseModel):
    """Phần văn bản tăng thêm trong mỗi SSE chunk."""

    role: Literal["assistant"] | None = None
    content: str | None = None
    token_info: TokenStepInfo | None = None


class ChatCompletionChunkChoice(BaseModel):
    """Choice của một SSE chunk kiểu OpenAI."""

    index: int = 0
    delta: ChatCompletionChunkDelta
    finish_reason: Literal["stop", "length", "cancelled"] | None = None


class ChatCompletionChunk(BaseModel):
    """Payload SSE chunk phát về khi ``stream=True``."""

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    usage: UsageStats | None = None
    auto_tune: AutoTuneInfo | None = None


class NextTokenRequest(BaseModel):
    """Yêu cầu soi Top-N token ứng viên tiếp theo & ghép từng bước."""

    model: str = "mini-gpt-vi-sft"
    text: Annotated[str, Field(max_length=4096)] = ""
    top_n: Annotated[int, Field(ge=1, le=25)] = 10
    temperature: Annotated[float, Field(ge=0.0, le=2.0)] = 0.8
    top_k: Annotated[int | None, Field(ge=1, le=2000)] = 40
    top_p: Annotated[float | None, Field(gt=0.0, le=1.0)] = 0.9
    min_p: Annotated[float | None, Field(ge=0.0, le=1.0)] = None
    repetition_penalty: Annotated[float, Field(gt=0.0, le=5.0)] = 1.2
    no_repeat_ngram_size: Annotated[int, Field(ge=0, le=10)] = 3
    penalize_prompt: bool = False
    apply_sft_template: bool = False
    token_ids: list[int] | None = None
    append_token_id: int | None = None
    prompt_len: int | None = None


class NextTokenResponse(BaseModel):
    """Danh sách Top-N token tiếp theo & trạng thái chuỗi tại ``POST /v1/inspect/next-tokens``."""

    model: str
    prompt_tokens: int
    prompt_len: int
    token_ids: list[int]
    decoded_text: str
    generated_text: str
    stopped_by_eos: bool = False
    candidates: list[NextTokenItem]


class AttentionInspectRequest(BaseModel):
    """Yêu cầu trích xuất bản đồ trọng số Self-Attention tại ``POST /v1/inspect/attention``."""

    model: str = "mini-gpt-vi-sft"
    text: Annotated[str, Field(max_length=4096)] = ""
    token_ids: Annotated[list[StrictInt] | None, Field(min_length=1, max_length=256)] = None
    apply_sft_template: bool = False
    layer: Annotated[int | None, Field(ge=0, le=64)] = None
    head: Annotated[int | None, Field(ge=0, le=64)] = None


class AttentionHeadStat(BaseModel):
    """Chỉ số chuyên môn hóa định lượng của một attention head."""

    layer: int
    head: int
    entropy: float
    prev_token_score: float
    self_token_score: float
    bos_anchor_score: float
    long_range_score: float
    role: str | None = None


class AttentionInspectResponse(BaseModel):
    """Phản hồi chứa ma trận attention ``(T, T)`` và thống kê các head."""

    model: str
    n_layer: int
    n_head: int
    selected_layer: int
    selected_head: int
    token_ids: list[int]
    token_labels: list[str]
    matrix: list[list[float]]
    representative_heads: list[AttentionHeadStat]
    head_stats: list[AttentionHeadStat]
