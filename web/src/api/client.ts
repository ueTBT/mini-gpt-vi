import type { components } from "./schema";
import { consumeSSEStream } from "../utils/sse";

export type HealthResponse = components["schemas"]["HealthResponse"];
export type ModelCard = components["schemas"]["ModelCard"];
export type ModelListResponse = components["schemas"]["ModelListResponse"];
export type AutoTuneInfo = components["schemas"]["AutoTuneInfo"];
export type NextTokenItem = components["schemas"]["NextTokenItem"];
export type NextTokenRequest = components["schemas"]["NextTokenRequest"];
export type NextTokenResponse = components["schemas"]["NextTokenResponse"];
export type AttentionHeadStat = components["schemas"]["AttentionHeadStat"];
export type AttentionInspectResponse = components["schemas"]["AttentionInspectResponse"];
export type TokenStepInfo = components["schemas"]["TokenStepInfo"];
export type UsageStats = components["schemas"]["UsageStats"];

export interface SamplingParams {
  temperature: number;
  min_p: number | null;
  top_k: number | null;
  top_p: number | null;
  repetition_penalty: number;
  no_repeat_ngram_size: number;
}

export interface StreamCallbacks {
  onDelta: (text: string, tokenInfo?: TokenStepInfo | null) => void;
  onDone?: (payload: {
    finish_reason: "stop" | "length" | "cancelled";
    usage?: UsageStats | null;
    auto_tune?: AutoTuneInfo | null;
  }) => void;
}

async function parseErrorDetail(resp: Response): Promise<string> {
  let detail = `Máy chủ báo lỗi HTTP ${resp.status}.`;
  try {
    const errJson = (await resp.json()) as { detail?: unknown };
    if (errJson && errJson.detail !== undefined) {
      detail = typeof errJson.detail === "string" ? errJson.detail : JSON.stringify(errJson.detail);
    }
  } catch {
    // ignore JSON parse errors on error response
  }
  return detail;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch("/health");
  if (!resp.ok) throw new Error(await parseErrorDetail(resp));
  return (await resp.json()) as HealthResponse;
}

export async function fetchModels(): Promise<ModelListResponse> {
  const resp = await fetch("/v1/models");
  if (!resp.ok) throw new Error(await parseErrorDetail(resp));
  return (await resp.json()) as ModelListResponse;
}

export async function fetchAutoTune(
  prompt: string,
  mode: "auto" | "chat" | "completion",
): Promise<AutoTuneInfo> {
  const resp = await fetch("/v1/autotune", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, mode }),
  });
  if (!resp.ok) throw new Error(await parseErrorDetail(resp));
  return (await resp.json()) as AutoTuneInfo;
}

export async function inspectNextTokens(
  body: Partial<NextTokenRequest> & { model: string },
): Promise<NextTokenResponse> {
  const resp = await fetch("/v1/inspect/next-tokens", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) throw new Error(await parseErrorDetail(resp));
  return (await resp.json()) as NextTokenResponse;
}

export async function inspectAttention(body: {
  model: string;
  text?: string;
  token_ids?: number[] | null;
  apply_sft_template?: boolean;
  layer?: number | null;
  head?: number | null;
}): Promise<AttentionInspectResponse> {
  const resp = await fetch("/v1/inspect/attention", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) throw new Error(await parseErrorDetail(resp));
  return (await resp.json()) as AttentionInspectResponse;
}

type RawSSEChunk = Record<string, unknown> & {
  choices?: Array<{
    delta?: { content?: string | null; token_info?: TokenStepInfo | null };
    finish_reason?: ("stop" | "length" | "cancelled") | null;
  }>;
  text?: string;
  token_info?: TokenStepInfo | null;
  finish_reason?: ("stop" | "length" | "cancelled") | null;
  usage?: UsageStats | null;
  auto_tune?: AutoTuneInfo | null;
};

export async function streamInference(
  params: {
    mode: "chat" | "completion";
    model: string;
    prompt: string;
    messages?: Array<{ role: "system" | "user" | "assistant"; content: string }>;
    maxTokens: number;
    autoTune: boolean;
    bestOf: number;
    sampling: SamplingParams;
    prefixTokenIds?: number[] | null;
    returnTokenProbs?: boolean;
    topLogprobs?: number;
    signal?: AbortSignal;
  },
  callbacks: StreamCallbacks,
): Promise<{
  finish_reason: "stop" | "length" | "cancelled";
  usage: UsageStats | null;
  auto_tune: AutoTuneInfo | null;
}> {
  const endpoint = params.mode === "chat" ? "/v1/chat/completions" : "/v1/generate";
  const shared = {
    model: params.model,
    stream: true,
    auto_tune: params.autoTune,
    best_of: params.bestOf,
    return_token_probs: params.returnTokenProbs ?? true,
    top_logprobs: params.topLogprobs ?? 5,
    ...(params.prefixTokenIds && params.prefixTokenIds.length > 0
      ? { prefix_token_ids: params.prefixTokenIds }
      : {}),
    ...params.sampling,
  };

  const payload =
    params.mode === "chat"
      ? {
          ...shared,
          messages:
            params.messages && params.messages.length > 0
              ? params.messages
              : [{ role: "user", content: params.prompt }],
          max_tokens: params.maxTokens,
        }
      : {
          ...shared,
          prompt: params.prompt,
          max_new_tokens: params.maxTokens,
        };

  const resp = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: params.signal,
  });

  if (!resp.ok) {
    throw new Error(await parseErrorDetail(resp));
  }

  let finalReason: "stop" | "length" | "cancelled" = "stop";
  let finalUsage: UsageStats | null = null;
  let finalAutoTune: AutoTuneInfo | null = null;

  await consumeSSEStream<RawSSEChunk>(resp, (chunk) => {
    if (params.mode === "chat" && chunk.choices && chunk.choices[0]) {
      const ch = chunk.choices[0];
      const content = ch.delta?.content;
      const tokInfo = ch.delta?.token_info ?? null;
      if (typeof content === "string" || tokInfo !== null) {
        callbacks.onDelta(typeof content === "string" ? content : "", tokInfo);
      }
      if (ch.finish_reason) {
        finalReason = ch.finish_reason;
      }
    } else {
      const textPiece = typeof chunk.text === "string" ? chunk.text : "";
      const tokInfo = chunk.token_info ?? null;
      if (textPiece.length > 0 || tokInfo !== null) {
        callbacks.onDelta(textPiece, tokInfo);
      }
      if (chunk.finish_reason) {
        finalReason = chunk.finish_reason;
      }
    }
    if (chunk.usage) finalUsage = chunk.usage;
    if (chunk.auto_tune) finalAutoTune = chunk.auto_tune;
  });

  callbacks.onDone?.({
    finish_reason: finalReason,
    usage: finalUsage,
    auto_tune: finalAutoTune,
  });
  return {
    finish_reason: finalReason,
    usage: finalUsage,
    auto_tune: finalAutoTune,
  };
}
