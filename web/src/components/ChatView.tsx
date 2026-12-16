import { useRef, useState } from "preact/hooks";
import type { AutoTuneInfo, TokenStepInfo } from "../api/client";
import { renderSafeMarkdown } from "../utils/markdown";
import type { StoredMessage } from "../utils/storage";

interface ChatViewProps {
  mode: "chat" | "completion";
  messages: StoredMessage[];
  promptInput: string;
  isGenerating: boolean;
  errorBanner: string | null;
  onPromptInputChange: (val: string) => void;
  onSend: (promptText: string) => void;
  onStop: () => void;
  onDismissError: () => void;
  onInspectText: (text: string) => void;
  onRegenerateLast: () => void;
  onSteerBranch: (
    messageIndex: number,
    stepIndex: number,
    candidateTokenId: number,
    candidateTokenLabel: string,
    isEos: boolean,
  ) => void;
  onSuggestionClick: (text: string) => void;
}

const PROMPT_CHIPS = {
  chat: [
    "Thủ đô của Việt Nam là thành phố nào?",
    "Giải thích ngắn gọn khái niệm mạng nơ-ron nhân tạo.",
    "Viết một đoạn giới thiệu ngắn về Vịnh Hạ Long.",
    "Liệt kê 3 lợi ích của việc đọc sách mỗi ngày.",
  ],
  completion: [
    "Trí tuệ nhân tạo đang thay đổi",
    "Việt Nam là một quốc gia",
    "Trong lịch sử phát triển khoa học,",
    "Hà Nội vào mùa thu thường",
  ],
};

function formatChipLabel(tok: string): string {
  if (tok === " ") return "␣";
  if (tok === "\n") return "↵";
  return tok;
}

function TelemetryBar(props: {
  msg: StoredMessage;
  canRegenerate: boolean;
  steeringOpen: boolean;
  onToggleSteering: () => void;
  onCopy: () => void;
  onInspect: () => void;
  onRegenerate: () => void;
  copied: boolean;
}) {
  const { msg } = props;
  const u = msg.usage;
  const at = msg.autoTune as (AutoTuneInfo & { label?: string }) | null | undefined;
  const hasTokens = Array.isArray(msg.tokenSteps) && msg.tokenSteps.length > 0 && Array.isArray(msg.promptTokenIds);

  return (
    <div class="msg-meta">
      {at && (
        <span class="msg-autotune-pill">
          Auto-Tune: {at.label} (T={at.temperature.toFixed(2)})
          {u?.best_of_winner
            ? ` · Thắng nhánh #${u.best_of_winner.candidate_index}/${u.best_of_winner.total_candidates}`
            : ""}
        </span>
      )}
      {!at && u?.best_of_winner && (
        <span class="msg-autotune-pill">
          Best-of-{u.best_of_winner.total_candidates} · Nhánh #{u.best_of_winner.candidate_index} (T={u.best_of_winner.temperature.toFixed(2)})
        </span>
      )}

      {u && (
        <>
          {typeof u.ttft_sec === "number" && (
            <span class="telemetry-stat">TTFT {(u.ttft_sec * 1000).toFixed(0)} ms</span>
          )}
          <span class="telemetry-stat">{u.tokens_per_sec} tok/s</span>
          <span class="telemetry-stat">{u.completion_tokens} tok</span>
        </>
      )}

      {msg.finishReason && (
        <span class="telemetry-stat">
          {msg.finishReason === "stop"
            ? "EOS"
            : msg.finishReason === "cancelled"
              ? "cancelled"
              : "length"}
        </span>
      )}

      <span class="msg-actions">
        {hasTokens && (
          <button type="button" class="text-btn" onClick={props.onToggleSteering}>
            {props.steeringOpen ? "Ẩn Token Steering" : "Token Steering"}
          </button>
        )}
        <button type="button" class="text-btn" onClick={props.onCopy}>
          {props.copied ? "Đã chép" : "Sao chép"}
        </button>
        <button type="button" class="text-btn" onClick={props.onInspect}>
          Soi tiếp
        </button>
        {props.canRegenerate && (
          <button type="button" class="text-btn" onClick={props.onRegenerate}>
            Sinh lại
          </button>
        )}
      </span>
    </div>
  );
}

export function ChatView(props: ChatViewProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [steeringMsgId, setSteeringMsgId] = useState<string | null>(null);
  const [selectedStepIdx, setSelectedStepIdx] = useState<number | null>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const chips = PROMPT_CHIPS[props.mode] ?? PROMPT_CHIPS.chat;

  const submitForm = (e: Event) => {
    e.preventDefault();
    const cleaned = props.promptInput.trim();
    if (!cleaned || props.isGenerating) return;
    props.onSend(cleaned);
  };

  return (
    <>
      <section class="chat-scroll" aria-live="polite">
        <div class="chat-column">
          {props.messages.length === 0 ? (
            <div class="empty-state" id="empty-state">
              <h1>Thử nghiệm trực tiếp Mini-GPT Tiếng Việt</h1>
              <p class="lead">
                Mô hình ngôn ngữ tự hồi quy huấn luyện trên ngữ liệu Wikipedia &amp; văn bản tiếng Việt.
                Chọn câu gợi ý bên dưới, nhập yêu cầu hoặc mở <strong>Token Steering</strong> để đổi ứng viên ngay trên từng từ.
              </p>
              <div class="prompt-chips">
                {chips.map((text) => (
                  <button
                    key={text}
                    type="button"
                    class="chip-btn"
                    onClick={() => {
                      props.onSuggestionClick(text);
                      inputRef.current?.focus();
                    }}
                  >
                    {text}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div class="message-list" id="message-list">
              {props.messages.map((msg, msgIdx) => {
                const isLastAssistant =
                  msg.role === "assistant" && msgIdx === props.messages.length - 1 && !props.isGenerating;
                const showSteering = steeringMsgId === msg.id && Array.isArray(msg.tokenSteps);
                const activeStep: TokenStepInfo | undefined =
                  showSteering && selectedStepIdx !== null
                    ? msg.tokenSteps?.[selectedStepIdx]
                    : undefined;

                return (
                  <div
                    key={msg.id}
                    class={`msg ${msg.role === "user" ? "msg-user" : "msg-assistant"}`}
                  >
                    <div class="msg-role">
                      {msg.role === "user" ? "Bạn" : `Mini-GPT (${msg.model ?? "20M"})`}
                    </div>

                    <div
                      class={`msg-bubble ${
                        props.isGenerating && msgIdx === props.messages.length - 1 ? "streaming" : ""
                      }`}
                    >
                      {msg.role === "user" ? (
                        msg.content
                      ) : showSteering ? (
                        <div>
                          <div class="hint-text" style={{ marginBottom: "8px" }}>
                            Bấm vào token bất kỳ để xem Top-N ứng viên và rẽ nhánh lại câu từ vị trí đó:
                          </div>
                          <div class="token-stream-box">
                            {(msg.tokenSteps ?? []).map((step, stepIdx) => (
                              <button
                                key={`${msg.id}-tok-${stepIdx}`}
                                type="button"
                                class={`token-chip ${selectedStepIdx === stepIdx ? "active" : ""}`}
                                onClick={() =>
                                  setSelectedStepIdx((prev) => (prev === stepIdx ? null : stepIdx))
                                }
                              >
                                {formatChipLabel(step.token)}
                                <span class="token-chip-prob">
                                  {(step.probability * 100).toFixed(0)}%
                                </span>
                              </button>
                            ))}
                          </div>
                          {activeStep && selectedStepIdx !== null && (
                            <div class="steering-popover">
                              <div class="group-row">
                                <span class="field-label">
                                  Đổi vị trí #{selectedStepIdx + 1} (đang chọn: “
                                  {formatChipLabel(activeStep.token)}”)
                                </span>
                                <button
                                  type="button"
                                  class="text-btn"
                                  onClick={() => setSelectedStepIdx(null)}
                                >
                                  Đóng
                                </button>
                              </div>
                              <div class="steering-cands">
                                {(activeStep.top_candidates ?? []).map((cand) => (
                                  <button
                                    key={cand.token_id}
                                    type="button"
                                    class="preset-btn"
                                    disabled={props.isGenerating}
                                    onClick={() => {
                                      setSelectedStepIdx(null);
                                      setSteeringMsgId(null);
                                      props.onSteerBranch(
                                        msgIdx,
                                        selectedStepIdx,
                                        cand.token_id,
                                        cand.token,
                                        cand.is_eos,
                                      );
                                    }}
                                  >
                                    {formatChipLabel(cand.token)} ({(cand.probability * 100).toFixed(1)}%)
                                  </button>
                                ))}
                              </div>
                            </div>
                          )}
                        </div>
                      ) : msg.content ? (
                        renderSafeMarkdown(msg.content)
                      ) : (
                        !(props.isGenerating && msgIdx === props.messages.length - 1) &&
                        "(Mô hình trả về chuỗi rỗng — thử tăng Nhiệt độ hoặc giảm Phạt lặp.)"
                      )}
                    </div>

                    {msg.role === "assistant" && (
                      <TelemetryBar
                        msg={msg}
                        canRegenerate={isLastAssistant}
                        steeringOpen={steeringMsgId === msg.id}
                        copied={copiedId === msg.id}
                        onToggleSteering={() => {
                          setSelectedStepIdx(null);
                          setSteeringMsgId((prev) => (prev === msg.id ? null : msg.id));
                        }}
                        onCopy={async () => {
                          try {
                            await navigator.clipboard.writeText(msg.content);
                            setCopiedId(msg.id);
                            setTimeout(() => setCopiedId(null), 1400);
                          } catch {
                            // clipboard blocked
                          }
                        }}
                        onInspect={() => props.onInspectText(msg.content)}
                        onRegenerate={props.onRegenerateLast}
                      />
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </section>

      <footer class="composer-wrap">
        <div class="composer-inner">
          {props.errorBanner && (
            <div class="error-banner" role="alert">
              <span>{props.errorBanner}</span>
              <button type="button" class="text-btn" onClick={props.onDismissError}>
                Đóng
              </button>
            </div>
          )}

          <form class="composer-form" onSubmit={submitForm}>
            <textarea
              ref={inputRef}
              id="prompt-input"
              class="composer-input"
              rows={1}
              value={props.promptInput}
              placeholder={
                props.mode === "chat"
                  ? "Nhập câu hỏi tiếng Việt (Enter để gửi, Shift+Enter xuống dòng)..."
                  : "Nhập đoạn văn mở đầu để mô hình viết tiếp..."
              }
              aria-label="Nội dung tin nhắn hoặc đoạn văn mở đầu"
              onInput={(e) => {
                const el = e.target as HTMLTextAreaElement;
                props.onPromptInputChange(el.value);
                el.style.height = "auto";
                el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  const cleaned = props.promptInput.trim();
                  if (cleaned && !props.isGenerating) props.onSend(cleaned);
                }
              }}
            />
            <div class="composer-buttons">
              {props.isGenerating ? (
                <button type="button" class="btn btn-danger" id="stop-btn" onClick={props.onStop}>
                  Dừng tạo
                </button>
              ) : (
                <button type="submit" class="btn btn-primary" id="send-btn" disabled={!props.promptInput.trim()}>
                  Gửi
                </button>
              )}
            </div>
          </form>
        </div>
      </footer>
    </>
  );
}
