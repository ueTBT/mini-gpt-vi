import type { AutoTuneInfo, ModelCard, SamplingParams } from "../api/client";
import type { CustomPreset } from "../utils/storage";

export const BUILTIN_PRESETS: Record<
  "balanced" | "precise" | "creative",
  SamplingParams & { max_tokens: number }
> = {
  balanced: {
    temperature: 0.7,
    min_p: 0.1,
    top_k: 40,
    top_p: 0.9,
    repetition_penalty: 1.2,
    no_repeat_ngram_size: 3,
    max_tokens: 96,
  },
  precise: {
    temperature: 0.15,
    min_p: 0.15,
    top_k: 20,
    top_p: 0.8,
    repetition_penalty: 1.2,
    no_repeat_ngram_size: 3,
    max_tokens: 96,
  },
  creative: {
    temperature: 0.9,
    min_p: 0.06,
    top_k: 60,
    top_p: 0.92,
    repetition_penalty: 1.18,
    no_repeat_ngram_size: 3,
    max_tokens: 128,
  },
};

interface SidebarProps {
  open: boolean;
  healthText: string;
  healthOk: boolean;
  mode: "chat" | "completion";
  models: ModelCard[];
  selectedModel: string;
  autoTune: boolean;
  autoTuneBanner: AutoTuneInfo | null;
  bestOfRerank: boolean;
  keepHistory: boolean;
  params: SamplingParams & { max_tokens: number };
  activePreset: string;
  customPresets: CustomPreset[];
  systemPrompt: string;
  storageFallback: boolean;
  onCloseMobile: () => void;
  onModeChange: (mode: "chat" | "completion") => void;
  onModelChange: (modelId: string) => void;
  onToggleAutoTune: (checked: boolean) => void;
  onToggleRerank: (checked: boolean) => void;
  onToggleHistory: (checked: boolean) => void;
  onSelectPreset: (key: "balanced" | "precise" | "creative") => void;
  onSaveCustomPreset: (name: string) => void;
  onApplyCustomPreset: (preset: CustomPreset) => void;
  onParamChange: (patch: Partial<SamplingParams & { max_tokens: number }>) => void;
  onResetParams: () => void;
  onSystemPromptChange: (val: string) => void;
  onNewChat: () => void;
}

function formatNum(n: number): string {
  if (!Number.isFinite(n)) return "";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

export function Sidebar(props: SidebarProps) {
  const selectedMeta = props.models.find((m) => m.id === props.selectedModel);
  const metaLine = selectedMeta
    ? `${selectedMeta.arch === "modern" ? "Modern (RMS/RoPE/SwiGLU)" : "Classic (Pre-LN)"}, T=${selectedMeta.block_size}, ${formatNum(selectedMeta.n_params)} tham số`
    : "Đang nạp thông tin kiến trúc...";

  const labHref =
    typeof window !== "undefined"
      ? `${window.location.protocol}//${window.location.hostname}:7860`
      : "http://localhost:7860";

  return (
    <aside class="sidebar" id="sidebar" aria-label="Bảng điều khiển mô hình">
      <div class="sidebar-header">
        <div class="brand">
          <span class="brand-mark" aria-hidden="true">
            MG
          </span>
          <div>
            <div class="brand-title">Mini-GPT Tiếng Việt</div>
            <div class={`brand-sub ${props.healthOk ? "ok" : "err"}`} id="health-status">
              {props.healthText}
            </div>
          </div>
        </div>
        <button
          class="icon-btn mobile-only"
          type="button"
          aria-label="Đóng thanh bên"
          onClick={props.onCloseMobile}
        >
          ✕
        </button>
      </div>

      <div class="sidebar-scroll">
        <section class="panel-group">
          <label class="field-label" htmlFor="model-select">
            Chế độ &amp; Mô hình
          </label>
          <div class="segmented" role="group" aria-label="Chế độ suy luận">
            <button
              type="button"
              id="btn-mode-chat"
              class={`seg-btn ${props.mode === "chat" ? "active" : ""}`}
              onClick={() => props.onModeChange("chat")}
            >
              Hỏi đáp SFT
            </button>
            <button
              type="button"
              id="btn-mode-completion"
              class={`seg-btn ${props.mode === "completion" ? "active" : ""}`}
              onClick={() => props.onModeChange("completion")}
            >
              Viết tiếp
            </button>
          </div>
          <select
            id="model-select"
            class="select-input"
            aria-label="Chọn mô hình"
            value={props.selectedModel}
            onChange={(e) => props.onModelChange((e.target as HTMLSelectElement).value)}
          >
            {props.models.length === 0 ? (
              <option value={props.selectedModel}>{props.selectedModel}</option>
            ) : (
              props.models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.id} ({m.mode === "chat" ? "Chat" : "Write"})
                </option>
              ))
            )}
          </select>
          <p class="hint-text" id="model-meta-line">
            {metaLine}
          </p>
        </section>

        <section class="panel-group autotune-box">
          <label class="toggle-row">
            <input
              type="checkbox"
              id="toggle-autotune"
              checked={props.autoTune}
              onChange={(e) => props.onToggleAutoTune((e.target as HTMLInputElement).checked)}
            />
            <span>
              <strong>Auto-Tune theo ngữ nghĩa prompt</strong>
            </span>
          </label>
          <label class="toggle-row">
            <input
              type="checkbox"
              id="toggle-rerank"
              checked={props.bestOfRerank}
              onChange={(e) => props.onToggleRerank((e.target as HTMLInputElement).checked)}
            />
            <span>Chọn bản sát nghĩa nhất (Best-of-3)</span>
          </label>
          {props.mode === "chat" && (
            <label
              class="toggle-row"
              id="toggle-history"
              title="Mô hình 20M được huấn luyện SFT 1-lượt; tắt để mỗi câu hỏi xử lý độc lập."
            >
              <input
                type="checkbox"
                checked={props.keepHistory}
                onChange={(e) => props.onToggleHistory((e.target as HTMLInputElement).checked)}
              />
              <span>Nhớ lịch sử hội thoại nhiều lượt</span>
            </label>
          )}
          <p class="autotune-note" id="autotune-status">
            {!props.autoTune
              ? "Chế độ thủ công: đang dùng giá trị bạn tự chỉnh trên thanh trượt."
              : props.autoTuneBanner
                ? `${props.autoTuneBanner.label} (T=${props.autoTuneBanner.temperature.toFixed(2)}, min-p=${props.autoTuneBanner.min_p.toFixed(2)}, rp=${props.autoTuneBanner.repetition_penalty.toFixed(2)}): ${props.autoTuneBanner.reason}`
                : "Đang bật Auto-Tune: tự động nhận diện Hỏi đáp / Giải thích / Viết tiếp."}
          </p>
        </section>

        <section class="panel-group">
          <div class="group-row">
            <span class="field-label">Cấu hình sinh chữ</span>
            <div class="msg-actions">
              <button
                type="button"
                class="text-btn"
                onClick={() => {
                  const defaultName = `Mẫu T=${props.params.temperature.toFixed(2)}`;
                  const chosen =
                    typeof window !== "undefined" && typeof window.prompt === "function"
                      ? window.prompt("Tên mẫu preset muốn lưu:", defaultName)
                      : defaultName;
                  if (chosen && chosen.trim()) {
                    props.onSaveCustomPreset(chosen.trim());
                  }
                }}
              >
                Lưu mẫu
              </button>
              <button type="button" class="text-btn" id="reset-params-btn" onClick={props.onResetParams}>
                Đặt lại
              </button>
            </div>
          </div>
          <div class="preset-row" role="group" aria-label="Mẫu thông số nhanh">
            {(["balanced", "precise", "creative"] as const).map((key) => (
              <button
                key={key}
                type="button"
                class={`preset-btn ${props.activePreset === key ? "active" : ""}`}
                onClick={() => props.onSelectPreset(key)}
              >
                {key === "balanced" ? "Cân bằng" : key === "precise" ? "Chính xác" : "Sáng tạo"}
              </button>
            ))}
          </div>

          {props.customPresets.length > 0 && (
            <div class="steering-cands">
              {props.customPresets.map((cp) => (
                <button
                  key={cp.id}
                  type="button"
                  class={`trail-pill ${props.activePreset === cp.id ? "active" : ""}`}
                  style={{ cursor: "pointer" }}
                  onClick={() => props.onApplyCustomPreset(cp)}
                >
                  {cp.name}
                </button>
              ))}
            </div>
          )}

          <div class="slider-field">
            <div class="slider-head">
              <label htmlFor="param-temp">Nhiệt độ (Temperature)</label>
              <output>{props.params.temperature.toFixed(2)}</output>
            </div>
            <input
              id="param-temp"
              type="range"
              min="0"
              max="1.6"
              step="0.05"
              value={props.params.temperature}
              onInput={(e) =>
                props.onParamChange({ temperature: Number((e.target as HTMLInputElement).value) })
              }
            />
          </div>

          <div class="slider-field">
            <div class="slider-head">
              <label htmlFor="param-min-p">Ngưỡng Min-p</label>
              <output>{(props.params.min_p ?? 0).toFixed(2)}</output>
            </div>
            <input
              id="param-min-p"
              type="range"
              min="0"
              max="0.5"
              step="0.02"
              value={props.params.min_p ?? 0}
              onInput={(e) => {
                const v = Number((e.target as HTMLInputElement).value);
                props.onParamChange({ min_p: v > 0 ? v : null });
              }}
            />
          </div>

          <div class="slider-field">
            <div class="slider-head">
              <label htmlFor="param-top-k">Top-k</label>
              <output>{props.params.top_k ?? 40}</output>
            </div>
            <input
              id="param-top-k"
              type="range"
              min="1"
              max="200"
              step="1"
              value={props.params.top_k ?? 40}
              onInput={(e) =>
                props.onParamChange({ top_k: Number((e.target as HTMLInputElement).value) })
              }
            />
          </div>

          <div class="slider-field">
            <div class="slider-head">
              <label htmlFor="param-top-p">Top-p (Nucleus)</label>
              <output>{(props.params.top_p ?? 0.9).toFixed(2)}</output>
            </div>
            <input
              id="param-top-p"
              type="range"
              min="0.1"
              max="1.0"
              step="0.05"
              value={props.params.top_p ?? 0.9}
              onInput={(e) =>
                props.onParamChange({ top_p: Number((e.target as HTMLInputElement).value) })
              }
            />
          </div>

          <div class="slider-field">
            <div class="slider-head">
              <label htmlFor="param-rep">Phạt lặp (Repetition penalty)</label>
              <output>{props.params.repetition_penalty.toFixed(2)}</output>
            </div>
            <input
              id="param-rep"
              type="range"
              min="1.0"
              max="2.0"
              step="0.05"
              value={props.params.repetition_penalty}
              onInput={(e) =>
                props.onParamChange({
                  repetition_penalty: Number((e.target as HTMLInputElement).value),
                })
              }
            />
          </div>

          <div class="slider-field">
            <div class="slider-head">
              <label htmlFor="param-ngram">Chặn lặp N-gram</label>
              <output>{props.params.no_repeat_ngram_size}</output>
            </div>
            <input
              id="param-ngram"
              type="range"
              min="0"
              max="6"
              step="1"
              value={props.params.no_repeat_ngram_size}
              onInput={(e) =>
                props.onParamChange({
                  no_repeat_ngram_size: Number((e.target as HTMLInputElement).value),
                })
              }
            />
          </div>

          <div class="slider-field">
            <div class="slider-head">
              <label htmlFor="param-max-tokens">Độ dài tối đa (Token)</label>
              <output>{props.params.max_tokens}</output>
            </div>
            <input
              id="param-max-tokens"
              type="range"
              min="16"
              max="256"
              step="8"
              value={props.params.max_tokens}
              onInput={(e) =>
                props.onParamChange({ max_tokens: Number((e.target as HTMLInputElement).value) })
              }
            />
          </div>
        </section>

        {props.mode === "chat" && (
          <section class="panel-group" id="system-prompt-group">
            <label class="field-label" htmlFor="system-prompt">
              Chỉ dẫn hệ thống (tùy chọn)
            </label>
            <textarea
              id="system-prompt"
              class="textarea-compact"
              rows={2}
              value={props.systemPrompt}
              onInput={(e) => props.onSystemPromptChange((e.target as HTMLTextAreaElement).value)}
              placeholder="Ví dụ: Trả lời ngắn gọn, đúng trọng tâm bằng tiếng Việt."
            />
          </section>
        )}

        {props.storageFallback && (
          <p class="hint-text">
            Lưu trữ tạm trong phiên (IndexedDB đang bị tắt bởi trình duyệt).
          </p>
        )}
      </div>

      <div class="sidebar-footer">
        <button type="button" class="btn btn-secondary btn-block" id="new-chat-btn" onClick={props.onNewChat}>
          Cuộc trò chuyện mới
        </button>
        <a
          class="lab-link"
          id="gradio-lab-link"
          href={labHref}
          target="_blank"
          rel="noopener noreferrer"
        >
          Mở phòng thí nghiệm Gradio (Attention &amp; Benchmark)
        </a>
      </div>
    </aside>
  );
}
