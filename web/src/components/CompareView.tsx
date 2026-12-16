import { useRef, useState } from "preact/hooks";
import { streamInference, type ModelCard, type SamplingParams } from "../api/client";
import { buildHumanEvalJsonPayload } from "../utils/humanEvalExport";
import { renderSafeMarkdown } from "../utils/markdown";
import type { AbRatingRecord } from "../utils/storage";

interface CompareViewProps {
  models: ModelCard[];
  sampling: SamplingParams;
  maxTokens: number;
  ratings: AbRatingRecord[];
  onSaveRating: (rec: AbRatingRecord) => void;
}

export function CompareView(props: CompareViewProps) {
  const preModel =
    props.models.find((m) => m.mode === "completion")?.id ?? props.models[0]?.id ?? "";
  const sftModel =
    props.models.find((m) => m.mode === "chat")?.id ?? props.models[0]?.id ?? "";
  const hasTwoDistinctModels = props.models.length >= 2 && preModel !== sftModel;

  const [prompt, setPrompt] = useState("Thủ đô của Việt Nam là thành phố nào?");
  const [category, setCategory] = useState("qa");
  const [running, setRunning] = useState(false);
  const [leftText, setLeftText] = useState("");
  const [leftMeta, setLeftMeta] = useState("");
  const [rightText, setRightText] = useState("");
  const [rightMeta, setRightMeta] = useState("");
  const [error, setError] = useState<string | null>(null);

  const [winner, setWinner] = useState<"left" | "right" | "tie">("right");
  const [fluency, setFluency] = useState(4);
  const [coherence, setCoherence] = useState(4);
  const [grammar, setGrammar] = useState(4);
  const [notes, setNotes] = useState("");
  const [savedBanner, setSavedBanner] = useState<string | null>(null);

  const ctrlRef = useRef<AbortController | null>(null);

  const runComparison = async () => {
    const clean = prompt.trim();
    if (!clean || running || props.models.length === 0) return;

    const controller = new AbortController();
    ctrlRef.current = controller;
    setRunning(true);
    setError(null);
    setSavedBanner(null);
    setLeftText("");
    setLeftMeta("");
    setRightText("");
    setRightMeta("");

    try {
      const tasks: Promise<void>[] = [];

      tasks.push(
        streamInference(
          {
            mode: "completion",
            model: preModel,
            prompt: clean,
            maxTokens: props.maxTokens,
            autoTune: false,
            bestOf: 1,
            sampling: props.sampling,
            returnTokenProbs: false,
            signal: controller.signal,
          },
          {
            onDelta: (t) => setLeftText((prev) => prev + t),
            onDone: (res) => {
              const u = res.usage;
              setLeftMeta(
                u
                  ? `${u.completion_tokens} tok | ${u.tokens_per_sec} tok/s | ${res.finish_reason}`
                  : res.finish_reason,
              );
            },
          },
        ).then(() => undefined),
      );

      if (hasTwoDistinctModels) {
        tasks.push(
          streamInference(
            {
              mode: "chat",
              model: sftModel,
              prompt: clean,
              messages: [{ role: "user", content: clean }],
              maxTokens: props.maxTokens,
              autoTune: true,
              bestOf: 1,
              sampling: props.sampling,
              returnTokenProbs: false,
              signal: controller.signal,
            },
            {
              onDelta: (t) => setRightText((prev) => prev + t),
              onDone: (res) => {
                const u = res.usage;
                setRightMeta(
                  u
                    ? `${u.completion_tokens} tok | ${u.tokens_per_sec} tok/s | ${res.finish_reason}`
                    : res.finish_reason,
                );
              },
            },
          ).then(() => undefined),
        );
      }

      await Promise.all(tasks);
    } catch (err) {
      if (!(err instanceof Error && err.name === "AbortError")) {
        setError(err instanceof Error ? err.message : "Lỗi khi so sánh song song.");
      }
    } finally {
      ctrlRef.current = null;
      setRunning(false);
    }
  };

  const handleSaveRating = () => {
    if (!prompt.trim() || (!leftText.trim() && !rightText.trim())) return;
    const rec: AbRatingRecord = {
      id: `WEB_${String(props.ratings.length + 1).padStart(4, "0")}`,
      createdAt: Date.now(),
      category,
      prompt: prompt.trim(),
      leftModel: preModel || "unavailable",
      leftText: leftText.trim(),
      rightModel: hasTwoDistinctModels ? sftModel : preModel,
      rightText: hasTwoDistinctModels ? rightText.trim() : leftText.trim(),
      winner,
      fluency,
      coherence,
      grammar,
      notes: notes.trim(),
    };
    props.onSaveRating(rec);
    setSavedBanner(`Đã lưu phiếu ${rec.id} vào IndexedDB (${props.ratings.length + 1} mẫu).`);
  };

  const handleExportJson = () => {
    const payload = buildHumanEvalJsonPayload(
      props.ratings,
      hasTwoDistinctModels ? "right" : "left",
    );
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "human_eval_web_samples.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div class="view-scroll">
      <div class="wide-column">
        {!hasTwoDistinctModels && (
          <div class="warn-banner">
            <span>
              Máy chủ hiện chỉ bật 1 mô hình (<code>{preModel || "none"}</code>) trong{" "}
              <code>configs/serving.yaml</code> để tiết kiệm RAM; cột SFT song song đang tạm ẩn.
            </span>
          </div>
        )}

        <section class="card-box">
          <div class="group-row" style={{ flexWrap: "wrap" }}>
            <div>
              <h2 style={{ margin: "0 0 4px", fontSize: "17px" }}>
                So sánh Song song Pre-train vs SFT
              </h2>
              <p class="hint-text">
                Đối chiếu cùng một prompt trên mô hình viết tiếp (Pre-train) và hỏi đáp (SFT), kèm chấm A/B chuẩn <code>human_eval.py</code>.
              </p>
            </div>
            <div class="msg-actions">
              {running ? (
                <button
                  type="button"
                  class="btn btn-danger"
                  onClick={() => ctrlRef.current?.abort()}
                >
                  Dừng cả hai
                </button>
              ) : (
                <button
                  type="button"
                  class="btn btn-primary"
                  disabled={!prompt.trim() || props.models.length === 0}
                  onClick={() => void runComparison()}
                >
                  Chạy so sánh
                </button>
              )}
            </div>
          </div>

          <textarea
            class="textarea-compact"
            rows={2}
            value={prompt}
            onInput={(e) => setPrompt((e.target as HTMLTextAreaElement).value)}
            placeholder="Nhập prompt để đối chiếu hai mô hình..."
          />

          {error && <div class="error-banner">{error}</div>}
        </section>

        <div class="compare-grid">
          <div class="compare-col">
            <div class="compare-col-head">
              <strong>Trái: Pre-train ({preModel || "chưa bật"})</strong>
              <span class="hint-text">{leftMeta}</span>
            </div>
            <div class="compare-output">
              {leftText ? renderSafeMarkdown(leftText) : <span class="hint-text">Chưa có đầu ra.</span>}
            </div>
          </div>

          <div class="compare-col">
            <div class="compare-col-head">
              <strong>
                Phải: SFT Chat ({hasTwoDistinctModels ? sftModel : "đang tắt trong serving.yaml"})
              </strong>
              <span class="hint-text">{rightMeta}</span>
            </div>
            <div class="compare-output">
              {!hasTwoDistinctModels ? (
                <span class="hint-text">
                  Bật <code>enabled: true</code> cho cả hai mô hình trong <code>configs/serving.yaml</code> để đối chiếu trực tiếp.
                </span>
              ) : rightText ? (
                renderSafeMarkdown(rightText)
              ) : (
                <span class="hint-text">Chưa có đầu ra.</span>
              )}
            </div>
          </div>
        </div>

        <section class="card-box">
          <div class="group-row" style={{ flexWrap: "wrap" }}>
            <div>
              <h3 style={{ margin: "0 0 2px", fontSize: "15px" }}>
                Phiếu Chấm điểm A/B &amp; Xuất JSON (<code>src/analysis/human_eval.py</code>)
              </h3>
              <p class="hint-text">
                Lưu cục bộ bằng IndexedDB (tự chuyển RAM nếu bị chặn) · Đã lưu: {props.ratings.length} phiếu.
              </p>
            </div>
            <div class="msg-actions">
              <button
                type="button"
                class="btn btn-secondary"
                disabled={!leftText && !rightText}
                onClick={handleSaveRating}
              >
                Lưu phiếu chấm A/B
              </button>
              <button
                type="button"
                class="btn btn-primary"
                disabled={props.ratings.length === 0}
                onClick={handleExportJson}
              >
                Xuất JSON (human_eval.py)
              </button>
            </div>
          </div>

          <div class="rating-grid">
            <label class="panel-group">
              <span class="field-label">Nhóm câu hỏi</span>
              <select
                class="select-input"
                value={category}
                onChange={(e) => setCategory((e.target as HTMLSelectElement).value)}
              >
                <option value="qa">qa</option>
                <option value="explanation">explanation</option>
                <option value="continuation">continuation</option>
                <option value="writing">writing</option>
                <option value="summarization_reasoning">summarization_reasoning</option>
              </select>
            </label>

            <label class="panel-group">
              <span class="field-label">Bên tốt hơn</span>
              <select
                class="select-input"
                value={winner}
                onChange={(e) =>
                  setWinner((e.target as HTMLSelectElement).value as "left" | "right" | "tie")
                }
              >
                <option value="right">Phải (SFT) tốt hơn</option>
                <option value="left">Trái (Pre-train) tốt hơn</option>
                <option value="tie">Tương đương</option>
              </select>
            </label>

            <label class="panel-group">
              <span class="field-label">Trôi chảy (1–5)</span>
              <input
                type="number"
                class="text-input"
                min={1}
                max={5}
                value={fluency}
                onInput={(e) => setFluency(Number((e.target as HTMLInputElement).value))}
              />
            </label>

            <label class="panel-group">
              <span class="field-label">Mạch lạc (1–5)</span>
              <input
                type="number"
                class="text-input"
                min={1}
                max={5}
                value={coherence}
                onInput={(e) => setCoherence(Number((e.target as HTMLInputElement).value))}
              />
            </label>

            <label class="panel-group">
              <span class="field-label">Ngữ pháp (1–5)</span>
              <input
                type="number"
                class="text-input"
                min={1}
                max={5}
                value={grammar}
                onInput={(e) => setGrammar(Number((e.target as HTMLInputElement).value))}
              />
            </label>
          </div>

          <input
            type="text"
            class="text-input"
            value={notes}
            onInput={(e) => setNotes((e.target as HTMLInputElement).value)}
            placeholder="Ghi chú lỗi định tính (ảo giác, lặp từ, bám khuôn SFT...)"
          />

          {savedBanner && <p class="autotune-note">{savedBanner}</p>}
        </section>
      </div>
    </div>
  );
}
