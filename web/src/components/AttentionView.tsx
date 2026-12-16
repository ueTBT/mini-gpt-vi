import { useState } from "preact/hooks";
import {
  inspectAttention,
  type AttentionInspectResponse,
  type ModelCard,
} from "../api/client";

interface AttentionViewProps {
  models: ModelCard[];
  defaultModel: string;
}

const SAMPLE_SENTENCES = [
  "Trí tuệ nhân tạo đang thay đổi cách con người làm việc.",
  "Thủ đô của Việt Nam là thành phố nào?",
  "Các bạn sinh viên tình nguyện vẫn có mặt từ sớm.",
];

export function AttentionView(props: AttentionViewProps) {
  const [modelId, setModelId] = useState(props.defaultModel || "mini-gpt-vi-sft");
  const [text, setText] = useState(SAMPLE_SENTENCES[0]);
  const [applySft, setApplySft] = useState(false);
  const [layer, setLayer] = useState<number | null>(null);
  const [head, setHead] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<AttentionInspectResponse | null>(null);
  const [hoverInfo, setHoverInfo] = useState<string | null>(null);

  const fetchMatrix = async (nextLayer: number | null, nextHead: number | null) => {
    const clean = text.trim();
    if (!clean) return;
    setLoading(true);
    setError(null);
    try {
      const res = await inspectAttention({
        model: modelId,
        text: clean,
        apply_sft_template: applySft,
        layer: nextLayer,
        head: nextHead,
      });
      setData(res);
      setLayer(res.selected_layer);
      setHead(res.selected_head);
      setHoverInfo(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Lỗi trích xuất Attention Map.");
    } finally {
      setLoading(false);
    }
  };

  const curStat = data?.head_stats.find(
    (s) => s.layer === data.selected_layer && s.head === data.selected_head,
  );

  const cellSize = 32;
  const labelMargin = 92;
  const nTok = data?.token_labels.length ?? 0;
  const svgSize = labelMargin + nTok * cellSize + 12;

  return (
    <div class="view-scroll">
      <div class="wide-column">
        <section class="card-box">
          <div class="group-row">
            <div>
              <h2 style={{ margin: "0 0 4px", fontSize: "17px" }}>
                Attention Heatmap Causal (SVG tương tác)
              </h2>
              <p class="hint-text">
                Trích xuất từ đường eager <code>POST /v1/inspect/attention</code> (giới hạn an toàn tối đa 64 token).
              </p>
            </div>
            <button
              type="button"
              class="btn btn-primary"
              disabled={loading || !text.trim()}
              onClick={() => void fetchMatrix(layer, head)}
            >
              {loading ? "Đang trích xuất..." : "Phân tích Attention"}
            </button>
          </div>

          <div class="prompt-chips">
            {SAMPLE_SENTENCES.map((s) => (
              <button
                key={s}
                type="button"
                class="chip-btn"
                onClick={() => setText(s)}
              >
                {s}
              </button>
            ))}
          </div>

          <div class="rating-grid">
            <label class="panel-group">
              <span class="field-label">Mô hình</span>
              <select
                class="select-input"
                value={modelId}
                onChange={(e) => setModelId((e.target as HTMLSelectElement).value)}
              >
                {props.models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id}
                  </option>
                ))}
              </select>
            </label>

            <label class="panel-group">
              <span class="field-label">Layer (L)</span>
              <select
                class="select-input"
                value={layer ?? 0}
                onChange={(e) => {
                  const l = Number((e.target as HTMLSelectElement).value);
                  setLayer(l);
                  if (data) void fetchMatrix(l, head ?? 0);
                }}
              >
                {Array.from({ length: data?.n_layer ?? 8 }, (_, i) => (
                  <option key={i} value={i}>
                    Layer {i}
                  </option>
                ))}
              </select>
            </label>

            <label class="panel-group">
              <span class="field-label">Head (H)</span>
              <select
                class="select-input"
                value={head ?? 0}
                onChange={(e) => {
                  const hVal = Number((e.target as HTMLSelectElement).value);
                  setHead(hVal);
                  if (data) void fetchMatrix(layer ?? 0, hVal);
                }}
              >
                {Array.from({ length: data?.n_head ?? 6 }, (_, i) => (
                  <option key={i} value={i}>
                    Head {i}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <textarea
            class="textarea-compact"
            rows={2}
            value={text}
            onInput={(e) => setText((e.target as HTMLTextAreaElement).value)}
            placeholder="Nhập câu tiếng Việt (<= 64 token) để xem trọng số Self-Attention..."
          />

          <label class="toggle-row">
            <input
              type="checkbox"
              checked={applySft}
              onChange={(e) => setApplySft((e.target as HTMLInputElement).checked)}
            />
            <span>Bọc khuôn SFT (&lt;|user|&gt;...&lt;|assistant|&gt;)</span>
          </label>

          {error && <div class="error-banner">{error}</div>}
        </section>

        {data && (
          <section class="card-box">
            <div class="group-row" style={{ flexWrap: "wrap" }}>
              <div>
                <strong>
                  L{data.selected_layer}·H{data.selected_head}
                </strong>{" "}
                <span class="hint-text">({data.token_ids.length} token)</span>
              </div>
              {curStat && (
                <div class="msg-meta" style={{ width: "auto" }}>
                  <span class="telemetry-stat">Entropy: {curStat.entropy.toFixed(3)}</span>
                  <span class="telemetry-stat">Prev(t-1): {curStat.prev_token_score.toFixed(3)}</span>
                  <span class="telemetry-stat">BOS Sink: {curStat.bos_anchor_score.toFixed(3)}</span>
                  <span class="telemetry-stat">Long-range: {curStat.long_range_score.toFixed(3)}</span>
                </div>
              )}
            </div>

            {data.representative_heads.length > 0 && (
              <div class="steering-cands">
                <span class="hint-text">Head tiêu biểu:</span>
                {data.representative_heads.map((rh) => (
                  <button
                    key={`${rh.layer}-${rh.head}`}
                    type="button"
                    class={`preset-btn ${rh.layer === data.selected_layer && rh.head === data.selected_head ? "active" : ""}`}
                    onClick={() => void fetchMatrix(rh.layer, rh.head)}
                  >
                    L{rh.layer}·H{rh.head} ({rh.role ?? "Tiêu biểu"})
                  </button>
                ))}
              </div>
            )}

            <p class="hint-text">
              {hoverInfo ?? "Rê chuột lên ô bất kỳ trong tam giác dưới để xem xác suất softmax chính xác."}
            </p>

            <div class="heatmap-scroll">
              <svg
                width={svgSize}
                height={svgSize}
                viewBox={`0 0 ${svgSize} ${svgSize}`}
                role="img"
                aria-label={`Ma trận Causal Attention L${data.selected_layer} H${data.selected_head}`}
              >
                {data.token_labels.map((qTok, i) => (
                  <g key={`row-${i}`}>
                    <text
                      x={labelMargin - 6}
                      y={labelMargin + i * cellSize + cellSize * 0.65}
                      text-anchor="end"
                      font-size="11"
                      font-family="monospace"
                      fill="#0f172a"
                    >
                      {qTok.slice(0, 12)}
                    </text>
                    <text
                      x={labelMargin + i * cellSize + cellSize / 2}
                      y={labelMargin - 8}
                      text-anchor="start"
                      transform={`rotate(-45 ${labelMargin + i * cellSize + cellSize / 2} ${labelMargin - 8})`}
                      font-size="11"
                      font-family="monospace"
                      fill="#334155"
                    >
                      {qTok.slice(0, 12)}
                    </text>
                    {data.token_labels.map((kTok, j) => {
                      const isMasked = j > i;
                      const weight = data.matrix[i]?.[j] ?? 0;
                      const alpha = isMasked ? 0 : Math.min(1, Math.max(0.03, weight));
                      const fill = isMasked
                        ? "#f1f5f9"
                        : `rgba(15, 118, 110, ${alpha.toFixed(3)})`;
                      return (
                        <rect
                          key={`cell-${i}-${j}`}
                          x={labelMargin + j * cellSize}
                          y={labelMargin + i * cellSize}
                          width={cellSize - 1}
                          height={cellSize - 1}
                          rx={3}
                          fill={fill}
                          stroke={isMasked ? "none" : "#e2e8f0"}
                          onMouseEnter={() =>
                            setHoverInfo(
                              isMasked
                                ? `Query[${i}]="${qTok}" -> Key[${j}]="${kTok}": BỊ CHE CAUSAL (-inf)`
                                : `Query[${i}]="${qTok}" -> Key[${j}]="${kTok}": trọng số = ${(weight * 100).toFixed(2)}%`,
                            )
                          }
                        />
                      );
                    })}
                  </g>
                ))}
              </svg>
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
