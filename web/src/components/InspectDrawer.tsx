import { useEffect, useState } from "preact/hooks";
import {
  inspectNextTokens,
  type NextTokenItem,
  type NextTokenResponse,
  type SamplingParams,
} from "../api/client";

interface InspectDrawerProps {
  open: boolean;
  modelId: string;
  initialText: string;
  sampling: SamplingParams;
  onClose: () => void;
}

function shouldUseSftForInspect(text: string): boolean {
  const low = text.trim().toLowerCase();
  if (!low) return false;
  if (low.includes("?")) return true;
  const cues = [
    "giải thích",
    "khái niệm",
    "định nghĩa",
    "tóm tắt",
    "viết một",
    "viết bài",
    "viết đoạn",
    "liệt kê",
    "kể tên",
    "cho biết",
    "so sánh",
    "phân biệt",
    "là gì",
    "là ai",
    "ở đâu",
    "khi nào",
    "tại sao",
    "vì sao",
    "bao nhiêu",
    "thành phố nào",
    "như thế nào",
    "làm thế nào",
    "hãy ",
  ];
  return cues.some((c) => low.includes(c));
}

function formatTokenLabel(tok: string): string {
  if (tok === " ") return "␣ (space)";
  if (tok === "<|endoftext|>") return "<|endoftext|> (EOS)";
  if (tok === "\n") return "↵ (newline)";
  return JSON.stringify(tok).slice(1, -1) || "<empty>";
}

export function InspectDrawer(props: InspectDrawerProps) {
  const [text, setText] = useState(props.initialText || "Thủ đô của Việt Nam là");
  const [applySft, setApplySft] = useState(false);
  const [sftManual, setSftManual] = useState(false);
  const [rawProbs, setRawProbs] = useState(true);
  const [busy, setBusy] = useState(false);
  const [session, setSession] = useState<NextTokenResponse | null>(null);
  const [history, setHistory] = useState<NextTokenResponse[]>([]);
  const [trail, setTrail] = useState<string[]>([]);
  const [note, setNote] = useState(
    "Bấm “Tính xác suất” hoặc chọn trực tiếp một token ứng viên bên dưới để ghép nối.",
  );

  useEffect(() => {
    if (props.open && props.initialText.trim()) {
      setText(props.initialText);
      if (!sftManual) {
        setApplySft(shouldUseSftForInspect(props.initialText));
      }
    }
  }, [props.open, props.initialText, sftManual]);

  if (!props.open) return null;

  const callApi = async (extra: Record<string, unknown>): Promise<NextTokenResponse> => {
    const inspectSampling = rawProbs
      ? {
          temperature: 1.0,
          min_p: null,
          top_k: null,
          top_p: 1.0,
          repetition_penalty: 1.15,
          no_repeat_ngram_size: 3,
        }
      : {
          temperature: props.sampling.temperature > 0 ? props.sampling.temperature : 0.7,
          min_p: props.sampling.min_p,
          top_k: props.sampling.top_k,
          top_p: props.sampling.top_p,
          repetition_penalty: props.sampling.repetition_penalty,
          no_repeat_ngram_size: props.sampling.no_repeat_ngram_size,
        };
    return inspectNextTokens({
      model: props.modelId,
      top_n: 10,
      ...inspectSampling,
      penalize_prompt: false,
      apply_sft_template: applySft,
      ...extra,
    });
  };

  const runFresh = async (overrideText?: string) => {
    const query = (overrideText ?? text).trim();
    if (!query || busy) return;
    setBusy(true);
    setHistory([]);
    setTrail([]);
    setNote("Đang tính phân phối token tiếp theo...");
    try {
      const res = await callApi({ text: query });
      setSession(res);
      setNote(
        res.stopped_by_eos
          ? "Mô hình chọn EOS (<|endoftext|>). Bấm 'Lùi 1 bước' hoặc 'Đặt lại'."
          : "Bấm trực tiếp vào bất kỳ token ứng viên bên dưới để ghép nối:",
      );
    } catch (err) {
      setNote(err instanceof Error ? err.message : "Lỗi gọi API inspect.");
    } finally {
      setBusy(false);
    }
  };

  const appendToken = async (cand: NextTokenItem, activeSession?: NextTokenResponse) => {
    const cur = activeSession ?? session;
    if (!cur || busy) return null;
    setBusy(true);
    try {
      const nextRes = await callApi({
        text: text.trim(),
        token_ids: cur.token_ids,
        append_token_id: cand.token_id,
        prompt_len: cur.prompt_len,
      });
      setHistory((prev) => [...prev, cur]);
      setTrail((prev) => [...prev, formatTokenLabel(cand.token)]);
      setSession(nextRes);
      setNote(
        nextRes.stopped_by_eos
          ? "Mô hình chọn EOS (<|endoftext|>)."
          : "Chọn tiếp ứng viên để ghép từng bước:",
      );
      return nextRes;
    } catch (err) {
      setNote(err instanceof Error ? err.message : "Lỗi ghép token.");
      return null;
    } finally {
      setBusy(false);
    }
  };

  const stepTopN = async (steps: number) => {
    let cur = session;
    for (let i = 0; i < steps; i += 1) {
      if (!cur || cur.stopped_by_eos || cur.candidates.length === 0) break;
      const top = cur.candidates[0];
      const nextRes = await callApi({
        text: text.trim(),
        token_ids: cur.token_ids,
        append_token_id: top.token_id,
        prompt_len: cur.prompt_len,
      });
      setHistory((prev) => [...prev, cur!]);
      setTrail((prev) => [...prev, formatTokenLabel(top.token)]);
      setSession(nextRes);
      cur = nextRes;
    }
  };

  return (
    <aside class="inspect-drawer" id="inspect-drawer" aria-label="Soi xác suất và ghép từng token">
      <div class="drawer-head">
        <div>
          <h2>Soi &amp; Ghép từng token tiếp theo</h2>
          <p class="hint-text">Xem Top-10 ứng viên và bấm ghép từng từ hoặc nối Top-1.</p>
        </div>
        <button
          type="button"
          class="icon-btn"
          id="close-inspect-btn"
          aria-label="Đóng ngăn soi"
          onClick={props.onClose}
        >
          ✕
        </button>
      </div>

      <div class="drawer-body">
        <label class="field-label" htmlFor="inspect-input">
          Đoạn ngữ cảnh ban đầu
        </label>
        <textarea
          id="inspect-input"
          class="textarea-compact"
          rows={2}
          value={text}
          onInput={(e) => {
            const val = (e.target as HTMLTextAreaElement).value;
            setText(val);
            if (!sftManual) setApplySft(shouldUseSftForInspect(val));
          }}
        />
        <label class="toggle-row">
          <input
            type="checkbox"
            id="inspect-sft-template"
            checked={applySft}
            onChange={(e) => {
              setSftManual(true);
              setApplySft((e.target as HTMLInputElement).checked);
            }}
          />
          <span>Bọc khuôn hỏi đáp SFT (&lt;|user|&gt;...&lt;|assistant|&gt;)</span>
        </label>
        <label class="toggle-row">
          <input
            type="checkbox"
            id="inspect-raw-probs"
            checked={rawProbs}
            onChange={(e) => setRawProbs((e.target as HTMLInputElement).checked)}
          />
          <span>Xem phân phối xác suất gốc (T=1.0, không cắt lọc)</span>
        </label>

        <div class="drawer-actions-grid">
          <button
            type="button"
            class="btn btn-primary"
            id="run-inspect-btn"
            disabled={busy}
            onClick={() => void runFresh()}
          >
            Tính xác suất
          </button>
          <button
            type="button"
            class="btn btn-secondary"
            disabled={busy || !session || session.stopped_by_eos || session.candidates.length === 0}
            onClick={() => void stepTopN(1)}
          >
            Nối Top-1 &amp; soi tiếp
          </button>
          <button
            type="button"
            class="btn btn-ghost"
            disabled={busy || !session || session.stopped_by_eos || session.candidates.length === 0}
            onClick={() => void stepTopN(5)}
          >
            Ghép nhanh 5 từ
          </button>
          <button
            type="button"
            class="btn btn-ghost"
            disabled={busy || history.length === 0}
            onClick={() => {
              const prev = history[history.length - 1];
              if (!prev) return;
              setHistory((h) => h.slice(0, -1));
              setTrail((t) => t.slice(0, -1));
              setSession(prev);
            }}
          >
            Lùi 1 bước
          </button>
          <button
            type="button"
            class="btn btn-ghost"
            disabled={busy || !session}
            onClick={() => void runFresh()}
          >
            Đặt lại
          </button>
        </div>

        {session && (
          <div class="inspect-preview-box">
            <div class="group-row">
              <span class="field-label">Chuỗi đang ghép</span>
              <span class="hint-text">
                {session.prompt_tokens} token | Đã nối {trail.length} bước
              </span>
            </div>
            <div class="inspect-preview-text">
              <span>{applySft ? `${text.trim()} → ` : `${text.trim()} `}</span>
              <span class="inspect-gen-highlight">
                {session.generated_text || "(chưa ghép token mới)"}
              </span>
            </div>
            {trail.length > 0 && (
              <div class="inspect-trail">
                {trail.map((lbl, idx) => (
                  <span key={`${idx}-${lbl}`} class="trail-pill">
                    +{idx + 1}: {lbl}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}

        <p class="hint-text">{note}</p>

        <div class="candidate-list">
          {(session?.candidates ?? []).map((cand) => (
            <button
              key={cand.token_id}
              type="button"
              class="cand-row"
              onClick={() => void appendToken(cand)}
            >
              <div class="cand-top">
                <span class={`cand-tok ${cand.is_eos ? "cand-eos" : ""}`}>
                  {formatTokenLabel(cand.token)}
                </span>
                <span class="cand-prob">
                  #{cand.token_id} · {(cand.probability * 100).toFixed(2)}%
                </span>
              </div>
              <div class="cand-bar-track">
                <div
                  class="cand-bar-fill"
                  style={{ width: `${Math.max(1, cand.probability * 100).toFixed(1)}%` }}
                />
              </div>
            </button>
          ))}
        </div>
      </div>
    </aside>
  );
}
