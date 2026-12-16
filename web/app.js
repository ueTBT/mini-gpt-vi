"use strict";

const PRESETS = {
  balanced: { temperature: 0.7, min_p: 0.1, top_k: 40, top_p: 0.9, repetition_penalty: 1.2, no_repeat_ngram_size: 3 },
  precise: { temperature: 0.15, min_p: 0.15, top_k: 20, top_p: 0.8, repetition_penalty: 1.2, no_repeat_ngram_size: 3 },
  creative: { temperature: 0.9, min_p: 0.06, top_k: 60, top_p: 0.92, repetition_penalty: 1.18, no_repeat_ngram_size: 3 },
};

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

const state = {
  mode: "chat",
  models: [],
  messages: [],
  activeController: null,
  inspectSession: null,
  inspectHistory: [],
  inspectBusy: false,
  inspectSftManual: false,
};

const els = {
  shell: document.getElementById("app-shell"),
  sidebarBackdrop: document.getElementById("sidebar-backdrop"),
  toggleSidebarBtn: document.getElementById("toggle-sidebar-btn"),
  closeSidebarBtn: document.getElementById("close-sidebar-btn"),
  healthStatus: document.getElementById("health-status"),
  btnModeChat: document.getElementById("btn-mode-chat"),
  btnModeCompletion: document.getElementById("btn-mode-completion"),
  modelSelect: document.getElementById("model-select"),
  modelMetaLine: document.getElementById("model-meta-line"),
  toggleAutotune: document.getElementById("toggle-autotune"),
  toggleRerank: document.getElementById("toggle-rerank"),
  toggleHistoryRow: document.getElementById("toggle-history-row"),
  toggleHistory: document.getElementById("toggle-history"),
  autotuneStatus: document.getElementById("autotune-status"),
  resetParamsBtn: document.getElementById("reset-params-btn"),
  presetBtns: Array.from(document.querySelectorAll(".preset-btn")),
  paramTemp: document.getElementById("param-temp"),
  paramMinP: document.getElementById("param-min-p"),
  paramTopK: document.getElementById("param-top-k"),
  paramTopP: document.getElementById("param-top-p"),
  paramRep: document.getElementById("param-rep"),
  paramNgram: document.getElementById("param-ngram"),
  paramMaxTokens: document.getElementById("param-max-tokens"),
  valTemp: document.getElementById("val-temp"),
  valMinP: document.getElementById("val-min-p"),
  valTopK: document.getElementById("val-top-k"),
  valTopP: document.getElementById("val-top-p"),
  valRep: document.getElementById("val-rep"),
  valNgram: document.getElementById("val-ngram"),
  valMaxTokens: document.getElementById("val-max-tokens"),
  systemPromptGroup: document.getElementById("system-prompt-group"),
  systemPrompt: document.getElementById("system-prompt"),
  newChatBtn: document.getElementById("new-chat-btn"),
  gradioLabLink: document.getElementById("gradio-lab-link"),
  activeModeLabel: document.getElementById("active-mode-label"),
  activeModelBadge: document.getElementById("active-model-badge"),
  chatScroll: document.getElementById("chat-scroll"),
  emptyState: document.getElementById("empty-state"),
  promptChips: document.getElementById("prompt-chips"),
  messageList: document.getElementById("message-list"),
  errorBanner: document.getElementById("error-banner"),
  errorText: document.getElementById("error-text"),
  dismissErrorBtn: document.getElementById("dismiss-error-btn"),
  composerForm: document.getElementById("composer-form"),
  promptInput: document.getElementById("prompt-input"),
  sendBtn: document.getElementById("send-btn"),
  stopBtn: document.getElementById("stop-btn"),
  openInspectBtn: document.getElementById("open-inspect-btn"),
  closeInspectBtn: document.getElementById("close-inspect-btn"),
  inspectDrawer: document.getElementById("inspect-drawer"),
  inspectInput: document.getElementById("inspect-input"),
  inspectSftTemplate: document.getElementById("inspect-sft-template"),
  inspectRawProbs: document.getElementById("inspect-raw-probs"),
  runInspectBtn: document.getElementById("run-inspect-btn"),
  stepTop1Btn: document.getElementById("step-top1-btn"),
  step5Btn: document.getElementById("step-5-btn"),
  stepUndoBtn: document.getElementById("step-undo-btn"),
  stepResetBtn: document.getElementById("step-reset-btn"),
  inspectPreviewBox: document.getElementById("inspect-preview-box"),
  inspectPromptSpan: document.getElementById("inspect-prompt-span"),
  inspectGenSpan: document.getElementById("inspect-gen-span"),
  inspectTrail: document.getElementById("inspect-trail"),
  inspectMeta: document.getElementById("inspect-meta"),
  inspectStatusNote: document.getElementById("inspect-status-note"),
  candidateList: document.getElementById("candidate-list"),
};

function formatNumber(n) {
  if (!Number.isFinite(n)) return "";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

function showError(message) {
  els.errorText.textContent = message;
  els.errorBanner.hidden = false;
}

function hideError() {
  els.errorBanner.hidden = true;
  els.errorText.textContent = "";
}

function syncSliderOutputs() {
  els.valTemp.textContent = Number(els.paramTemp.value).toFixed(2);
  els.valMinP.textContent = Number(els.paramMinP.value).toFixed(2);
  els.valTopK.textContent = String(Number(els.paramTopK.value));
  els.valTopP.textContent = Number(els.paramTopP.value).toFixed(2);
  els.valRep.textContent = Number(els.paramRep.value).toFixed(2);
  els.valNgram.textContent = String(Number(els.paramNgram.value));
  els.valMaxTokens.textContent = String(Number(els.paramMaxTokens.value));
}

function applySlidersFromProfile(profile) {
  if (!profile) return;
  if (profile.temperature !== undefined) els.paramTemp.value = profile.temperature;
  if (profile.min_p !== undefined && profile.min_p !== null) els.paramMinP.value = profile.min_p;
  if (profile.top_k !== undefined && profile.top_k !== null) els.paramTopK.value = profile.top_k;
  if (profile.top_p !== undefined && profile.top_p !== null) els.paramTopP.value = profile.top_p;
  if (profile.repetition_penalty !== undefined) els.paramRep.value = profile.repetition_penalty;
  if (profile.no_repeat_ngram_size !== undefined) els.paramNgram.value = profile.no_repeat_ngram_size;
  if (profile.max_tokens !== undefined) els.paramMaxTokens.value = profile.max_tokens;
  syncSliderOutputs();
}

function updateAutoTuneBanner(info) {
  if (!els.toggleAutotune.checked) {
    els.autotuneStatus.textContent =
      "Chế độ thủ công: đang dùng giá trị bạn tự chỉnh trên thanh trượt.";
    return;
  }
  if (!info) {
    els.autotuneStatus.textContent =
      "Đang bật Auto-Tune: tự động nhận diện dạng câu hỏi để tối ưu tham số.";
    return;
  }
  els.autotuneStatus.textContent =
    `${info.label} (T=${Number(info.temperature).toFixed(2)}, min-p=${Number(info.min_p).toFixed(2)}, rp=${Number(info.repetition_penalty).toFixed(2)}): ${info.reason}`;
}

function applyPreset(presetKey) {
  const preset = PRESETS[presetKey];
  if (!preset) return;
  els.toggleAutotune.checked = false;
  applySlidersFromProfile(preset);
  updateAutoTuneBanner(null);
  els.presetBtns.forEach((b) => b.classList.toggle("active", b.dataset.preset === presetKey));
}

function getSamplingParams() {
  const minP = Number(els.paramMinP.value);
  return {
    temperature: Number(els.paramTemp.value),
    min_p: minP > 0 ? minP : null,
    top_k: Number(els.paramTopK.value),
    top_p: Number(els.paramTopP.value),
    repetition_penalty: Number(els.paramRep.value),
    no_repeat_ngram_size: Number(els.paramNgram.value),
  };
}

function renderChips() {
  els.promptChips.replaceChildren();
  const chips = PROMPT_CHIPS[state.mode] || PROMPT_CHIPS.chat;
  chips.forEach((text) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.textContent = text;
    btn.addEventListener("click", () => {
      els.promptInput.value = text;
      resizeComposer();
      previewAutoTune(text);
      els.promptInput.focus();
    });
    els.promptChips.appendChild(btn);
  });
}

function updateSelectedModelMeta() {
  const selectedId = els.modelSelect.value;
  const info = state.models.find((m) => m.id === selectedId);
  if (!info) {
    els.modelMetaLine.textContent = "Đang dùng cấu hình mặc định.";
    els.activeModelBadge.textContent = selectedId;
    return;
  }
  const archLabel = info.arch === "modern" ? "Modern (RoPE/SwiGLU)" : "Classic (Pre-LN)";
  els.modelMetaLine.textContent = `${archLabel}, T=${info.block_size}, ${formatNumber(info.n_params)} tham số`;
  els.activeModelBadge.textContent = `${formatNumber(info.n_params)} | T=${info.block_size}`;
}

function setMode(mode) {
  state.mode = mode;
  els.btnModeChat.classList.toggle("active", mode === "chat");
  els.btnModeCompletion.classList.toggle("active", mode === "completion");
  els.systemPromptGroup.hidden = mode !== "chat";
  if (els.toggleHistoryRow) els.toggleHistoryRow.hidden = mode !== "chat";
  els.activeModeLabel.textContent =
    mode === "chat" ? "Hội thoại tiếng Việt (SFT)" : "Viết tiếp văn bản (Pre-train)";
  els.promptInput.placeholder =
    mode === "chat"
      ? "Nhập câu hỏi tiếng Việt (Enter để gửi, Shift+Enter xuống dòng)..."
      : "Nhập đoạn văn mở đầu để mô hình viết tiếp...";

  if (state.models.length > 0) {
    const preferredMode = mode === "chat" ? "chat" : "completion";
    const match = state.models.find((m) => m.mode === preferredMode);
    if (match) els.modelSelect.value = match.id;
    updateSelectedModelMeta();
  }
  if (!state.inspectSftManual) {
    els.inspectSftTemplate.checked = shouldUseSftForInspect(els.inspectInput.value);
  }
  renderChips();
}

function resizeComposer() {
  els.promptInput.style.height = "auto";
  els.promptInput.style.height = `${Math.min(els.promptInput.scrollHeight, 160)}px`;
}

function scrollToBottom() {
  els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
}

function createMessageNode(role, initialText, isStreaming) {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role === "user" ? "msg-user" : "msg-assistant"}`;

  const roleLabel = document.createElement("div");
  roleLabel.className = "msg-role";
  roleLabel.textContent = role === "user" ? "Bạn" : "Mini-GPT Tiếng Việt";

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  if (isStreaming) bubble.classList.add("streaming");
  bubble.textContent = initialText;

  wrap.appendChild(roleLabel);
  wrap.appendChild(bubble);

  let metaEl = null;
  if (role !== "user") {
    metaEl = document.createElement("div");
    metaEl.className = "msg-meta";
    wrap.appendChild(metaEl);
  }
  els.messageList.appendChild(wrap);
  scrollToBottom();
  return { wrap, bubble, metaEl };
}

function attachMessageMeta(metaEl, textGetter, usage, finishReason, autoTuneInfo, usedBestOf) {
  if (!metaEl) return;
  metaEl.replaceChildren();

  if (autoTuneInfo) {
    const atPill = document.createElement("span");
    atPill.className = "msg-autotune-pill";
    const rerankTag = usedBestOf > 1 ? ` + Best-of-${usedBestOf}` : "";
    atPill.textContent = `Auto-Tune: ${autoTuneInfo.label} (T=${Number(autoTuneInfo.temperature).toFixed(2)})${rerankTag}`;
    metaEl.appendChild(atPill);
  }

  if (usage) {
    const stats = document.createElement("span");
    const trunc = usage.prompt_truncated ? " (đã cắt lịch sử cũ)" : "";
    stats.textContent = `${usage.completion_tokens} token | ${usage.tokens_per_sec} tok/s | ${usage.elapsed_sec}s${trunc}`;
    metaEl.appendChild(stats);
  } else if (finishReason) {
    const fin = document.createElement("span");
    fin.textContent = finishReason === "cancelled" ? "Đã dừng" : "Hoàn tất";
    metaEl.appendChild(fin);
  }

  const actions = document.createElement("span");
  actions.className = "msg-actions";

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "text-btn";
  copyBtn.textContent = "Sao chép";
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(textGetter());
      copyBtn.textContent = "Đã chép";
      setTimeout(() => {
        copyBtn.textContent = "Sao chép";
      }, 1400);
    } catch {
      copyBtn.textContent = "Không sao chép được";
    }
  });

  const inspectBtn = document.createElement("button");
  inspectBtn.type = "button";
  inspectBtn.className = "text-btn";
  inspectBtn.textContent = "Soi tiếp";
  inspectBtn.addEventListener("click", () => {
    const txt = textGetter();
    if (txt) {
      els.inspectInput.value = txt;
      state.inspectSftManual = true;
      els.inspectSftTemplate.checked = false;
      els.inspectDrawer.hidden = false;
      startFreshInspect();
    }
  });

  actions.appendChild(copyBtn);
  actions.appendChild(inspectBtn);
  metaEl.appendChild(actions);
}

function setGeneratingState(isGenerating) {
  els.sendBtn.hidden = isGenerating;
  els.stopBtn.hidden = !isGenerating;
  els.sendBtn.disabled = isGenerating;
}

async function previewAutoTune(promptText) {
  if (!els.toggleAutotune.checked || !promptText || !promptText.trim()) return null;
  try {
    const resp = await fetch("/v1/autotune", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: promptText.trim(), mode: state.mode }),
    });
    if (!resp.ok) return null;
    const info = await resp.json();
    if (els.toggleAutotune.checked) {
      applySlidersFromProfile(info);
      updateAutoTuneBanner(info);
      els.presetBtns.forEach((b) => b.classList.remove("active"));
    }
    return info;
  } catch {
    return null;
  }
}

async function consumeSSEStream(response, onData) {
  if (!response.body) throw new Error("Máy chủ không trả về luồng dữ liệu.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIndex;
    while ((sepIndex = buffer.indexOf("\n\n")) !== -1) {
      const rawEvent = buffer.slice(0, sepIndex);
      buffer = buffer.slice(sepIndex + 2);
      const lines = rawEvent.split("\n");
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith("data:")) continue;
        const payloadStr = line.slice(5).trim();
        if (payloadStr === "[DONE]") return;
        const parsed = JSON.parse(payloadStr);
        if (parsed.error) {
          throw new Error(parsed.error.message || "Lỗi sinh văn bản từ máy chủ.");
        }
        onData(parsed);
      }
    }
  }
}

async function handleSubmit(event) {
  event.preventDefault();
  hideError();
  const rawInput = els.promptInput.value.trim();
  if (!rawInput || state.activeController) return;

  els.emptyState.hidden = true;
  els.promptInput.value = "";
  resizeComposer();

  const useAutoTune = els.toggleAutotune.checked;
  if (useAutoTune) {
    await previewAutoTune(rawInput);
  }

  const sampling = getSamplingParams();
  const maxTokens = Number(els.paramMaxTokens.value);
  const modelId = els.modelSelect.value;
  const bestOf = els.toggleRerank.checked ? 3 : 1;

  createMessageNode("user", rawInput, false);
  const { bubble, metaEl } = createMessageNode("assistant", "", true);

  const controller = new AbortController();
  state.activeController = controller;
  setGeneratingState(true);

  let generatedText = "";
  let finalUsage = null;
  let finalAutoTune = null;
  let finalReason = "stop";

  try {
    let endpoint = "/v1/chat/completions";
    let payload;
    if (state.mode === "chat") {
      const keepHistory = Boolean(els.toggleHistory && els.toggleHistory.checked);
      state.messages.push({ role: "user", content: rawInput });
      const outgoing = [];
      const sysText = els.systemPrompt.value.trim();
      if (sysText) outgoing.push({ role: "system", content: sysText });
      if (keepHistory) {
        outgoing.push(...state.messages);
      } else {
        outgoing.push({ role: "user", content: rawInput });
      }
      payload = {
        model: modelId,
        messages: outgoing,
        max_tokens: maxTokens,
        stream: true,
        auto_tune: useAutoTune,
        best_of: bestOf,
        ...sampling,
      };
    } else {
      endpoint = "/v1/generate";
      payload = {
        model: modelId,
        prompt: rawInput,
        max_new_tokens: maxTokens,
        stream: true,
        auto_tune: useAutoTune,
        best_of: bestOf,
        ...sampling,
      };
    }

    const resp = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    if (!resp.ok) {
      let detail = `Máy chủ báo lỗi HTTP ${resp.status}.`;
      try {
        const errJson = await resp.json();
        if (errJson.detail) detail = String(errJson.detail);
      } catch {
        // ignore parse failure
      }
      throw new Error(detail);
    }

    await consumeSSEStream(resp, (chunk) => {
      if (state.mode === "chat" && chunk.choices && chunk.choices[0]) {
        const ch = chunk.choices[0];
        if (ch.delta && typeof ch.delta.content === "string") {
          generatedText += ch.delta.content;
          bubble.textContent = generatedText;
          scrollToBottom();
        }
        if (ch.finish_reason) finalReason = ch.finish_reason;
      } else if (typeof chunk.text === "string" || chunk.finish_reason) {
        if (typeof chunk.text === "string" && chunk.text.length > 0) {
          generatedText += chunk.text;
          bubble.textContent = generatedText;
          scrollToBottom();
        }
        if (chunk.finish_reason) finalReason = chunk.finish_reason;
      }
      if (chunk.usage) finalUsage = chunk.usage;
      if (chunk.auto_tune) finalAutoTune = chunk.auto_tune;
    });

    if (finalAutoTune && useAutoTune) {
      applySlidersFromProfile(finalAutoTune);
      updateAutoTuneBanner(finalAutoTune);
    }

    if (state.mode === "chat" && generatedText) {
      state.messages.push({ role: "assistant", content: generatedText });
    }
    if (!generatedText) {
      bubble.textContent = "(Mô hình trả về chuỗi rỗng — thử tăng Nhiệt độ hoặc giảm Phạt lặp.)";
    }
  } catch (err) {
    if (err.name === "AbortError") {
      finalReason = "cancelled";
      if (state.mode === "chat" && generatedText) {
        state.messages.push({ role: "assistant", content: generatedText });
      }
    } else {
      showError(err.message || "Không thể kết nối tới API suy luận.");
      if (!generatedText) bubble.textContent = "Đã xảy ra lỗi khi tạo phản hồi.";
    }
  } finally {
    bubble.classList.remove("streaming");
    attachMessageMeta(metaEl, () => generatedText, finalUsage, finalReason, finalAutoTune, bestOf);
    state.activeController = null;
    setGeneratingState(false);
    els.promptInput.focus();
  }
}

function shouldUseSftForInspect(text) {
  const low = (text || "").trim().toLowerCase();
  if (!low) return false;
  if (low.includes("?")) return true;
  const cues = [
    "giải thích", "khái niệm", "định nghĩa", "tóm tắt", "viết một", "viết bài",
    "viết đoạn", "liệt kê", "kể tên", "cho biết", "so sánh", "phân biệt",
    "là gì", "là ai", "ở đâu", "khi nào", "tại sao", "vì sao", "bao nhiêu",
    "thành phố nào", "như thế nào", "làm thế nào", "hãy ",
  ];
  return cues.some((c) => low.includes(c));
}

function formatTokenLabel(tok) {
  if (tok === " ") return "␣ (space)";
  if (tok === "<|endoftext|>") return "<|endoftext|> (EOS)";
  if (tok === "\n") return "↵ (newline)";
  return JSON.stringify(tok).slice(1, -1) || "<empty>";
}

function syncInspectButtons() {
  const hasSession = Boolean(state.inspectSession);
  const stopped = hasSession && state.inspectSession.stopped_by_eos;
  const hasCands = hasSession && state.inspectSession.candidates.length > 0;

  els.runInspectBtn.disabled = state.inspectBusy;
  els.stepTop1Btn.disabled = state.inspectBusy || !hasSession || stopped || !hasCands;
  els.step5Btn.disabled = state.inspectBusy || !hasSession || stopped || !hasCands;
  els.stepUndoBtn.disabled = state.inspectBusy || state.inspectHistory.length === 0;
  els.stepResetBtn.disabled = state.inspectBusy || !hasSession;
}

function renderInspectState(data, appendedLabel) {
  state.inspectSession = data;
  els.inspectPreviewBox.hidden = false;
  els.inspectMeta.textContent = `${data.prompt_tokens} token | Đã nối ${state.inspectHistory.length} bước`;

  const baseRaw = els.inspectInput.value.trim();
  const genText = data.generated_text || "";
  if (!baseRaw) {
    els.inspectPromptSpan.textContent = data.decoded_text;
  } else if (els.inspectSftTemplate.checked) {
    els.inspectPromptSpan.textContent = `${baseRaw} → `;
  } else {
    const needsSpace = genText && !/^[\s.,!?;:)\]]/.test(genText);
    els.inspectPromptSpan.textContent = needsSpace ? `${baseRaw} ` : baseRaw;
  }
  els.inspectGenSpan.textContent = genText || "(chưa ghép token mới)";

  if (appendedLabel !== null && appendedLabel !== undefined) {
    const pill = document.createElement("span");
    pill.className = "trail-pill";
    pill.textContent = `+${state.inspectHistory.length}: ${appendedLabel}`;
    els.inspectTrail.appendChild(pill);
  }

  if (data.stopped_by_eos) {
    els.inspectStatusNote.textContent =
      "Mô hình đã chọn token kết thúc câu (<|endoftext|>). Bạn có thể bấm 'Lùi 1 bước' hoặc 'Đặt lại'.";
  } else {
    els.inspectStatusNote.textContent =
      "Bấm trực tiếp vào bất kỳ token ứng viên nào bên dưới để ghép từ đó và dự đoán tiếp:";
  }

  els.candidateList.replaceChildren();
  data.candidates.forEach((cand) => {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "cand-row";
    row.title = "Bấm để ghép token này và dự đoán bước tiếp theo";

    const top = document.createElement("div");
    top.className = "cand-top";

    const tokSpan = document.createElement("span");
    tokSpan.className = cand.is_eos ? "cand-tok cand-eos" : "cand-tok";
    tokSpan.textContent = formatTokenLabel(cand.token);

    const probSpan = document.createElement("span");
    probSpan.className = "cand-prob";
    probSpan.textContent = `#${cand.token_id} · ${(cand.probability * 100).toFixed(2)}%`;

    const track = document.createElement("div");
    track.className = "cand-bar-track";
    const fill = document.createElement("div");
    fill.className = "cand-bar-fill";
    fill.style.width = `${Math.max(1, cand.probability * 100).toFixed(1)}%`;

    track.appendChild(fill);
    top.appendChild(tokSpan);
    top.appendChild(probSpan);
    row.appendChild(top);
    row.appendChild(track);
    row.addEventListener("click", () => appendInspectToken(cand));
    els.candidateList.appendChild(row);
  });

  syncInspectButtons();
}

async function callInspectAPI(bodyPayload) {
  const useRawProbs = Boolean(els.inspectRawProbs && els.inspectRawProbs.checked);
  const sampling = getSamplingParams();
  const inspectSampling = useRawProbs
    ? {
        temperature: 1.0,
        min_p: null,
        top_k: null,
        top_p: 1.0,
        repetition_penalty: 1.15,
        no_repeat_ngram_size: 3,
      }
    : {
        temperature: sampling.temperature > 0 ? sampling.temperature : 0.7,
        min_p: sampling.min_p,
        top_k: sampling.top_k,
        top_p: sampling.top_p,
        repetition_penalty: sampling.repetition_penalty,
        no_repeat_ngram_size: sampling.no_repeat_ngram_size,
      };
  const resp = await fetch("/v1/inspect/next-tokens", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: els.modelSelect.value,
      top_n: 10,
      ...inspectSampling,
      penalize_prompt: false,
      apply_sft_template: els.inspectSftTemplate.checked,
      ...bodyPayload,
    }),
  });
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.detail || `Lỗi HTTP ${resp.status}`);
  return data;
}

async function startFreshInspect() {
  const text = els.inspectInput.value.trim();
  if (!text || state.inspectBusy) return;
  state.inspectBusy = true;
  state.inspectHistory = [];
  els.inspectTrail.replaceChildren();
  els.inspectStatusNote.textContent = "Đang tính phân phối token tiếp theo...";
  syncInspectButtons();
  try {
    const data = await callInspectAPI({ text });
    renderInspectState(data, null);
  } catch (err) {
    els.inspectStatusNote.textContent = err.message || "Không tính được.";
  } finally {
    state.inspectBusy = false;
    syncInspectButtons();
  }
}

async function appendInspectToken(cand) {
  if (!state.inspectSession || !cand || state.inspectBusy) return false;
  state.inspectBusy = true;
  syncInspectButtons();
  try {
    state.inspectHistory.push({
      session: state.inspectSession,
      trailLen: els.inspectTrail.children.length,
    });
    const data = await callInspectAPI({
      text: els.inspectInput.value.trim(),
      token_ids: state.inspectSession.token_ids,
      append_token_id: cand.token_id,
      prompt_len: state.inspectSession.prompt_len,
    });
    renderInspectState(data, formatTokenLabel(cand.token));
    return !data.stopped_by_eos;
  } catch (err) {
    state.inspectHistory.pop();
    els.inspectStatusNote.textContent = err.message || "Lỗi khi ghép token.";
    return false;
  } finally {
    state.inspectBusy = false;
    syncInspectButtons();
  }
}

async function stepMultiTop1(steps) {
  for (let i = 0; i < steps; i += 1) {
    if (!state.inspectSession || state.inspectSession.stopped_by_eos) break;
    const topCand = state.inspectSession.candidates[0];
    if (!topCand) break;
    const cont = await appendInspectToken(topCand);
    if (!cont) break;
  }
}

function undoInspectStep() {
  if (state.inspectHistory.length === 0 || state.inspectBusy) return;
  const prev = state.inspectHistory.pop();
  while (els.inspectTrail.children.length > prev.trailLen) {
    els.inspectTrail.lastChild.remove();
  }
  renderInspectState(prev.session, null);
}

async function initServerMetadata() {
  try {
    const [healthRes, modelsRes] = await Promise.all([
      fetch("/health"),
      fetch("/v1/models"),
    ]);
    if (!healthRes.ok || !modelsRes.ok) throw new Error("Máy chủ chưa sẵn sàng.");
    const health = await healthRes.json();
    const modelsPayload = await modelsRes.json();
    state.models = Array.isArray(modelsPayload.data) ? modelsPayload.data : [];

    els.healthStatus.textContent = `Sẵn sàng (${health.device.toUpperCase()})`;
    els.healthStatus.className = "brand-sub ok";

    els.modelSelect.replaceChildren();
    state.models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.id} (${m.mode === "chat" ? "Chat" : "Write"})`;
      els.modelSelect.appendChild(opt);
    });
    setMode(state.mode);
  } catch {
    els.healthStatus.textContent = "Mất kết nối API";
    els.healthStatus.className = "brand-sub err";
  }
}

function toggleSidebar(forceOpen) {
  const shouldOpen =
    typeof forceOpen === "boolean"
      ? forceOpen
      : els.shell.classList.contains("sidebar-collapsed");
  els.shell.classList.toggle("sidebar-collapsed", !shouldOpen);
  if (window.innerWidth <= 840) {
    els.sidebarBackdrop.hidden = !shouldOpen;
  }
}

function init() {
  els.gradioLabLink.href = `${window.location.protocol}//${window.location.hostname}:7860`;
  if (window.innerWidth <= 840) {
    els.shell.classList.add("sidebar-collapsed");
  }

  syncSliderOutputs();
  renderChips();
  initServerMetadata();

  [
    els.paramTemp,
    els.paramMinP,
    els.paramTopK,
    els.paramTopP,
    els.paramRep,
    els.paramNgram,
    els.paramMaxTokens,
  ].forEach((input) => {
    input.addEventListener("input", () => {
      els.toggleAutotune.checked = false;
      syncSliderOutputs();
      updateAutoTuneBanner(null);
      els.presetBtns.forEach((b) => b.classList.remove("active"));
    });
  });

  els.toggleAutotune.addEventListener("change", () => {
    if (els.toggleAutotune.checked) {
      els.presetBtns.forEach((b) => b.classList.remove("active"));
      const txt = els.promptInput.value.trim() || PROMPT_CHIPS[state.mode][0];
      previewAutoTune(txt);
    } else {
      updateAutoTuneBanner(null);
    }
  });

  els.presetBtns.forEach((btn) =>
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset))
  );
  els.resetParamsBtn.addEventListener("click", () => {
    els.toggleAutotune.checked = true;
    applySlidersFromProfile({
      temperature: 0.35,
      min_p: 0.1,
      top_k: 30,
      top_p: 0.85,
      repetition_penalty: 1.2,
      no_repeat_ngram_size: 3,
      max_tokens: 96,
    });
    updateAutoTuneBanner(null);
  });

  els.btnModeChat.addEventListener("click", () => setMode("chat"));
  els.btnModeCompletion.addEventListener("click", () => setMode("completion"));
  els.modelSelect.addEventListener("change", updateSelectedModelMeta);

  els.newChatBtn.addEventListener("click", () => {
    if (state.activeController) state.activeController.abort();
    state.messages = [];
    els.messageList.replaceChildren();
    els.emptyState.hidden = false;
    hideError();
    els.promptInput.focus();
  });

  els.composerForm.addEventListener("submit", handleSubmit);
  els.promptInput.addEventListener("input", resizeComposer);
  els.promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      els.composerForm.requestSubmit();
    }
  });
  els.stopBtn.addEventListener("click", () => {
    if (state.activeController) state.activeController.abort();
  });
  els.dismissErrorBtn.addEventListener("click", hideError);

  els.toggleSidebarBtn.addEventListener("click", () => toggleSidebar());
  els.closeSidebarBtn.addEventListener("click", () => toggleSidebar(false));
  els.sidebarBackdrop.addEventListener("click", () => toggleSidebar(false));

  els.openInspectBtn.addEventListener("click", () => {
    els.inspectDrawer.hidden = !els.inspectDrawer.hidden;
    if (!els.inspectDrawer.hidden) {
      if (!els.inspectInput.value.trim()) {
        els.inspectInput.value = els.promptInput.value.trim() || "Thủ đô của Việt Nam là";
      }
      state.inspectSftManual = false;
      els.inspectSftTemplate.checked = shouldUseSftForInspect(els.inspectInput.value);
    }
  });
  els.closeInspectBtn.addEventListener("click", () => {
    els.inspectDrawer.hidden = true;
  });
  els.inspectSftTemplate.addEventListener("change", () => {
    state.inspectSftManual = true;
  });
  els.inspectInput.addEventListener("input", () => {
    if (!state.inspectSftManual) {
      els.inspectSftTemplate.checked = shouldUseSftForInspect(els.inspectInput.value);
    }
  });
  els.runInspectBtn.addEventListener("click", startFreshInspect);
  els.stepTop1Btn.addEventListener("click", () => stepMultiTop1(1));
  els.step5Btn.addEventListener("click", () => stepMultiTop1(5));
  els.stepUndoBtn.addEventListener("click", undoInspectStep);
  els.stepResetBtn.addEventListener("click", startFreshInspect);

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && state.activeController) {
      state.activeController.abort();
    }
  });
}

init();
