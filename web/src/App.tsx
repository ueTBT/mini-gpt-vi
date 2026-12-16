import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import {
  fetchAutoTune,
  fetchHealth,
  fetchModels,
  streamInference,
  type AutoTuneInfo,
  type ModelCard,
  type SamplingParams,
} from "./api/client";
import { AttentionView } from "./components/AttentionView";
import { ChatView } from "./components/ChatView";
import { CompareView } from "./components/CompareView";
import { InspectDrawer } from "./components/InspectDrawer";
import { BUILTIN_PRESETS, Sidebar } from "./components/Sidebar";
import {
  createStorageAdapter,
  type AbRatingRecord,
  type CustomPreset,
  type StoredMessage,
  type StoredTokenStep,
} from "./utils/storage";

type ActiveTab = "chat" | "compare" | "attention";

export function App() {
  const storage = useMemo(() => createStorageAdapter(), []);
  const [storageFallback, setStorageFallback] = useState(false);

  const [sidebarOpen, setSidebarOpen] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth > 840 : true,
  );
  const [activeTab, setActiveTab] = useState<ActiveTab>("chat");
  const [inspectOpen, setInspectOpen] = useState(false);
  const [inspectSeedText, setInspectSeedText] = useState("Thủ đô của Việt Nam là");

  const [healthText, setHealthText] = useState("Đang kiểm tra máy chủ...");
  const [healthOk, setHealthOk] = useState(false);
  const [models, setModels] = useState<ModelCard[]>([]);
  const [mode, setMode] = useState<"chat" | "completion">("chat");
  const [selectedModel, setSelectedModel] = useState("mini-gpt-vi-sft");

  const [autoTune, setAutoTune] = useState(true);
  const [autoTuneBanner, setAutoTuneBanner] = useState<AutoTuneInfo | null>(null);
  const [bestOfRerank, setBestOfRerank] = useState(false);
  const [keepHistory, setKeepHistory] = useState(false);

  const [activePreset, setActivePreset] = useState("balanced");
  const [customPresets, setCustomPresets] = useState<CustomPreset[]>([]);
  const [params, setParams] = useState<SamplingParams & { max_tokens: number }>({
    temperature: 0.35,
    min_p: 0.1,
    top_k: 30,
    top_p: 0.85,
    repetition_penalty: 1.2,
    no_repeat_ngram_size: 3,
    max_tokens: 96,
  });
  const [systemPrompt, setSystemPrompt] = useState("");

  const [messages, setMessages] = useState<StoredMessage[]>([]);
  const [ratings, setRatings] = useState<AbRatingRecord[]>([]);
  const [promptInput, setPromptInput] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const activeCtrlRef = useRef<AbortController | null>(null);

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const [h, mRes, savedMsgs, savedPresets, savedRatings] = await Promise.all([
          fetchHealth(),
          fetchModels(),
          storage.get<StoredMessage[]>("chat_history", []),
          storage.get<CustomPreset[]>("custom_presets", []),
          storage.get<AbRatingRecord[]>("ab_ratings", []),
        ]);
        if (!mounted) return;
        setHealthOk(true);
        setHealthText(`Sẵn sàng (${h.device.toUpperCase()})`);
        setModels(mRes.data);
        const preferChat = mRes.data.find((m) => m.mode === "chat");
        if (preferChat) setSelectedModel(preferChat.id);
        else if (mRes.data[0]) setSelectedModel(mRes.data[0].id);

        if (savedMsgs.length > 0) setMessages(savedMsgs);
        if (savedPresets.length > 0) setCustomPresets(savedPresets);
        if (savedRatings.length > 0) setRatings(savedRatings);
        setStorageFallback(storage.isFallback());
      } catch {
        if (!mounted) return;
        setHealthOk(false);
        setHealthText("Mất kết nối API");
      }
    })();

    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && activeCtrlRef.current) {
        activeCtrlRef.current.abort();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      mounted = false;
      window.removeEventListener("keydown", onKey);
    };
  }, [storage]);

  const persistMessages = (nextMsgs: StoredMessage[]) => {
    setMessages(nextMsgs);
    void storage.set("chat_history", nextMsgs).then(() => setStorageFallback(storage.isFallback()));
  };

  const handleModeChange = (nextMode: "chat" | "completion") => {
    setMode(nextMode);
    const match = models.find((m) => m.mode === nextMode);
    if (match) setSelectedModel(match.id);
  };

  const previewTune = async (txt: string) => {
    if (!autoTune || !txt.trim()) return;
    try {
      const info = await fetchAutoTune(txt.trim(), mode);
      setAutoTuneBanner(info);
      setParams({
        temperature: info.temperature,
        min_p: info.min_p,
        top_k: info.top_k,
        top_p: info.top_p,
        repetition_penalty: info.repetition_penalty,
        no_repeat_ngram_size: info.no_repeat_ngram_size,
        max_tokens: info.max_tokens,
      });
    } catch {
      // ignore autotune preview error
    }
  };

  const streamReply = async (opts: {
    userPrompt: string;
    outgoingMessages?: Array<{ role: "system" | "user" | "assistant"; content: string }>;
    prefixTokenIds?: number[];
    initialReplyText?: string;
    initialSteps?: StoredTokenStep[];
    baseMessages: StoredMessage[];
    useAutoTune?: boolean;
  }) => {
    const controller = new AbortController();
    activeCtrlRef.current = controller;
    setIsGenerating(true);
    setErrorBanner(null);

    const assistantId = `ast-${Date.now()}-${Math.random().toString(16).slice(2, 6)}`;
    let accText = opts.initialReplyText ?? "";
    const accSteps: StoredTokenStep[] = [...(opts.initialSteps ?? [])];

    const draftAssistant: StoredMessage = {
      id: assistantId,
      role: "assistant",
      content: accText,
      createdAt: Date.now(),
      model: selectedModel,
      tokenSteps: accSteps,
      promptTokenIds: opts.prefixTokenIds,
    };
    const runningMessages = [...opts.baseMessages, draftAssistant];
    setMessages(runningMessages);

    try {
      const sampling: SamplingParams = {
        temperature: params.temperature,
        min_p: params.min_p,
        top_k: params.top_k,
        top_p: params.top_p,
        repetition_penalty: params.repetition_penalty,
        no_repeat_ngram_size: params.no_repeat_ngram_size,
      };
      const finalRes = await streamInference(
        {
          mode,
          model: selectedModel,
          prompt: opts.userPrompt,
          messages: opts.outgoingMessages,
          maxTokens: params.max_tokens,
          autoTune: opts.useAutoTune ?? autoTune,
          bestOf: bestOfRerank ? 3 : 1,
          sampling,
          prefixTokenIds: opts.prefixTokenIds,
          returnTokenProbs: true,
          topLogprobs: 5,
          signal: controller.signal,
        },
        {
          onDelta: (delta, tokInfo) => {
            const offsetBefore = accText.length;
            if (delta) accText += delta;
            if (tokInfo) {
              accSteps.push({
                token_id: tokInfo.token_id,
                token: tokInfo.token,
                probability: tokInfo.probability,
                textOffset: offsetBefore,
                top_candidates: tokInfo.top_candidates ?? [],
              });
            }
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, content: accText, tokenSteps: [...accSteps] }
                  : m,
              ),
            );
          },
        },
      );

      if (finalRes.auto_tune && autoTune) {
        setAutoTuneBanner(finalRes.auto_tune);
      }

      const completedMsg: StoredMessage = {
        id: assistantId,
        role: "assistant",
        content: accText,
        createdAt: draftAssistant.createdAt,
        model: selectedModel,
        finishReason: finalRes.finish_reason,
        promptTokenIds: finalRes.usage?.prompt_token_ids ?? opts.prefixTokenIds,
        tokenSteps: [...accSteps],
        usage: finalRes.usage
          ? {
              completion_tokens: finalRes.usage.completion_tokens,
              tokens_per_sec: finalRes.usage.tokens_per_sec,
              elapsed_sec: finalRes.usage.elapsed_sec,
              ttft_sec: finalRes.usage.ttft_sec ?? null,
              prompt_truncated: finalRes.usage.prompt_truncated,
              best_of_winner: finalRes.usage.best_of_winner ?? null,
            }
          : null,
        autoTune: finalRes.auto_tune
          ? {
              label: finalRes.auto_tune.label,
              temperature: finalRes.auto_tune.temperature,
              category: finalRes.auto_tune.category,
            }
          : null,
      };
      persistMessages([...opts.baseMessages, completedMsg]);
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        persistMessages([
          ...opts.baseMessages,
          { ...draftAssistant, content: accText, finishReason: "cancelled", tokenSteps: [...accSteps] },
        ]);
      } else {
        setErrorBanner(err instanceof Error ? err.message : "Không thể kết nối tới API suy luận.");
        persistMessages([
          ...opts.baseMessages,
          {
            ...draftAssistant,
            content: accText || "Đã xảy ra lỗi khi tạo phản hồi.",
            finishReason: "cancelled",
          },
        ]);
      }
    } finally {
      activeCtrlRef.current = null;
      setIsGenerating(false);
    }
  };

  const handleSend = async (rawInput: string) => {
    setPromptInput("");
    if (autoTune) await previewTune(rawInput);

    const userMsg: StoredMessage = {
      id: `usr-${Date.now()}`,
      role: "user",
      content: rawInput,
      createdAt: Date.now(),
    };
    const nextBase = [...messages, userMsg];

    const outgoing: Array<{ role: "system" | "user" | "assistant"; content: string }> = [];
    if (mode === "chat") {
      if (systemPrompt.trim()) outgoing.push({ role: "system", content: systemPrompt.trim() });
      if (keepHistory) {
        nextBase.forEach((m) => {
          if (m.content.trim()) outgoing.push({ role: m.role, content: m.content });
        });
      } else {
        outgoing.push({ role: "user", content: rawInput });
      }
    }

    await streamReply({
      userPrompt: rawInput,
      outgoingMessages: outgoing,
      baseMessages: nextBase,
    });
  };

  const handleRegenerateLast = async () => {
    if (isGenerating || messages.length < 2) return;
    let lastUserIdx = -1;
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i].role === "user") {
        lastUserIdx = i;
        break;
      }
    }
    if (lastUserIdx < 0) return;
    const baseMsgs = messages.slice(0, lastUserIdx + 1);
    const userText = messages[lastUserIdx].content;
    const outgoing: Array<{ role: "system" | "user" | "assistant"; content: string }> = [];
    if (mode === "chat") {
      if (systemPrompt.trim()) outgoing.push({ role: "system", content: systemPrompt.trim() });
      if (keepHistory) {
        baseMsgs.forEach((m) => outgoing.push({ role: m.role, content: m.content }));
      } else {
        outgoing.push({ role: "user", content: userText });
      }
    }
    await streamReply({
      userPrompt: userText,
      outgoingMessages: outgoing,
      baseMessages: baseMsgs,
    });
  };

  const handleSteerBranch = async (
    messageIndex: number,
    stepIndex: number,
    candidateTokenId: number,
    candidateTokenLabel: string,
    isEos: boolean,
  ) => {
    const targetMsg = messages[messageIndex];
    if (!targetMsg || !targetMsg.promptTokenIds || !targetMsg.tokenSteps || isGenerating) return;

    const priorSteps = targetMsg.tokenSteps.slice(0, stepIndex);
    const prefixIds = [
      ...targetMsg.promptTokenIds,
      ...priorSteps.map((s) => s.token_id),
      candidateTokenId,
    ];
    const cutOffset = targetMsg.tokenSteps[stepIndex]?.textOffset ?? 0;
    const keptText = targetMsg.content.slice(0, cutOffset);

    if (isEos) {
      const updated = messages.map((m, i) =>
        i === messageIndex
          ? { ...m, content: keptText, tokenSteps: priorSteps, finishReason: "stop" }
          : m,
      );
      persistMessages(updated);
      return;
    }

    const seededSteps: StoredTokenStep[] = [
      ...priorSteps,
      {
        token_id: candidateTokenId,
        token: candidateTokenLabel,
        probability: 1.0,
        textOffset: keptText.length,
        top_candidates: targetMsg.tokenSteps[stepIndex]?.top_candidates ?? [],
      },
    ];
    const seededText = keptText + candidateTokenLabel;

    // Tim prompt user gan nhat truoc messageIndex de giu context Auto-Tune
    let sourceUser = "";
    for (let i = messageIndex - 1; i >= 0; i -= 1) {
      if (messages[i].role === "user") {
        sourceUser = messages[i].content;
        break;
      }
    }

    const baseMessages = messages.slice(0, messageIndex);
    await streamReply({
      userPrompt: sourceUser || " ",
      outgoingMessages: [{ role: "user", content: sourceUser || " " }],
      prefixTokenIds: prefixIds,
      initialReplyText: seededText,
      initialSteps: seededSteps,
      baseMessages,
      useAutoTune: false,
    });
  };

  const activeMeta = models.find((m) => m.id === selectedModel);
  const activeBadge = activeMeta
    ? `${(activeMeta.n_params / 1_000_000).toFixed(2)}M | T=${activeMeta.block_size}`
    : "20M";

  return (
    <div class={`app-shell ${sidebarOpen ? "" : "sidebar-collapsed"}`} id="app-shell">
      {sidebarOpen && (
        <div
          class="sidebar-backdrop"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <Sidebar
        open={sidebarOpen}
        healthText={healthText}
        healthOk={healthOk}
        mode={mode}
        models={models}
        selectedModel={selectedModel}
        autoTune={autoTune}
        autoTuneBanner={autoTuneBanner}
        bestOfRerank={bestOfRerank}
        keepHistory={keepHistory}
        params={params}
        activePreset={activePreset}
        customPresets={customPresets}
        systemPrompt={systemPrompt}
        storageFallback={storageFallback}
        onCloseMobile={() => setSidebarOpen(false)}
        onModeChange={handleModeChange}
        onModelChange={setSelectedModel}
        onToggleAutoTune={(chk) => {
          setAutoTune(chk);
          if (chk) void previewTune(promptInput || "Thủ đô của Việt Nam là");
          else setAutoTuneBanner(null);
        }}
        onToggleRerank={setBestOfRerank}
        onToggleHistory={setKeepHistory}
        onSelectPreset={(key) => {
          setAutoTune(false);
          setAutoTuneBanner(null);
          setActivePreset(key);
          setParams({ ...BUILTIN_PRESETS[key] });
        }}
        onSaveCustomPreset={(name) => {
          const item: CustomPreset = { id: `preset-${Date.now()}`, name, ...params };
          const next = [...customPresets, item];
          setCustomPresets(next);
          setActivePreset(item.id);
          void storage.set("custom_presets", next);
        }}
        onApplyCustomPreset={(cp) => {
          setAutoTune(false);
          setActivePreset(cp.id);
          setParams({
            temperature: cp.temperature,
            min_p: cp.min_p,
            top_k: cp.top_k,
            top_p: cp.top_p,
            repetition_penalty: cp.repetition_penalty,
            no_repeat_ngram_size: cp.no_repeat_ngram_size,
            max_tokens: cp.max_tokens,
          });
        }}
        onParamChange={(patch) => {
          setAutoTune(false);
          setAutoTuneBanner(null);
          setActivePreset("");
          setParams((p) => ({ ...p, ...patch }));
        }}
        onResetParams={() => {
          setAutoTune(true);
          setActivePreset("balanced");
          setParams({
            temperature: 0.35,
            min_p: 0.1,
            top_k: 30,
            top_p: 0.85,
            repetition_penalty: 1.2,
            no_repeat_ngram_size: 3,
            max_tokens: 96,
          });
        }}
        onSystemPromptChange={setSystemPrompt}
        onNewChat={() => {
          activeCtrlRef.current?.abort();
          persistMessages([]);
          setErrorBanner(null);
        }}
      />

      <main class="workspace">
        <header class="topbar">
          <div class="topbar-left">
            <button
              type="button"
              class="icon-btn"
              id="toggle-sidebar-btn"
              aria-label="Bật/tắt thanh bên"
              onClick={() => setSidebarOpen((s) => !s)}
            >
              ☰
            </button>
            <div class="topbar-title">
              <span>
                {mode === "chat" ? "Hội thoại tiếng Việt (SFT)" : "Viết tiếp văn bản (Pre-train)"}
              </span>
              <span class="badge-pill">{activeBadge}</span>
            </div>
          </div>

          <div class="topbar-actions">
            <div class="view-tabs" role="tablist" aria-label="Chế độ giao diện">
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "chat"}
                class={`view-tab-btn ${activeTab === "chat" ? "active" : ""}`}
                onClick={() => setActiveTab("chat")}
              >
                Trò chuyện
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "compare"}
                class={`view-tab-btn ${activeTab === "compare" ? "active" : ""}`}
                onClick={() => setActiveTab("compare")}
              >
                So sánh Pre-train vs SFT
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "attention"}
                class={`view-tab-btn ${activeTab === "attention" ? "active" : ""}`}
                onClick={() => setActiveTab("attention")}
              >
                Attention Heatmap
              </button>
            </div>

            <a class="btn btn-ghost" href="./dashboard.html">
              Kiểm tra Dự án
            </a>
            <button
              type="button"
              class="btn btn-ghost"
              id="open-inspect-btn"
              onClick={() => {
                if (promptInput.trim()) setInspectSeedText(promptInput.trim());
                setInspectOpen((v) => !v);
              }}
            >
              Soi token tiếp theo
            </button>
          </div>
        </header>

        {activeTab === "chat" && (
          <ChatView
            mode={mode}
            messages={messages}
            promptInput={promptInput}
            isGenerating={isGenerating}
            errorBanner={errorBanner}
            onPromptInputChange={setPromptInput}
            onSend={(t) => void handleSend(t)}
            onStop={() => activeCtrlRef.current?.abort()}
            onDismissError={() => setErrorBanner(null)}
            onInspectText={(txt) => {
              if (txt) setInspectSeedText(txt);
              setInspectOpen(true);
            }}
            onRegenerateLast={() => void handleRegenerateLast()}
            onSteerBranch={(mIdx, sIdx, cid, lbl, isEos) =>
              void handleSteerBranch(mIdx, sIdx, cid, lbl, isEos)
            }
            onSuggestionClick={(txt) => {
              setPromptInput(txt);
              void previewTune(txt);
            }}
          />
        )}

        {activeTab === "compare" && (
          <CompareView
            models={models}
            sampling={params}
            maxTokens={params.max_tokens}
            ratings={ratings}
            onSaveRating={(rec) => {
              const next = [...ratings, rec];
              setRatings(next);
              void storage.set("ab_ratings", next);
            }}
          />
        )}

        {activeTab === "attention" && (
          <AttentionView models={models} defaultModel={selectedModel} />
        )}
      </main>

      <InspectDrawer
        open={inspectOpen}
        modelId={selectedModel}
        initialText={inspectSeedText}
        sampling={params}
        onClose={() => setInspectOpen(false)}
      />
    </div>
  );
}
