import { describe, expect, it } from "vitest";
import { buildHumanEvalJsonPayload } from "../utils/humanEvalExport";
import { createStorageAdapter, type AbRatingRecord } from "../utils/storage";

describe("IndexedDB Fallback & Human Eval JSON Schema Export", () => {
  it("falls back cleanly to in-memory storage when IndexedDB is unavailable or throws", async () => {
    const adapter = createStorageAdapter(null);
    expect(await adapter.get("missing", "default")).toBe("default");
    await adapter.set("messages", [{ id: "1", text: "Xin chào" }]);
    expect(adapter.isFallback()).toBe(true);
    expect(await adapter.get("messages", [])).toEqual([{ id: "1", text: "Xin chào" }]);

    const throwingIdb = {
      open() {
        throw new Error("SecurityError: IndexedDB blocked");
      },
    } as unknown as IDBFactory;
    const blockedAdapter = createStorageAdapter(throwingIdb);
    await blockedAdapter.set("preset", { name: "Test", temp: 0.7 });
    expect(blockedAdapter.isFallback()).toBe(true);
    expect(await blockedAdapter.get("preset", null)).toEqual({ name: "Test", temp: 0.7 });
  });

  it("exports A/B evaluation JSON matching src/analysis/human_eval.py:read_samples contract", () => {
    const records: AbRatingRecord[] = [
      {
        id: "HE_WEB_01",
        createdAt: 1700000000,
        category: "qa",
        prompt: "Thủ đô của Việt Nam là thành phố nào?",
        leftModel: "mini-gpt-vi-pretrain",
        leftText: "Hà Nội là thành phố...",
        rightModel: "mini-gpt-vi-sft",
        rightText: "Thủ đô của Việt Nam là Hà Nội.",
        winner: "right",
        fluency: 5,
        coherence: 5,
        grammar: 5,
        notes: "SFT trả lời gọn đúng trọng tâm.",
      },
    ];

    const payload = buildHumanEvalJsonPayload(records, "right");
    expect(Array.isArray(payload.samples)).toBe(true);
    expect(payload.samples.length).toBe(1);
    const sample = payload.samples[0];
    expect(sample.id).toBe("HE_WEB_01");
    expect(sample.category).toBe("qa");
    expect(sample.prompt).toBe("Thủ đô của Việt Nam là thành phố nào?");
    expect(sample.generated_text).toBe("Thủ đô của Việt Nam là Hà Nội.");
    expect(sample.fluency_1_5).toBe(5);
  });
});
