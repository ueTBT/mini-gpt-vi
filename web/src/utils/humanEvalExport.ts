import type { AbRatingRecord } from "./storage";

export interface TokenCandidate {
  token_id: number;
  token: string;
  probability: number;
  is_eos: boolean;
}

export interface HumanEvalSampleItem {
  id: string;
  category: string;
  prompt: string;
  generated_text: string;
  model?: string;
  preferred?: "left" | "right" | "tie";
  fluency_1_5?: number;
  coherence_1_5?: number;
  grammar_1_5?: number;
  notes?: string;
}

export interface HumanEvalPayload {
  exported_at: string;
  schema_target: "src/analysis/human_eval.py:read_samples";
  target_side: "left" | "right";
  samples: HumanEvalSampleItem[];
}

/**
 * Xuất JSON khớp chính xác lược đồ đầu vào ``{"samples": [{"id", "category", "prompt", "generated_text"}]}``
 * của ``src/analysis/human_eval.py:read_samples``.
 */
export function buildHumanEvalJsonPayload(
  ratings: AbRatingRecord[],
  targetSide: "left" | "right" = "right",
): HumanEvalPayload {
  const samples: HumanEvalSampleItem[] = ratings.map((r, idx) => ({
    id: r.id || `WEB_${String(idx + 1).padStart(4, "0")}`,
    category: r.category || "qa",
    prompt: r.prompt,
    generated_text: targetSide === "left" ? r.leftText : r.rightText,
    model: targetSide === "left" ? r.leftModel : r.rightModel,
    preferred: r.winner,
    fluency_1_5: r.fluency,
    coherence_1_5: r.coherence,
    grammar_1_5: r.grammar,
    notes: r.notes,
  }));

  return {
    exported_at: new Date().toISOString(),
    schema_target: "src/analysis/human_eval.py:read_samples",
    target_side: targetSide,
    samples,
  };
}
