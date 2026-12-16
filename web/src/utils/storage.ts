import type { TokenCandidate } from "./humanEvalExport";

export interface StoredTokenStep {
  token_id: number;
  token: string;
  probability: number;
  textOffset?: number;
  top_candidates: TokenCandidate[];
}

export interface StoredMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: number;
  model?: string;
  finishReason?: string;
  promptTokenIds?: number[];
  tokenSteps?: StoredTokenStep[];
  usage?: {
    completion_tokens: number;
    tokens_per_sec: number;
    elapsed_sec: number;
    ttft_sec?: number | null;
    prompt_truncated?: boolean;
    best_of_winner?: {
      candidate_index: number;
      total_candidates: number;
      temperature: number;
      score: number;
    } | null;
  } | null;
  autoTune?: {
    label: string;
    temperature: number;
    category: string;
  } | null;
}

export interface CustomPreset {
  id: string;
  name: string;
  temperature: number;
  min_p: number | null;
  top_k: number | null;
  top_p: number | null;
  repetition_penalty: number;
  no_repeat_ngram_size: number;
  max_tokens: number;
}

export interface AbRatingRecord {
  id: string;
  createdAt: number;
  category: string;
  prompt: string;
  leftModel: string;
  leftText: string;
  rightModel: string;
  rightText: string;
  winner: "left" | "right" | "tie";
  fluency: number;
  coherence: number;
  grammar: number;
  notes: string;
}

const DB_NAME = "mini-gpt-vi-db";
const DB_VERSION = 1;
const STORE_KV = "kv_store";

export interface LocalStorageAdapter {
  get<T>(key: string, fallback: T): Promise<T>;
  set<T>(key: string, value: T): Promise<void>;
  isFallback(): boolean;
}

/**
 * Bộ lưu trữ IndexedDB cục bộ tự động chuyển sang RAM nếu trình duyệt chặn hoặc lỗi IndexedDB.
 */
export function createStorageAdapter(customIdb?: IDBFactory | null): LocalStorageAdapter {
  const memoryFallback = new Map<string, unknown>();
  let fallbackActive = false;

  const openDb = async (): Promise<IDBDatabase | null> => {
    if (fallbackActive) return null;
    const idb =
      customIdb !== undefined
        ? customIdb
        : typeof globalThis !== "undefined" && "indexedDB" in globalThis
          ? globalThis.indexedDB
          : null;
    if (!idb) {
      fallbackActive = true;
      return null;
    }

    try {
      return await new Promise<IDBDatabase>((resolve, reject) => {
        const req = idb.open(DB_NAME, DB_VERSION);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(STORE_KV)) {
            db.createObjectStore(STORE_KV, { keyPath: "key" });
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error ?? new Error("IndexedDB open failed"));
      });
    } catch {
      fallbackActive = true;
      return null;
    }
  };

  return {
    isFallback: () => fallbackActive,

    async get<T>(key: string, fallback: T): Promise<T> {
      const db = await openDb();
      if (!db) {
        return memoryFallback.has(key) ? (memoryFallback.get(key) as T) : fallback;
      }
      try {
        const val = await new Promise<T>((resolve, reject) => {
          const tx = db.transaction(STORE_KV, "readonly");
          const store = tx.objectStore(STORE_KV);
          const req = store.get(key);
          req.onsuccess = () => {
            const row = req.result as { key: string; value: T } | undefined;
            resolve(row ? row.value : fallback);
          };
          req.onerror = () => reject(req.error);
        });
        db.close();
        return val;
      } catch {
        fallbackActive = true;
        return memoryFallback.has(key) ? (memoryFallback.get(key) as T) : fallback;
      }
    },

    async set<T>(key: string, value: T): Promise<void> {
      memoryFallback.set(key, value);
      const db = await openDb();
      if (!db) return;
      try {
        await new Promise<void>((resolve, reject) => {
          const tx = db.transaction(STORE_KV, "readwrite");
          const store = tx.objectStore(STORE_KV);
          const req = store.put({ key, value });
          req.onsuccess = () => resolve();
          req.onerror = () => reject(req.error);
        });
        db.close();
      } catch {
        fallbackActive = true;
      }
    },
  };
}
