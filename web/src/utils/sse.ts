/**
 * Trình đọc SSE chống vỡ dấu tiếng Việt ngay cả khi chunk TCP cắt giữa chuỗi byte UTF-8.
 */

export async function consumeSSEStream<T extends Record<string, unknown>>(
  response: Response,
  onData: (chunk: T) => void,
): Promise<void> {
  if (!response.body) {
    throw new Error("Máy chủ không trả về luồng dữ liệu.");
  }
  await consumeSSEByteReader(response.body.getReader(), onData);
}

export async function consumeSSEByteReader<T extends Record<string, unknown>>(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  onData: (chunk: T) => void,
): Promise<void> {
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const processEvents = (flushAll: boolean): boolean => {
    const normalized = buffer.replace(/\r\n/g, "\n");
    const parts = normalized.split("\n\n");
    const completeParts = flushAll ? parts : parts.slice(0, -1);
    buffer = flushAll ? "" : parts[parts.length - 1] ?? "";

    for (const rawEvent of completeParts) {
      if (!rawEvent.trim()) continue;
      const lines = rawEvent.split("\n");
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith("data:")) continue;
        const payloadStr = line.slice(5).trim();
        if (!payloadStr) continue;
        if (payloadStr === "[DONE]") return true;
        const parsed = JSON.parse(payloadStr) as T & {
          error?: { message?: string };
        };
        if (parsed.error) {
          throw new Error(parsed.error.message || "Lỗi sinh văn bản từ máy chủ.");
        }
        onData(parsed);
      }
    }
    return false;
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    if (processEvents(false)) return;
  }

  buffer += decoder.decode(new Uint8Array(), { stream: false });
  if (buffer.trim()) {
    processEvents(true);
  }
}
