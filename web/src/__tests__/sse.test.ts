import { describe, expect, it } from "vitest";
import { consumeSSEByteReader } from "../utils/sse";

describe("SSE Multi-byte Vietnamese UTF-8 Stream Decoder", () => {
  it("keeps multi-byte Vietnamese diacritics intact even when chunks split mid-codepoint", async () => {
    const encoder = new TextEncoder();
    const expectedText = "Tiếng Việt có dấu chuẩn xác: đăâêôơư và ĐĂÂÊÔƠƯ!";
    const chunkPayload = `data: {"id":"1","object":"text_completion.chunk","created":1,"model":"m","text":"${expectedText}"}\n\ndata: [DONE]\n\n`;
    const allBytes = encoder.encode(chunkPayload);

    // Cắt cưỡng bức thành từng lát 3 byte (cắt thẳng giữa nhiều ký tự UTF-8 3-byte tiếng Việt)
    let cursor = 0;
    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (cursor >= allBytes.length) {
          controller.close();
          return;
        }
        const slice = allBytes.slice(cursor, cursor + 3);
        cursor += 3;
        controller.enqueue(slice);
      },
    });

    const receivedTexts: string[] = [];
    await consumeSSEByteReader<{ text?: string }>(stream.getReader(), (chunk) => {
      if (typeof chunk.text === "string") {
        receivedTexts.push(chunk.text);
      }
    });

    const combined = receivedTexts.join("");
    expect(combined).toBe(expectedText);
    expect(combined).not.toContain("\uFFFD");
  });
});
