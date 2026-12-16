import { describe, expect, it } from "vitest";
import { render } from "preact";
import { renderSafeMarkdown, sanitizeLinkHref } from "../utils/markdown";

describe("Safe Streaming Markdown & XSS Defense", () => {
  it("escapes raw HTML/SVG/onerror payloads cleanly without executing scripts", () => {
    const container = document.createElement("div");
    const xssPayload = [
      '<script>window.__xss=1</script>',
      '<img src=x onerror="alert(1)">',
      '<svg onload="fetch(\'https://evil.example\')"></svg>',
      "",
      "```python\nprint('<script>safe</script>')\n```",
    ].join("\n");

    render(renderSafeMarkdown(xssPayload), container);

    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("svg")).toBeNull();
    expect(container.innerHTML).not.toContain("<script>");
    expect(container.textContent).toContain("<script>window.__xss=1</script>");
    expect(container.textContent).toContain("onerror=");
  });

  it("blocks javascript:, data:, vbscript: links and allows https links with rel=noopener noreferrer", () => {
    expect(sanitizeLinkHref("javascript:alert(1)")).toBeNull();
    expect(sanitizeLinkHref("  JaVaScRiPt:alert(1)")).toBeNull();
    expect(sanitizeLinkHref("data:text/html,<script>1</script>")).toBeNull();
    expect(sanitizeLinkHref("https://example.org/docs")).toBe("https://example.org/docs");

    const container = document.createElement("div");
    const md =
      "Bấm [nguy hiểm](javascript:alert(1)) và [an toàn](https://huggingface.co/bach11/mini-gpt-vi).";
    render(renderSafeMarkdown(md), container);

    const anchors = container.querySelectorAll("a");
    expect(anchors.length).toBe(1);
    expect(anchors[0].getAttribute("href")).toBe("https://huggingface.co/bach11/mini-gpt-vi");
    expect(anchors[0].getAttribute("rel")).toBe("noopener noreferrer");
    expect(container.textContent).toContain("nguy hiểm");
  });
});
