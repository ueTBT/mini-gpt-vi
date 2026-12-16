import { Fragment, h, type ComponentChildren } from "preact";

const SAFE_URL_PROTOCOLS = new Set(["http:", "https:"]);

/**
 * Chỉ cho phép URL http/https hoặc đường dẫn tương đối an toàn; chặn hoàn toàn javascript:/data:/vbscript:.
 */
export function sanitizeLinkHref(rawUrl: string): string | null {
  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
  if (trimmed.startsWith("/") || trimmed.startsWith("#") || trimmed.startsWith("./")) {
    return trimmed;
  }
  try {
    const parsed = new URL(trimmed);
    return SAFE_URL_PROTOCOLS.has(parsed.protocol) ? parsed.toString() : null;
  } catch {
    return null;
  }
}

function renderInline(text: string): ComponentChildren[] {
  const out: ComponentChildren[] = [];
  const tokenRegex = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\([^)]+\))/g;
  let lastIndex = 0;
  let keyCounter = 0;
  let match: RegExpExecArray | null;

  while ((match = tokenRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      out.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    const key = `inl-${keyCounter++}`;
    if (token.startsWith("`") && token.endsWith("`")) {
      out.push(h("code", { key, class: "md-inline-code" }, token.slice(1, -1)));
    } else if (token.startsWith("**") && token.endsWith("**")) {
      out.push(h("strong", { key }, token.slice(2, -2)));
    } else if (token.startsWith("*") && token.endsWith("*")) {
      out.push(h("em", { key }, token.slice(1, -1)));
    } else if (token.startsWith("[")) {
      const linkMatch = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(token);
      if (linkMatch) {
        const [, label, href] = linkMatch;
        const safeHref = sanitizeLinkHref(href);
        if (safeHref) {
          out.push(
            h(
              "a",
              {
                key,
                href: safeHref,
                target: "_blank",
                rel: "noopener noreferrer",
                class: "md-link",
              },
              label,
            ),
          );
        } else {
          out.push(label);
        }
      } else {
        out.push(token);
      }
    }
    lastIndex = tokenRegex.lastIndex;
  }

  if (lastIndex < text.length) {
    out.push(text.slice(lastIndex));
  }
  return out;
}

/**
 * Bộ render Markdown & Code an toàn theo chunk SSE (render trực tiếp thành Preact VNode,
 * không dùng innerHTML/dangerouslySetInnerHTML nên miễn nhiễm XSS).
 */
export function renderSafeMarkdown(markdown: string): ComponentChildren {
  if (!markdown) return null;
  const lines = markdown.replace(/\r\n/g, "\n").split("\n");
  const blocks: ComponentChildren[] = [];

  let i = 0;
  let blockKey = 0;
  while (i < lines.length) {
    const line = lines[i];

    // Khối mã fenced ``` (kể cả khi chưa đóng lúc đang stream SSE)
    if (line.trimStart().startsWith("```")) {
      const lang = line.trimStart().slice(3).trim();
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trimStart().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length && lines[i].trimStart().startsWith("```")) {
        i += 1;
      }
      blocks.push(
        h(
          "pre",
          { key: `code-${blockKey++}`, class: "md-code-block" },
          lang ? h("span", { class: "md-code-lang" }, lang) : null,
          h("code", null, codeLines.join("\n")),
        ),
      );
      continue;
    }

    // Tiêu đề #, ##, ###
    const headingMatch = /^(#{1,3})\s+(.+)$/.exec(line);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const tag = level === 1 ? "h3" : level === 2 ? "h4" : "h5";
      blocks.push(
        h(tag, { key: `hd-${blockKey++}`, class: "md-heading" }, ...renderInline(headingMatch[2])),
      );
      i += 1;
      continue;
    }

    // Danh sách gạch đầu dòng - hoặc *
    if (/^\s*[-*]\s+/.test(line)) {
      const items: ComponentChildren[] = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        const content = lines[i].replace(/^\s*[-*]\s+/, "");
        items.push(h("li", { key: `li-${i}` }, ...renderInline(content)));
        i += 1;
      }
      blocks.push(h("ul", { key: `ul-${blockKey++}`, class: "md-list" }, items));
      continue;
    }

    // Danh sách đánh số 1. 2.
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: ComponentChildren[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        const content = lines[i].replace(/^\s*\d+\.\s+/, "");
        items.push(h("li", { key: `oli-${i}` }, ...renderInline(content)));
        i += 1;
      }
      blocks.push(h("ol", { key: `ol-${blockKey++}`, class: "md-list" }, items));
      continue;
    }

    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Đoạn văn bản gộp các dòng thường liên tiếp
    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !lines[i].trimStart().startsWith("```") &&
      !/^(#{1,3})\s+/.test(lines[i]) &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i])
    ) {
      paraLines.push(lines[i]);
      i += 1;
    }
    const paraChildren: ComponentChildren[] = [];
    paraLines.forEach((pLine, idx) => {
      if (idx > 0) paraChildren.push(h("br", { key: `br-${idx}` }));
      paraChildren.push(...renderInline(pLine));
    });
    blocks.push(h("p", { key: `p-${blockKey++}`, class: "md-para" }, paraChildren));
  }

  return h(Fragment, null, blocks);
}
