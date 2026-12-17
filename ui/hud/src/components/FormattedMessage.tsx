import { Fragment, ReactNode, useEffect, useRef, useState } from "react";

interface FormattedMessageProps {
  text: string;
  className?: string;
}

type BlockNode =
  | { kind: "code"; lang: string; code: string }
  | { kind: "raster_img"; alt: string; src: string }
  | { kind: "ul"; items: string[] }
  | { kind: "ol"; items: string[] }
  | { kind: "heading"; text: string }
  | { kind: "paragraph"; lines: string[] };

const FENCE_OPEN_RE = /^```([A-Za-z0-9_+-]*)\s*$/;
const FENCE_CLOSE_RE = /^```\s*$/;
const HEADING_RE = /^#{1,3}\s+(.+)$/;
const RASTER_IMAGE_MD_RE = /^!\[([^\]]*)\]\((data:image\/(?:png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/=]+)\)$/i;
const UL_ITEM_RE = /^\s*[-*•]\s+(.+)$/;
const OL_ITEM_RE = /^\s*\d+[.)]\s+(.+)$/;
const INLINE_TOKEN_RE = /(`[^`\n]+`|\*\*[^*\n]+?\*\*|__[^_\n]+?__)/g;

function parseMarkdownBlocks(rawText: string): BlockNode[] {
  const normalized = (rawText || "").replace(/\r\n?/g, "\n");
  const lines = normalized.split("\n");
  const blocks: BlockNode[] = [];

  let i = 0;
  while (i < lines.length) {
    const line = lines[i];

    // 1. Fenced code block (```lang ... ```)
    const openMatch = FENCE_OPEN_RE.exec(line.trim());
    if (openMatch) {
      const lang = openMatch[1] || "";
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !FENCE_CLOSE_RE.test(lines[i].trim())) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length && FENCE_CLOSE_RE.test(lines[i].trim())) {
        i += 1;
      }
      blocks.push({ kind: "code", lang, code: codeLines.join("\n") });
      continue;
    }

    // 2. Skip blank separator lines
    if (!line.trim()) {
      i += 1;
      continue;
    }

    // 3. Heading or safe raster data:image/* <img> preview line (SVG data URIs rejected; never dangerouslySetInnerHTML)
    const imgMatch = RASTER_IMAGE_MD_RE.exec(line.trim());
    if (imgMatch) {
      blocks.push({ kind: "raster_img", alt: imgMatch[1] || "Image preview", src: imgMatch[2] });
      i += 1;
      continue;
    }

    const headingMatch = HEADING_RE.exec(line.trim());
    if (headingMatch) {
      blocks.push({ kind: "heading", text: headingMatch[1].trim() });
      i += 1;
      continue;
    }

    // 4. Unordered list
    if (UL_ITEM_RE.test(line)) {
      const items: string[] = [];
      while (i < lines.length) {
        const m = UL_ITEM_RE.exec(lines[i]);
        if (!m) break;
        items.push(m[1].trim());
        i += 1;
      }
      blocks.push({ kind: "ul", items });
      continue;
    }

    // 5. Ordered list
    if (OL_ITEM_RE.test(line)) {
      const items: string[] = [];
      while (i < lines.length) {
        const m = OL_ITEM_RE.exec(lines[i]);
        if (!m) break;
        items.push(m[1].trim());
        i += 1;
      }
      blocks.push({ kind: "ol", items });
      continue;
    }

    // 6. Paragraph block (preserving internal line breaks until next block or blank line)
    const paraLines: string[] = [];
    while (i < lines.length) {
      const cur = lines[i];
      if (
        !cur.trim() ||
        FENCE_OPEN_RE.test(cur.trim()) ||
        HEADING_RE.test(cur.trim()) ||
        UL_ITEM_RE.test(cur) ||
        OL_ITEM_RE.test(cur)
      ) {
        break;
      }
      paraLines.push(cur);
      i += 1;
    }
    if (paraLines.length > 0) {
      blocks.push({ kind: "paragraph", lines: paraLines });
    }
  }

  return blocks;
}

function renderInlineNodes(line: string, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  let lastIndex = 0;
  let tokenIdx = 0;
  INLINE_TOKEN_RE.lastIndex = 0;

  let match: RegExpExecArray | null = INLINE_TOKEN_RE.exec(line);
  while (match !== null) {
    if (match.index > lastIndex) {
      nodes.push(line.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code key={`${keyPrefix}-c-${tokenIdx}`} className="md-inline-code mono">
          {token.slice(1, -1)}
        </code>,
      );
    } else if (
      (token.startsWith("**") && token.endsWith("**")) ||
      (token.startsWith("__") && token.endsWith("__"))
    ) {
      nodes.push(
        <strong key={`${keyPrefix}-b-${tokenIdx}`} className="md-bold">
          {token.slice(2, -2)}
        </strong>,
      );
    } else {
      nodes.push(token);
    }
    tokenIdx += 1;
    lastIndex = match.index + token.length;
    match = INLINE_TOKEN_RE.exec(line);
  }

  if (lastIndex < line.length) {
    nodes.push(line.slice(lastIndex));
  }
  return nodes;
}

function copyTextSafe(text: string): Promise<boolean> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    return navigator.clipboard.writeText(text).then(
      () => true,
      () => false,
    );
  }
  if (typeof document === "undefined") return Promise.resolve(false);
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return Promise.resolve(ok);
  } catch {
    return Promise.resolve(false);
  }
}

export function FormattedMessage({ text, className = "" }: FormattedMessageProps) {
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const blocks = parseMarkdownBlocks(text);
  if (blocks.length === 0) {
    return <div className={`formatted-message ${className}`.trim()}>{text}</div>;
  }

  const handleCopy = async (code: string, idx: number) => {
    const ok = await copyTextSafe(code);
    if (!ok) return;
    setCopiedIdx(idx);
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    timerRef.current = window.setTimeout(() => {
      setCopiedIdx(null);
      timerRef.current = null;
    }, 1500);
  };

  return (
    <div className={`formatted-message ${className}`.trim()}>
      {blocks.map((block, bIdx) => {
        if (block.kind === "code") {
          const isCopied = copiedIdx === bIdx;
          return (
            <div key={`b-${bIdx}`} className="md-code-block">
              <div className="md-code-head">
                <span className="md-code-lang mono">{block.lang || "code"}</span>
                <button
                  type="button"
                  className="micro-action-btn md-copy-btn"
                  onClick={() => void handleCopy(block.code, bIdx)}
                  aria-label={`Copy ${block.lang || "code"} snippet`}
                >
                  {isCopied ? "Copied" : "Copy"}
                </button>
              </div>
              <pre className="md-code-pre mono">
                <code>{block.code}</code>
              </pre>
            </div>
          );
        }

        if (block.kind === "raster_img") {
          return (
            <div key={`b-${bIdx}`} className="md-svg-preview-wrap">
              <img src={block.src} alt={block.alt} className="md-svg-preview" draggable={false} />
            </div>
          );
        }

        if (block.kind === "heading") {
          return (
            <div key={`b-${bIdx}`} className="md-heading">
              {renderInlineNodes(block.text, `b-${bIdx}`)}
            </div>
          );
        }

        if (block.kind === "ul") {
          return (
            <ul key={`b-${bIdx}`} className="md-list">
              {block.items.map((item, itemIdx) => (
                <li key={`b-${bIdx}-li-${itemIdx}`}>
                  {renderInlineNodes(item, `b-${bIdx}-li-${itemIdx}`)}
                </li>
              ))}
            </ul>
          );
        }

        if (block.kind === "ol") {
          return (
            <ol key={`b-${bIdx}`} className="md-list md-list-ordered">
              {block.items.map((item, itemIdx) => (
                <li key={`b-${bIdx}-li-${itemIdx}`}>
                  {renderInlineNodes(item, `b-${bIdx}-li-${itemIdx}`)}
                </li>
              ))}
            </ol>
          );
        }

        return (
          <p key={`b-${bIdx}`} className="md-paragraph">
            {block.lines.map((line, lineIdx) => (
              <Fragment key={`b-${bIdx}-l-${lineIdx}`}>
                {lineIdx > 0 && <br />}
                {renderInlineNodes(line, `b-${bIdx}-l-${lineIdx}`)}
              </Fragment>
            ))}
          </p>
        );
      })}
    </div>
  );
}
