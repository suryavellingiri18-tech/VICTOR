import { PointerEvent, useEffect, useRef, useState } from "react";
import { TurnEntry } from "../types/events";
import { FormattedMessage } from "./FormattedMessage";

interface CarouselProps {
  turns: TurnEntry[];
  pendingThinking?: boolean;
}

export function Carousel({ turns, pendingThinking = false }: CarouselProps) {
  const [index, setIndex] = useState(Math.max(0, turns.length - 1));
  const dragStartXRef = useRef<number | null>(null);
  const lastLenRef = useRef(turns.length);
  const replyScrollRefs = useRef<Record<string, HTMLDivElement | null>>({});

  // Follow newly arriving turns automatically
  useEffect(() => {
    if (turns.length > lastLenRef.current || index >= turns.length) {
      setIndex(Math.max(0, turns.length - 1));
    }
    lastLenRef.current = turns.length;
  }, [turns.length, index]);

  const safeIdx = turns.length > 0 ? Math.max(0, Math.min(turns.length - 1, index)) : 0;
  const activeTurn = turns[safeIdx];

  // Prevent top-line clipping by resetting scrollTop when switching turns or updating active reply
  useEffect(() => {
    if (!activeTurn) return;
    const el = replyScrollRefs.current[activeTurn.id];
    if (el) {
      el.scrollTop = 0;
    }
  }, [activeTurn?.id, activeTurn?.replyText, safeIdx]);

  if (turns.length === 0) {
    return (
      <div className="carousel-empty">
        <span className="response-text">
          {pendingThinking ? "Generating reply" : "Ready"}
        </span>
      </div>
    );
  }

  const goPrev = () => setIndex((i) => Math.max(0, i - 1));
  const goNext = () => setIndex((i) => Math.min(turns.length - 1, i + 1));

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    const target = e.target as HTMLElement | null;
    if (target?.closest("pre, code, button, a, input")) {
      dragStartXRef.current = null;
      return;
    }
    dragStartXRef.current = e.clientX;
  };

  const onPointerUp = (e: PointerEvent<HTMLDivElement>) => {
    if (dragStartXRef.current === null) return;
    const dx = e.clientX - dragStartXRef.current;
    dragStartXRef.current = null;
    if (dx > 40) goPrev();
    else if (dx < -40) goNext();
  };

  return (
    <div
      className="turn-carousel"
      onPointerDown={onPointerDown}
      onPointerUp={onPointerUp}
      onPointerCancel={() => {
        dragStartXRef.current = null;
      }}
    >
      <div className="carousel-viewport">
        <div
          className="carousel-track"
          style={{ transform: `translateX(-${safeIdx * 100}%)` }}
        >
          {turns.map((turn) => (
            <article key={turn.id} className="carousel-slide">
              {turn.userText ? (
                <div className="turn-prompt">
                  <span className="turn-speaker">You</span>
                  <span className="turn-prompt-text">{turn.userText}</span>
                </div>
              ) : null}

              {turn.tools.length > 0 && (
                <div className="tool-row">
                  {turn.tools.map((tool) => (
                    <span
                      key={tool.id}
                      className={`tool-chip ${tool.ok ? "" : "err"}`}
                      title={tool.summary}
                    >
                      {tool.ok ? (
                        <svg width="10" height="10" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
                          <path d="M2.2 6.4 4.8 9 9.8 3.2" strokeLinecap="round" strokeLinejoin="round" />
                        </svg>
                      ) : (
                        <svg width="10" height="10" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
                          <path d="M3 3l6 6M9 3l-6 6" strokeLinecap="round" />
                        </svg>
                      )}
                      <span>{tool.tool_name}</span>
                    </span>
                  ))}
                </div>
              )}

              {(turn.replyText || pendingThinking) && (
                <div
                  ref={(el) => {
                    replyScrollRefs.current[turn.id] = el;
                  }}
                  className={`response-text ${turn.isError ? "error-text" : ""}`}
                >
                  {turn.replyText ? (
                    <FormattedMessage text={turn.replyText} />
                  ) : (
                    "Thinking"
                  )}
                </div>
              )}

              {turn.meta && <div className="turn-meta-chip">{turn.meta}</div>}
            </article>
          ))}
        </div>
      </div>

      {turns.length > 1 && (
        <div className="carousel-nav-row">
          <button
            type="button"
            className="micro-toggle specular-rim"
            onClick={goPrev}
            disabled={safeIdx === 0}
            aria-label="Previous turn"
          >
            <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.8">
              <path d="M10 3.5 5.5 8 10 12.5" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>

          <span className="carousel-counter mono">
            {safeIdx + 1} / {turns.length}
          </span>

          <button
            type="button"
            className="micro-toggle specular-rim"
            onClick={goNext}
            disabled={safeIdx >= turns.length - 1}
            aria-label="Next turn"
          >
            <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.8">
              <path d="M6 3.5 10.5 8 6 12.5" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
        </div>
      )}
    </div>
  );
}
