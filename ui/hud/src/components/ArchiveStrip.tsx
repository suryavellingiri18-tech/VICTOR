import {
  AssistantState,
  FeedEntry,
  TelemetrySnapshot,
  ThemeMode,
  ToolCallChip,
} from "../types/events";
import { PillNav, PillNavItem } from "./PillNav";
import { VictorGlass } from "./VictorGlass";

export type ArchiveTab = "history" | "memory" | "logs" | "tasks";

interface ArchiveStripProps {
  activeTab: ArchiveTab | null;
  onSelectTab: (tab: ArchiveTab | null) => void;
  connected: boolean;
  theme: ThemeMode;
  assistantState: AssistantState;
  stateReason: string;
  wsUrl: string;
  seq: number;
  telemetry: TelemetrySnapshot;
  feed: FeedEntry[];
  notices: FeedEntry[];
  recentTools: ToolCallChip[];
}

const TABS: ReadonlyArray<PillNavItem<ArchiveTab>> = [
  { id: "history", label: "History" },
  { id: "memory", label: "Memory" },
  { id: "logs", label: "Logs" },
  { id: "tasks", label: "Tasks" },
];

export function ArchiveStrip({
  activeTab,
  onSelectTab,
  connected,
  theme,
  assistantState,
  stateReason,
  wsUrl,
  seq,
  telemetry,
  feed,
  notices,
  recentTools,
}: ArchiveStripProps) {
  const turns = feed.filter(
    (entry) => entry.kind === "user" || entry.kind === "assistant",
  );

  const toggleTab = (tab: ArchiveTab) => {
    onSelectTab(activeTab === tab ? null : tab);
  };

  return (
    <div className="archive-strip-wrap">
      {activeTab && (
        <VictorGlass
          as="section"
          theme={theme}
          variant="elevated"
          cornerRadius={16}
          className="archive-drawer"
          ariaLabel={`Archive ${activeTab}`}
        >
          <div className="archive-drawer-head">
            <span className="tile-kicker">
              {TABS.find((t) => t.id === activeTab)?.label}
            </span>
            <button
              type="button"
              className="micro-action-btn specular-rim"
              onClick={() => onSelectTab(null)}
            >
              Close
            </button>
          </div>

          {activeTab === "history" && (
            <div className="archive-list">
              {turns.length === 0 ? (
                <div className="compact-sub">No conversation turns recorded yet</div>
              ) : (
                turns.slice(0, 14).map((entry) => (
                  <div key={entry.id} className="archive-item">
                    <div className="archive-item-head">
                      <span className="archive-item-title">{entry.title}</span>
                      <span className="compact-sub">{entry.meta}</span>
                    </div>
                    <div className="archive-item-body">{entry.text}</div>
                  </div>
                ))
              )}
            </div>
          )}

          {activeTab === "memory" && (
            <div className="archive-list">
              <div className="archive-item">
                <div className="archive-item-head">
                  <span className="archive-item-title">Session working memory</span>
                  <span className="compact-sub">
                    <span className="mono">{turns.length}</span> turns
                  </span>
                </div>
                <div className="archive-item-body">
                  Short-term context stays in this active session. Persistent memory is local-only
                  and not streamed to the HUD.
                </div>
              </div>
            </div>
          )}

          {activeTab === "logs" && (
            <div className="archive-list">
              <div className="archive-item">
                <div className="archive-item-head">
                  <span className="archive-item-title">Bridge &amp; host state</span>
                  <span className="compact-sub mono">#{seq}</span>
                </div>
                <div className="archive-item-body">
                  {connected ? "Connected" : "Offline"} ({wsUrl}) · State {assistantState} ·{" "}
                  {stateReason || "Nominal"} · Net {telemetry.network_type ?? "Unknown"}
                </div>
              </div>
              {notices.slice(0, 8).map((n) => (
                <div key={n.id} className="archive-item">
                  <div className="archive-item-head">
                    <span className="archive-item-title">{n.title}</span>
                    <span className="compact-sub">{n.meta}</span>
                  </div>
                  <div className="archive-item-body">{n.text}</div>
                </div>
              ))}
            </div>
          )}

          {activeTab === "tasks" && (
            <div className="archive-list">
              {recentTools.length === 0 ? (
                <div className="compact-sub">No tool executions recorded yet</div>
              ) : (
                recentTools.map((tool) => (
                  <div key={tool.id} className="archive-item">
                    <div className="archive-item-head">
                      <span className="archive-item-title">
                        {tool.ok ? "OK" : "ERR"} · {tool.tool_name}
                      </span>
                      <span className="compact-sub">{tool.intent || "tool"}</span>
                    </div>
                    <div className="archive-item-body">{tool.summary}</div>
                  </div>
                ))
              )}
            </div>
          )}
        </VictorGlass>
      )}

      <PillNav
        items={TABS}
        activeId={activeTab}
        theme={theme}
        onSelect={toggleTab}
        ariaLabel="Archive views"
      />
    </div>
  );
}
