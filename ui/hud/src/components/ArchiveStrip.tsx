import { FormEvent, useEffect, useState } from "react";
import {
  AssistantState,
  FeedEntry,
  MemoryFact,
  PersistedTurn,
  TaskItem,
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
  persistedTurns: PersistedTurn[];
  memoryFacts: MemoryFact[];
  tasks: TaskItem[];
  onMemoryDelete: (target: { id?: number; query?: string }) => boolean;
  onMemoryClear: () => boolean;
  onTaskAdd: (title: string, dueHint?: string) => boolean;
  onTaskToggle: (id: number) => boolean;
  onTaskDelete: (id: number) => boolean;
}

const TABS: ReadonlyArray<PillNavItem<ArchiveTab>> = [
  { id: "history", label: "History" },
  { id: "memory", label: "Memory" },
  { id: "logs", label: "Logs" },
  { id: "tasks", label: "Tasks" },
];

function formatShortTime(iso: string): string {
  if (!iso) return "";
  const ms = Date.parse(iso);
  if (Number.isNaN(ms)) return "";
  return new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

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
  persistedTurns,
  memoryFacts,
  tasks,
  onMemoryDelete,
  onMemoryClear,
  onTaskAdd,
  onTaskToggle,
  onTaskDelete,
}: ArchiveStripProps) {
  const [memoryQuery, setMemoryQuery] = useState("");
  const [confirmClearMemory, setConfirmClearMemory] = useState(false);
  const [newTaskTitle, setNewTaskTitle] = useState("");

  useEffect(() => {
    setConfirmClearMemory(false);
  }, [activeTab]);

  const sessionTurns = feed.filter(
    (entry) => entry.kind === "user" || entry.kind === "assistant",
  );

  const normalizedQuery = memoryQuery.trim().toLowerCase();
  const filteredFacts = normalizedQuery
    ? memoryFacts.filter(
        (fact) =>
          fact.key.toLowerCase().includes(normalizedQuery) ||
          fact.value.toLowerCase().includes(normalizedQuery) ||
          fact.category.toLowerCase().includes(normalizedQuery),
      )
    : memoryFacts;

  const toggleTab = (tab: ArchiveTab) => {
    onSelectTab(activeTab === tab ? null : tab);
  };

  const handleTaskSubmit = (e: FormEvent) => {
    e.preventDefault();
    const clean = newTaskTitle.trim();
    if (!clean) return;
    if (onTaskAdd(clean)) {
      setNewTaskTitle("");
    }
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
              {persistedTurns.length > 0 ? (
                persistedTurns.slice(0, 20).map((turn) => (
                  <div key={turn.id} className="archive-item">
                    <div className="archive-item-head">
                      <span className="archive-item-title">{turn.user_text}</span>
                      <span className="compact-sub mono">
                        {turn.route} · {Math.round(turn.latency_ms)}ms
                        {turn.created_at ? ` · ${formatShortTime(turn.created_at)}` : ""}
                      </span>
                    </div>
                    <div className="archive-item-body">{turn.assistant_text}</div>
                  </div>
                ))
              ) : sessionTurns.length === 0 ? (
                <div className="compact-sub">No conversation turns recorded yet</div>
              ) : (
                sessionTurns.slice(0, 14).map((entry) => (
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
              <div className="archive-toolbar">
                <label htmlFor="archive-memory-filter" className="sr-only">
                  Filter saved memory facts
                </label>
                <input
                  id="archive-memory-filter"
                  type="text"
                  className="archive-input"
                  value={memoryQuery}
                  onChange={(e) => setMemoryQuery(e.target.value)}
                  placeholder="Filter facts..."
                />
                {memoryFacts.length > 0 && (
                  confirmClearMemory ? (
                    <div className="archive-row-actions">
                      <button
                        type="button"
                        className="micro-action-btn archive-danger-btn"
                        onClick={() => {
                          onMemoryClear();
                          setConfirmClearMemory(false);
                        }}
                      >
                        Confirm clear
                      </button>
                      <button
                        type="button"
                        className="micro-action-btn"
                        onClick={() => setConfirmClearMemory(false)}
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      className="micro-action-btn"
                      onClick={() => setConfirmClearMemory(true)}
                    >
                      Clear all
                    </button>
                  )
                )}
              </div>

              {filteredFacts.length === 0 ? (
                <div className="compact-sub">
                  {memoryFacts.length === 0
                    ? "No saved memory facts yet"
                    : "No saved facts match this filter"}
                </div>
              ) : (
                filteredFacts.map((fact) => (
                  <div key={fact.id} className="archive-item">
                    <div className="archive-item-head">
                      <span className="archive-item-title">{fact.key}</span>
                      <div className="archive-row-actions">
                        <span className="archive-meta-chip">{fact.category}</span>
                        <button
                          type="button"
                          className="micro-action-btn"
                          aria-label={`Delete fact ${fact.key}`}
                          onClick={() => onMemoryDelete({ id: fact.id })}
                        >
                          Delete
                        </button>
                      </div>
                    </div>
                    <div className="archive-item-body">{fact.value}</div>
                  </div>
                ))
              )}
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
              {recentTools.slice(0, 5).map((tool) => (
                <div key={tool.id} className="archive-item">
                  <div className="archive-item-head">
                    <span className="archive-item-title">
                      {tool.ok ? "OK" : "ERR"} · {tool.tool_name}
                    </span>
                    <span className="compact-sub">{tool.intent || "tool"}</span>
                  </div>
                  <div className="archive-item-body">{tool.summary}</div>
                </div>
              ))}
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
              <form className="archive-toolbar" onSubmit={handleTaskSubmit}>
                <label htmlFor="archive-task-input" className="sr-only">
                  Add a new task
                </label>
                <input
                  id="archive-task-input"
                  type="text"
                  className="archive-input"
                  value={newTaskTitle}
                  onChange={(e) => setNewTaskTitle(e.target.value)}
                  placeholder="Add task..."
                />
                <button
                  type="submit"
                  className="micro-action-btn specular-rim"
                  disabled={!newTaskTitle.trim()}
                >
                  Add
                </button>
              </form>

              {tasks.length === 0 ? (
                <div className="compact-sub">No tasks saved yet</div>
              ) : (
                tasks.map((task) => {
                  const isDone = task.status === "done";
                  return (
                    <div key={task.id} className="archive-item archive-task-row">
                      <button
                        type="button"
                        className={`archive-task-check ${isDone ? "is-done" : ""}`}
                        aria-pressed={isDone}
                        aria-label={`Mark ${task.title} ${isDone ? "open" : "done"}`}
                        onClick={() => onTaskToggle(task.id)}
                      >
                        {isDone ? "✓" : ""}
                      </button>
                      <div className="archive-task-copy">
                        <div className={`archive-item-title ${isDone ? "archive-task-done" : ""}`}>
                          {task.title}
                        </div>
                        {task.due_hint && (
                          <div className="compact-sub">{task.due_hint}</div>
                        )}
                      </div>
                      <button
                        type="button"
                        className="micro-action-btn"
                        aria-label={`Delete task ${task.title}`}
                        onClick={() => onTaskDelete(task.id)}
                      >
                        Delete
                      </button>
                    </div>
                  );
                })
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
