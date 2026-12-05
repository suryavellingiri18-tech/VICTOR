---
name: VICTOR Desktop HUD
description: Ambient telemetry instrument pairing Obsidian dark graphite and Porcelain light clarity with restrained crimson live states.
colors:
  signal-crimson: "#e11d48"
  telemetry-emerald: "#10b981"
  telemetry-amber: "#f59e0b"
  void-obsidian: "#08090b"
  obsidian-surface: "rgba(17, 19, 24, 0.88)"
  obsidian-elevated: "rgba(24, 27, 34, 0.96)"
  obsidian-border: "#1e222b"
  obsidian-border-strong: "#2c3240"
  porcelain-mist: "#f2f3f5"
  porcelain-surface: "rgba(255, 255, 255, 0.94)"
  porcelain-border: "#e2e5eb"
  silver-ink: "#f3f4f6"
  obsidian-ink: "#16181d"
  slate-secondary: "#9ca3af"
  muted-graphite: "#6b7280"
typography:
  display:
    fontFamily: "Inter, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "2.625rem"
    fontWeight: 300
    lineHeight: 1
    letterSpacing: "-0.025em"
  headline:
    fontFamily: "Inter, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "1.125rem"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "-0.01em"
  title:
    fontFamily: "Inter, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "0.02em"
  body:
    fontFamily: "Inter, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 400
    lineHeight: 1.45
    letterSpacing: "0em"
  label:
    fontFamily: "Inter, Segoe UI, system-ui, -apple-system, sans-serif"
    fontSize: "0.6875rem"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "0.1em"
  mono:
    fontFamily: "Cascadia Mono, Consolas, SFMono-Regular, monospace"
    fontSize: "0.6875rem"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "0.06em"
rounded:
  sm: "8px"
  md: "10px"
  lg: "18px"
  dock: "20px"
  pill: "999px"
spacing:
  xs: "6px"
  sm: "8px"
  md: "10px"
  lg: "16px"
  xl: "20px"
components:
  header-bar:
    height: "48px"
    textColor: "{colors.silver-ink}"
  tile-surface:
    backgroundColor: "{colors.obsidian-surface}"
    textColor: "{colors.silver-ink}"
    rounded: "{rounded.lg}"
    padding: "13px 16px"
  icon-pill-button:
    backgroundColor: "{colors.obsidian-surface}"
    textColor: "{colors.silver-ink}"
    rounded: "{rounded.pill}"
    height: "28px"
    padding: "0 11px"
  command-capsule:
    backgroundColor: "{colors.obsidian-elevated}"
    textColor: "{colors.silver-ink}"
    rounded: "{rounded.pill}"
    padding: "8px 10px 8px 14px"
  radial-trigger-button:
    backgroundColor: "{colors.obsidian-surface}"
    textColor: "{colors.slate-secondary}"
    rounded: "{rounded.pill}"
    width: "34px"
    height: "34px"
  radial-node-button:
    backgroundColor: "{colors.obsidian-surface}"
    textColor: "{colors.silver-ink}"
    rounded: "{rounded.pill}"
    width: "52px"
    height: "52px"
---

# Design System: VICTOR Desktop HUD

## Overview

**Creative North Star: "The Precision Instrument"**

VICTOR's Desktop HUD is designed as a calm, hardware-grade ambient desktop companion built for continuous glanceability inside a single `100vh` viewport. Surfaces stay quiet and architectural—translucent graphite plates framed by hairline borders over a deep radial canvas—so the central 3D lattice orb, real-time host telemetry, and command capsule establish hierarchy without visual noise.

Dual theming (`OBSIDIAN` dark master and `PORCELAIN` derived light mode) operates strictly through CSS variable swapping on matching geometry, spacing, and typography metrics so switching themes produces zero layout shift. Every numeric readout, chart, and connection state reflects verified OS/bridge data, explicitly favoring honest unavailable states over synthetic placeholders.

The system firmly rejects neon cyber-clutter, decorative glowing outlines, rainbow gradients, cluttered chat timelines, and synthetic demo data.

**Key Characteristics:**
- Locked `100vh` three-column bento desktop architecture with zero vertical scrolling.
- Unified hairline-bordered translucent tile surfaces across both Obsidian and Porcelain themes.
- Signal Crimson (`signal-crimson`) reserved strictly for meaningful live states, confirmation gates, and active markers.
- Tabular numeric discipline across precision clocks, percentages, and hardware sparklines.

## Colors

The palette pairs near-achromatic architectural neutrals with three tightly scoped functional signals.

### Primary
- **Signal Crimson** (`#e11d48`): Reserved exclusively for meaningful active and high-signal states—live `SPEAKING` and `ERROR` orb pulses, analog seconds hand and media arc fill, active left-dock marker, active archive tab underline, low battery critical fill (`<= 15%` unplugged), error notice dots, Stop TTS alert, and destructive `Confirm Lock` action.

### Secondary
- **Telemetry Emerald** (`#10b981`): Indicates live WebSocket/network online connectivity and steady `IDLE` assistant readiness on status dots (`7px`).
- **Telemetry Amber** (`#f59e0b`): Functional sparkline stroke exclusively tracking live GPU utilization history in the unified 3-column telemetry tile.

### Neutral
- **Void Obsidian** (`#08090b`): Solid base behind the Obsidian master radial ambient canvas (`#14171f` center fading to `#08090b`).
- **Obsidian Surface** (`rgba(17, 19, 24, 0.88)`): Translucent graphite backdrop for all bento tiles, left dock, header pills, and status chips in Obsidian mode.
- **Obsidian Elevated** (`rgba(24, 27, 34, 0.96)`): Higher-opacity graphite surface for floating response drawers, archive drawers, the radial launcher ring, and the command capsule.
- **Obsidian Border** (`#1e222b`): Standard `1px` structural hairline separating cards, clock dividers, and telemetry columns in Obsidian mode.
- **Obsidian Border Strong** (`#2c3240`): Emphasized hairline for interactive focus/hover borders, floating drawers, and the command capsule.
- **Porcelain Mist** (`#f2f3f5`): Matte off-white canvas base for the derived Porcelain light theme (`#ffffff` center fading to `#f2f3f5`).
- **Porcelain Surface** (`rgba(255, 255, 255, 0.94)`): Clean white elevated tile surface in Porcelain mode, matching Obsidian radius and spacing identically.
- **Porcelain Border** (`#e2e5eb`): Subtle cool hairline stroke framing Porcelain tiles and column dividers (`1px`).
- **Silver Ink** (`#f3f4f6`): Primary foreground ink for Obsidian headlines, clock digits, active buttons, and orbital lattice particles.
- **Obsidian Ink** (`#16181d`): Primary foreground ink in Porcelain mode preserving high contrast against white tiles and light orbital backdrop.
- **Slate Secondary** (`#9ca3af`): Secondary copy, button rest states, and response drawer summaries.
- **Muted Graphite** (`#6b7280`): Uppercase section kickers, timestamps, offline dots, and inactive navigation icons.

### Named Rules
**The Signal Restraint Rule.** Signal Crimson (`signal-crimson`) must never appear as decorative borders, ambient neon bloom, or multi-card accents; it encodes live state, confirmation danger, or the single active selection indicator.
**The Zero-Shift Theme Rule.** Switching between `OBSIDIAN` and `PORCELAIN` swaps color custom properties only; borders, radii, paddings, and font metrics stay invariant so no element shifts by a pixel.

## Typography

**Display Font:** Inter (with Segoe UI, system-ui, -apple-system, sans-serif fallback)
**Body Font:** Inter (with Segoe UI, system-ui, -apple-system, sans-serif fallback)
**Label/Mono Font:** Cascadia Mono (with Consolas, SFMono-Regular, monospace fallback)

**Character:** Surgical UI sans-serif paired with crisp monospace numerals (`tabular-nums`) for live host readings, percentages, and an optional dot-matrix clock readout.

### Hierarchy
- **Display** (light `300`, `42px` desktop / `36px` compact height, line-height `1`, tight `-0.025em` tracking): Precision digital clock `HH:MM` inside the Dual Clock tile (`DOT` mode swaps font-family to monospace).
- **Headline** (semibold `600`, `18px`–`24px`, line-height `1.2`): Battery headline percentage and live weather temperature readout.
- **Title** (semibold `600`, `13px`–`15px`, tracked `0.2em` on the `VICTOR` wordmark): Top header brand title, media deck title, connectivity label, and telemetry values (`14px`).
- **Body** (regular `400`, `13px`, line-height `1.45`): Command capsule input placeholder/text and expandable response drawer output.
- **Label** (semibold `600`, `10px`–`11px`, tracking `0.08em`–`0.12em`, uppercase on kickers): Section headers (`tile-kicker`), telemetry column heads (`CPU`, `RAM`, `GPU`), header chips, and archive tabs.
- **Mono** (semibold `600`, `10px`–`12px`, `tabular-nums`): Top-bar `CPU · RAM · GPU` summary, clock micro-toggles (`12H`/`24H`, `STD`/`DOT`), battery ticks (`0 · 50 · 100`), tool chips, and volume readout.

### Named Rules
**The Tabular Lock Rule.** All updating telemetry percentages, clock digits, sparkline subtitles, and sequence numbers must use `font-variant-numeric: tabular-nums` so numbers never jitter horizontally on update ticks.

## Layout

Desktop HUD composition locks cleanly inside `100vh` (`max-height: 100vh`, `overflow: hidden` above `1080px` width) with a three-row outer shell (`48px` header bar, flexible `minmax(0, 1fr)` bento body, and auto-sized bottom archive strip) padded `10px 20px 8px 68px` to clear the fixed left-edge navigation dock.

Inside `.hud-main`, a centered three-column bento grid (`max-width: 1380px`, `16px` column gap, `10px` vertical stack gap) distributes density without dead voids:
- **Left Column (`minmax(290px, 1fr)`):** Dual Precision Clock stacked above a 2-up subgrid (`BatteryTile` + `ConnectivityTile`, `10px` gap) and `MediaTile` deck at bottom-left.
- **Center Column (`minmax(360px, 1.32fr)`):** Focal 3D Lattice `ParticleOrb` (`clamp(185px, 34vh, 276px)`) with live state pill above a `480px` max-width control stack containing `VolumeCapsule` and `CommandCapsule`.
- **Right Column (`minmax(300px, 1fr)`):** Stacked `NotificationsTile` (notice scroll list capped at `118px`), `WeatherTile`, unified 3-column `SystemTelemetryTile`, and `QuickActionsDock`.

**Responsive Adaptations:**
- **Compact laptop height (`max-height: 820px` and `min-width: 1081px`):** Tightens outer padding (`8px 18px 6px 66px`), vertical column gap (`8px`), tile padding (`10px 14px`), clock digits (`36px`), analog dial (`62px`), and notice list (`92px` max height) so `1366x768` viewports fit without clipping or scrollbars.
- **Narrow viewports (`max-width: 1080px`):** Releases the `100vh` lock (`height: auto`, `overflow-y: auto`) and stacks the bento grid into a single responsive column (`1fr`) with `220px` minimum orb stage height.
- **Rendering constraint:** Total simultaneous WebGL2 contexts remain `<= 4` (ParticleOrb uses lightweight 2D canvas projection by default).

## Elevation & Depth

Surfaces rely primarily on hairline tonal separation (`1px solid var(--border)`) and subtle `12px` frosted backdrop filtering over the radial ambient canvas, adding crisp directional shadows only to anchor cards above the void and lift transient floating overlays.

### Shadow Vocabulary
- **Tile Card Ambient** (`box-shadow: 0 12px 30px rgba(0, 0, 0, 0.42)` in Obsidian; `0 8px 24px rgba(17, 24, 39, 0.06)` in Porcelain): Grounds all primary bento tiles, the left dock, and the command capsule softly against the radial background.
- **Floating Overlay Lift** (`box-shadow: 0 18px 42px rgba(0, 0, 0, 0.65)` in Obsidian; `0 16px 36px rgba(17, 24, 39, 0.14)` in Porcelain): Separates transient layers—the response drawer, archive drawer, and circular radial launcher popover—cleanly above underlying bento tiles.

### Named Rules
**The Hairline-First Rule.** Do not stack multi-pixel colored drop shadows or outer glows around cards; rely on the `1px` hairline border (and border contrast shift on hover) for structural definition.

## Shapes

Form language alternates deliberately between architectural `18px` rounded-rectangle bento containers (`13px 16px` padding) and circular / pill-shaped (`999px`) controls and precision gauges.

- **Unified Tiles & Cards:** Consistent `18px` corner radius (`1px` hairline border) across all telemetry, clock, notifications, weather, media, and quick-action containers.
- **Interactive Controls & Capsules:** Full pill radius (`999px`) across top-header telemetry badges, theme/archive pills, quick-action pills, micro-toggles, volume slider tracks, and the `Ask VICTOR...` command capsule.
- **Left Dock Rail:** Top-right and bottom-right `20px` radii joined seamlessly to the viewport left edge via top and bottom `18px` concave inverted-radius SVG fillets.
- **Circular Instruments:** `56px` SVG progress ring on the media deck, `72px` analog clock dial, `34px` circular radial trigger, and a `210px` circular orbital ring arranging six `52px` app launcher nodes evenly at `60deg` intervals around a `48px` hub.
- **Brand Mark:** The faceted VICTOR V emblem (`ui/hud/public/victor-logo.svg`) renders strictly constrained at `24px × 24px` (`object-fit: contain`) in the top-left header without distortion or intrinsic `512px` expansion.

## Components

Every component pairs quiet monochrome resting geometry with clear interactive border contrast and explicit confirmation states.

### Buttons
- **Shape:** Full pill (`999px` radius) for text pills (`theme-toggle`, `quick-pill`), circular (`50%`) for transport, submit, and radial nodes.
- **Header Icon / Theme Pill:** `28px` height, `11px` horizontal padding (`0 8px` icon-only), Obsidian/Porcelain surface fill, `1px` border shifting to stronger border contrast on hover (`--surface-elevated`) and `signal-crimson` border when `active`.
- **Quick Action Pill:** `5px 10px` padding, subtle surface tint, `11px` semibold label; destructive lock confirmation renders `--accent-crimson` border and text (`Confirm Lock`) alongside a neutral `Cancel` pill.
- **Circular Media & Submit Controls:** `30px`–`34px` circular outline buttons (`50%` radius); disabled buttons drop to `0.45` opacity when offline.

### Chips
- **Style:** `999px` pill with `2px 8px` padding, `10px` font size, subtle muted fill, and `1px` border (`micro-toggle`, `notice-count-pill`, `tool-chip`).
- **State:** Tool chips turn `signal-crimson` on both border and text only when execution returns `ok === false`.

### Cards / Containers
- **Corner Style:** `18px` (`rounded.lg`) unified across `.tile` and `.bento-card`.
- **Background:** Theme `--surface-1` (`obsidian-surface` or `porcelain-surface`) with `12px` backdrop blur.
- **Shadow Strategy:** Tile Card Ambient shadow at rest; Floating Overlay Lift reserved strictly for `.response-drawer`, `.archive-drawer`, and `.radial-ring-popover`.
- **Border:** `1px solid var(--border)` outer frame plus `1px` internal hairline vertical dividers between digital/analog clock and CPU/RAM/GPU telemetry columns.
- **Internal Padding:** `13px 16px` standard, `11px 14px` compact tiles (`Battery`, `Connectivity`), `12px 10px` split telemetry columns.

### Inputs / Fields
- **Command Capsule:** Pill container (`999px`) on elevated surface (`--surface-elevated`) with `1px solid var(--border-strong)`, waveform SVG lead, `13px` transparent text input (`Ask VICTOR...`), optional `Stop (Esc)` crimson button during `SPEAKING`, and `30px` circular submit chevron.
- **City Configuration Input:** `8px` radius subtle inset field (`padding: 6px 10px`, `12px` font) shown only when configuring optional weather lookup.

### Navigation
- **Top Header Strip:** Compact `48px` bar aligning the `24px` locked logo SVG, `VICTOR` wordmark, `14px` vertical hairline divider, connection status pill (`7px` emerald/muted dot + label), live monochrome telemetry summary pill, theme switch (`OBSIDIAN`/`PORCELAIN`), and archive drawer toggle.
- **Left Floating Edge Dock:** Collapsed `38px` rail anchored vertically at viewport center-left with concave SVG fillets; smoothly expands horizontally on hover to `118px` revealing labels (`Home`, `Search`, `Media`, `System`, `Archive`, `Settings`) while marking the active item with a `4px × 14px` `signal-crimson` pill indicator.
- **Bottom Archive Strip:** Horizontal minimal tab bar (`History | Memory | Logs | Tasks`) anchored to the bottom center with a `2px` `signal-crimson` bottom border on the active tab opening an upward `240px` max-height contextual drawer.

### Signature Component: 3D Lattice Orb & Radial Launcher
- **Particle Orb:** Procedural ~650-point latitude/longitude 3D lattice sphere (`276px` logical canvas scaled responsively via `clamp(185px, 34vh, 276px)`), using `silver-ink` / `obsidian-ink` dots plus a restrained right-hemisphere `signal-crimson` cluster (`x > 0.36`, `|y| < 0.56`). Motion speed, tilt, and radial breathing respond smoothly to live assistant state (`IDLE`, `LISTENING`, `THINKING`, `SPEAKING`, `ERROR`, `OFFLINE`) and pause rotation immediately under `prefers-reduced-motion`.
- **Circular Radial Launcher:** Anchored above a 9-dot circular trigger; displays 6 allowlisted app nodes (`Chrome`, `VS Code`, `Notepad`, `Calculator`, `Explorer`, `Terminal`) radially around an `APPS` center hub and dismisses automatically on selection, outside click, or `Escape`.

## Do's and Don'ts

### Do:
- **Do** enforce `tile` and `bento-card` visual parity (`18px` radius, `1px` border, unified `--surface-1` backdrop) across every panel on the bento grid.
- **Do** preserve `100vh` desktop lock above `1080px` width and test compact `768px` laptop heights so no vertical scrollbars appear.
- **Do** require explicit UI + backend confirmation (`confirmed: true`) before triggering workstation lock or future power controls.
- **Do** render honest `Unavailable` or `Unconfigured` states whenever GPU, battery, weather, or persistent memory telemetry is absent.
- **Do** respect `prefers-reduced-motion` across all CSS transitions (`0.01ms`) and freeze orb rotation while keeping clear status indicators.

### Don't:
- **Don't** add neon glows, multi-color gradients, or pulsing crimson halos around cards—keep Signal Crimson under restrained live-state discipline.
- **Don't** alter, replace, or render `ui/hud/public/victor-logo.svg` larger than `24px × 24px` in the header bar.
- **Don't** introduce layout shift when toggling between `OBSIDIAN` and `PORCELAIN` themes.
- **Don't** expand WebGL2 usage past `<= 4` total HUD contexts or add heavy UI icon/charting npm libraries when inline SVGs suffice.
- **Don't** populate Weather, Memory, or GPU tiles with fabricated sample data when real sensors or bridges are offline.
