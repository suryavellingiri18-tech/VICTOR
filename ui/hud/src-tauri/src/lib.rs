use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::image::Image;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, RunEvent, State, WebviewWindow};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const TRAY_ID: &str = "victor-tray";
const DEFAULT_WS_PORT: u16 = 8765;

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CancelHitRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WsBootstrap {
    pub ws_port: u16,
    pub ws_token: String,
    pub cloud_only: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ActivityPayload {
    state: String,
    reason: String,
}

struct SharedState {
    ws_port: u16,
    /// Ephemeral 32-byte random hex token held strictly in memory (never written to disk/stdout).
    ws_token: String,
    cloud_only: bool,
    standby: AtomicBool,
    strip_visible: AtomicBool,
    strip_watcher_active: Arc<AtomicBool>,
    cancel_rect: Mutex<Option<CancelHitRect>>,
    child: Mutex<Option<Child>>,
}

impl SharedState {
    fn kill_child(&self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut proc) = guard.take() {
                let _ = proc.kill();
                let _ = proc.wait();
            }
        }
    }
}

fn generate_ephemeral_ws_token() -> String {
    let mut bytes = [0u8; 32];
    getrandom::getrandom(&mut bytes).expect("OS CSPRNG unavailable for VICTOR_WS_TOKEN");
    let mut hex = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{:02x}", b);
    }
    hex
}

fn build_tray_rgba(active_crimson: bool) -> Image<'static> {
    let size: u32 = 32;
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let bg = if active_crimson { [11, 13, 18, 255] } else { [24, 27, 34, 240] };
    let fg = if active_crimson { [255, 42, 42, 255] } else { [134, 142, 154, 235] };

    for y in 0..size {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            let border = x <= 1 || x >= size - 2 || y <= 1 || y >= size - 2;
            let fx = x as f32 / size as f32;
            let fy = y as f32 / size as f32;
            let in_v = fy >= 0.25
                && fy <= 0.78
                && ((fx - 0.5).abs() - (0.78 - fy) * 0.45).abs() < 0.085;

            let pixel = if border || in_v { fg } else { bg };
            rgba[idx..idx + 4].copy_from_slice(&pixel);
        }
    }
    Image::new_owned(rgba, size, size)
}

fn update_tray_visuals(app: &AppHandle, standby: bool) {
    if let Some(tray) = app.tray_by_id(TRAY_ID) {
        let _ = tray.set_icon(Some(build_tray_rgba(!standby)));
        let tip = if standby {
            "VICTOR — Standby (~0% GPU) | Ctrl+Space to summon"
        } else {
            "VICTOR — Active | Ctrl+Space to toggle"
        };
        let _ = tray.set_tooltip(Some(tip));
    }
}

fn locate_python_and_workdir(app: &AppHandle) -> (Option<PathBuf>, Option<PathBuf>) {
    if let Ok(explicit) = std::env::var("VICTOR_PYTHON_EXE") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            let repo = p
                .parent()
                .and_then(|d| d.parent())
                .and_then(|d| d.parent())
                .map(PathBuf::from);
            return (Some(p), repo);
        }
    }

    let mut search_roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(PathBuf::from);
        for _ in 0..6 {
            if let Some(dir) = cur {
                search_roots.push(dir.clone());
                cur = dir.parent().map(PathBuf::from);
            }
        }
    }
    if let Ok(res_dir) = app.path().resource_dir() {
        search_roots.push(res_dir);
    }

    for root in search_roots {
        let venv_py = root.join(".venv").join("Scripts").join("python.exe");
        if venv_py.is_file() && root.join("core").join("main.py").is_file() {
            return (Some(venv_py), Some(root));
        }
    }

    // Fallback to python.exe on PATH if core/main.py exists beside resource dir.
    if let Ok(path_var) = std::env::var("PATH") {
        for entry in std::env::split_paths(&path_var) {
            let candidate = entry.join("python.exe");
            if candidate.is_file() {
                return (Some(candidate), None);
            }
        }
    }
    (None, None)
}

fn spawn_python_sidecar(app: &AppHandle, state: &SharedState) {
    if std::env::var("VICTOR_DISABLE_SIDECAR").ok().as_deref() == Some("1") {
        return;
    }
    let (Some(py_exe), maybe_workdir) = locate_python_and_workdir(app) else {
        return;
    };

    let mut cmd = Command::new(&py_exe);
    cmd.args([
        "-m",
        "core.main",
        "--hud",
        "--ws-port",
        &state.ws_port.to_string(),
    ]);
    if state.cloud_only {
        cmd.arg("--cloud-only");
    }
    if let Some(wd) = maybe_workdir {
        cmd.current_dir(wd);
    }
    // Pass ephemeral WS token via child process environment ONLY (never CLI args, logs, or files).
    cmd.env("VICTOR_WS_TOKEN", &state.ws_token);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::null());
    cmd.stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    if let Ok(child) = cmd.spawn() {
        if let Ok(mut guard) = state.child.lock() {
            *guard = Some(child);
        }
    }
}

fn position_activity_strip(strip: &WebviewWindow) {
    if let Ok(Some(monitor)) = strip.primary_monitor() {
        let m_pos = monitor.position();
        let m_size = monitor.size();
        let w_size = strip
            .outer_size()
            .unwrap_or(tauri::PhysicalSize { width: 320, height: 58 });
        let margin = 18i32;
        let x = m_pos.x + m_size.width as i32 - w_size.width as i32 - margin;
        let y = m_pos.y + margin;
        let _ = strip.set_position(PhysicalPosition::new(x, y));
    }
}

fn apply_standby_state(app: &AppHandle, standby: bool, focus_prompt: bool) {
    let state = app.state::<SharedState>();
    state.standby.store(standby, Ordering::SeqCst);
    update_tray_visuals(app, standby);

    if let Some(main_win) = app.get_webview_window("main") {
        if standby {
            let _ = main_win.hide();
        } else {
            let _ = main_win.show();
            let _ = main_win.unminimize();
            let _ = main_win.set_focus();
            if focus_prompt {
                let _ = app.emit_to("main", "victor://focus-prompt", ());
            }
        }
        let _ = app.emit_to("main", "victor://standby-changed", standby);
    }

    if !standby {
        hide_activity_strip(app);
    }
}

fn hide_activity_strip(app: &AppHandle) {
    let state = app.state::<SharedState>();
    state.strip_visible.store(false, Ordering::SeqCst);
    state.strip_watcher_active.store(false, Ordering::SeqCst);
    if let Some(strip) = app.get_webview_window("activity-strip") {
        let _ = strip.set_ignore_cursor_events(true);
        let _ = strip.hide();
    }
}

fn ensure_strip_cursor_watcher(app: &AppHandle) {
    let state = app.state::<SharedState>();
    if state
        .strip_watcher_active
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }

    let app_handle = app.clone();
    std::thread::spawn(move || {
        let mut last_ignore = true;
        loop {
            let state_ref = app_handle.state::<SharedState>();
            if !state_ref.strip_watcher_active.load(Ordering::SeqCst)
                || !state_ref.strip_visible.load(Ordering::SeqCst)
            {
                state_ref.strip_watcher_active.store(false, Ordering::SeqCst);
                break;
            }

            if let Some(strip) = app_handle.get_webview_window("activity-strip") {
                let rect_opt = state_ref.cancel_rect.lock().ok().and_then(|g| *g);
                let mut inside_cancel = false;
                if let (Some(rect), Ok(cursor), Ok(win_pos), Ok(scale)) = (
                    rect_opt,
                    app_handle.cursor_position(),
                    strip.outer_position(),
                    strip.scale_factor(),
                ) {
                    let left = win_pos.x as f64 + rect.x * scale;
                    let top = win_pos.y as f64 + rect.y * scale;
                    let right = left + rect.width * scale;
                    let bottom = top + rect.height * scale;
                    inside_cancel = cursor.x >= left
                        && cursor.x <= right
                        && cursor.y >= top
                        && cursor.y <= bottom;
                }

                let next_ignore = !inside_cancel;
                if next_ignore != last_ignore {
                    if strip.set_ignore_cursor_events(next_ignore).is_ok() {
                        last_ignore = next_ignore;
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(40));
        }

        if let Some(strip) = app_handle.get_webview_window("activity-strip") {
            let _ = strip.set_ignore_cursor_events(true);
        }
    });
}

#[tauri::command]
fn get_ws_bootstrap(window: WebviewWindow, state: State<'_, SharedState>) -> Result<WsBootstrap, String> {
    if !matches!(window.label(), "main" | "activity-strip") {
        return Err("Unauthorized window for WS bootstrap".to_string());
    }
    Ok(WsBootstrap {
        ws_port: state.ws_port,
        ws_token: state.ws_token.clone(),
        cloud_only: state.cloud_only,
    })
}

#[tauri::command]
fn set_standby_mode(app: AppHandle, standby: bool, focus_prompt: Option<bool>) {
    apply_standby_state(&app, standby, focus_prompt.unwrap_or(false));
}

#[tauri::command]
fn sync_activity_strip(app: AppHandle, state: String, reason: String, standby: bool) {
    let upper = state.trim().to_uppercase();
    let active_work = matches!(upper.as_str(), "LISTENING" | "THINKING" | "SPEAKING");
    let shared = app.state::<SharedState>();

    if !(standby && active_work) {
        hide_activity_strip(&app);
        return;
    }

    if let Some(strip) = app.get_webview_window("activity-strip") {
        let was_visible = shared.strip_visible.swap(true, Ordering::SeqCst);
        if !was_visible {
            position_activity_strip(&strip);
            let _ = strip.set_ignore_cursor_events(true);
            let _ = strip.show();
        }
        let _ = app.emit_to(
            "activity-strip",
            "victor://activity-update",
            ActivityPayload {
                state: upper,
                reason,
            },
        );
        ensure_strip_cursor_watcher(&app);
    }
}

#[tauri::command]
fn set_activity_strip_cancel_rect(
    window: WebviewWindow,
    state: State<'_, SharedState>,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
) -> Result<(), String> {
    if window.label() != "activity-strip" {
        return Err("Only activity-strip may set cancel hit rect".to_string());
    }
    if let Ok(mut guard) = state.cancel_rect.lock() {
        *guard = Some(CancelHitRect { x, y, width, height });
    }
    Ok(())
}

#[tauri::command]
fn trigger_activity_cancel(app: AppHandle) {
    let _ = app.emit_to("main", "victor://activity-cancel", ());
}

pub fn run() {
    let ws_port = std::env::var("VICTOR_HUD_PORT")
        .ok()
        .and_then(|s| s.trim().parse::<u16>().ok())
        .filter(|&p| p > 0)
        .unwrap_or(DEFAULT_WS_PORT);
    let cloud_only = std::env::args().any(|a| a == "--cloud-only")
        || std::env::var("VICTOR_CLOUD_ONLY").ok().as_deref() == Some("1");
    let ws_token = generate_ephemeral_ws_token();

    let shared = SharedState {
        ws_port,
        ws_token,
        cloud_only,
        standby: AtomicBool::new(false),
        strip_visible: AtomicBool::new(false),
        strip_watcher_active: Arc::new(AtomicBool::new(false)),
        cancel_rect: Mutex::new(None),
        child: Mutex::new(None),
    };

    let summon_shortcut = Shortcut::new(Some(Modifiers::CONTROL), Code::Space);

    let app = tauri::Builder::default()
        .manage(shared)
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(move |app, shortcut, event| {
                    if shortcut == &summon_shortcut && event.state() == ShortcutState::Pressed {
                        let st = app.state::<SharedState>();
                        let is_standby = st.standby.load(Ordering::SeqCst);
                        let main_visible = app
                            .get_webview_window("main")
                            .and_then(|w| w.is_visible().ok())
                            .unwrap_or(false);
                        if is_standby || !main_visible {
                            apply_standby_state(app, false, true);
                        } else {
                            apply_standby_state(app, true, false);
                        }
                    }
                })
                .build(),
        )
        .setup(|app| {
            let handle = app.handle();
            let state = handle.state::<SharedState>();
            spawn_python_sidecar(handle, &state);

            let toggle_item = MenuItem::with_id(handle, "toggle_hud", "Show / Hide HUD", true, None::<&str>)?;
            let standby_item = MenuItem::with_id(handle, "standby_mode", "Standby Mode", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(handle, "quit", "Quit VICTOR", true, None::<&str>)?;
            let tray_menu = Menu::with_items(handle, &[&toggle_item, &standby_item, &quit_item])?;

            TrayIconBuilder::with_id(TRAY_ID)
                .icon(build_tray_rgba(true))
                .tooltip("VICTOR — Active | Ctrl+Space to toggle")
                .menu(&tray_menu)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "toggle_hud" => {
                        let st = app.state::<SharedState>();
                        let next_standby = !st.standby.load(Ordering::SeqCst);
                        apply_standby_state(app, next_standby, !next_standby);
                    }
                    "standby_mode" => {
                        apply_standby_state(app, true, false);
                    }
                    "quit" => {
                        app.state::<SharedState>().kill_child();
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        let app = tray.app_handle();
                        let st = app.state::<SharedState>();
                        let next_standby = !st.standby.load(Ordering::SeqCst);
                        apply_standby_state(app, next_standby, !next_standby);
                    }
                })
                .build(handle)?;

            let shortcut = Shortcut::new(Some(Modifiers::CONTROL), Code::Space);
            let _ = handle.global_shortcut().register(shortcut);

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_ws_bootstrap,
            set_standby_mode,
            sync_activity_strip,
            set_activity_strip_cancel_rect,
            trigger_activity_cancel,
        ])
        .build(tauri::generate_context!())
        .expect("Failed to build VICTOR Tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::ExitRequested { .. } | RunEvent::Exit = event {
            app_handle.state::<SharedState>().kill_child();
        }
    });
}
