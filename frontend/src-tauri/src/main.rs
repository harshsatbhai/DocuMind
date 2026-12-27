// DocuMind desktop shell.
//
// On start it launches the bundled Python backend (the "sidecar") with the app-data folder, waits
// for the backend's {"event":"ready","port":..,"token":..} line, and hands port + token to the UI
// through the `backend_info` command. When the app quits, the backend is stopped.
//
// Updates: the updater plugin checks the newest GitHub Release (latest.json) and installs it; the UI
// calls `stop_backend` first, so on Windows the installer can replace the engine file.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::Mutex;
use std::time::Duration;

use serde_json::Value;
use tauri::{Manager, RunEvent};
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

#[derive(Default)]
struct Backend {
    info: Mutex<Option<Value>>,
    error: Mutex<Option<String>>,
    child: Mutex<Option<CommandChild>>,
    /// Last lines the backend wrote to stderr, shown with the error if it stops.
    log: Mutex<Vec<String>>,
}

/// Port and token of the local backend. Waits up to 90 s, because the first start of a
/// single-file backend unpacks itself, which can take a while on slower machines.
/// Opens a web page in the user's default browser. Only a few known sites are allowed, so the
/// page inside the app can't be used to open arbitrary links or programs.
#[tauri::command]
fn open_link(url: String) -> Result<(), String> {
    const ALLOWED: [&str; 5] = [
        "https://build.nvidia.com",
        "https://ollama.com",
        "https://documind-desktop.onrender.com",
        "https://github.com/harshsatbhai/DocuMind/issues", // "Report a problem"
        "https://forms.gle/YP5ZdeRf3WjQjMK27",              // "Send feedback" (anonymous Google Form)
    ];
    let ok = ALLOWED.iter().any(|site| {
        url == *site || url.starts_with(&format!("{site}/")) || url.starts_with(&format!("{site}?"))
    });
    // The URL is passed to the opener as one argument, never through a shell; quotes and spaces
    // can't appear in it because the page percent-encodes everything it adds.
    if !ok || url.chars().any(|c| c.is_whitespace() || c == '"' || c == '\'' || c == '`') {
        return Err("This link can't be opened from DocuMind.".into());
    }
    #[cfg(target_os = "macos")]
    let result = std::process::Command::new("open").arg(&url).spawn();
    #[cfg(target_os = "windows")]
    let result = std::process::Command::new("rundll32").args(["url.dll,FileProtocolHandler", &url]).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let result = std::process::Command::new("xdg-open").arg(&url).spawn();
    result.map(|_| ()).map_err(|e| e.to_string())
}

/// Stops the engine before an update is installed. The engine exits when its pipe closes; the short
/// wait lets it finish so its files aren't in use while the installer replaces them.
#[tauri::command]
async fn stop_backend(state: tauri::State<'_, Backend>) -> Result<(), String> {
    let child = state.child.lock().unwrap().take();
    if let Some(mut child) = child {
        let _ = child.write(b"q");   // quit by itself first: frees the models it kept loaded
        tokio::time::sleep(Duration::from_millis(600)).await;
        let _ = child.kill();
        tokio::time::sleep(Duration::from_millis(900)).await;
    }
    Ok(())
}

/// Settings > Uninstall DocuMind, last step (the engine has already removed the chosen models and
/// DocuMind's data). Stops the engine, deletes DocuMind's folders and removes the app:
/// Mac: moves DocuMind.app to the Trash. Windows: runs DocuMind's uninstaller silently.
/// Linux: deletes the AppImage; a .deb or .rpm install needs a password, so it returns the command.
/// Returns "removed" (the app then quits) or "manual:<command>".
#[tauri::command]
async fn uninstall_app(app: tauri::AppHandle, state: tauri::State<'_, Backend>) -> Result<String, String> {
    let child = state.child.lock().unwrap().take();
    if let Some(child) = child {
        let _ = child.kill();
        tokio::time::sleep(Duration::from_millis(1500)).await;
    }
    let paths = app.path();
    let mut folders: Vec<std::path::PathBuf> = [paths.app_data_dir(), paths.app_local_data_dir(), paths.app_cache_dir(),
                                                 paths.app_config_dir(), paths.app_log_dir()]
        .into_iter().filter_map(|p| p.ok()).collect();
    #[cfg(target_os = "macos")]
    if let Ok(home) = std::env::var("HOME") {
        let id = &app.config().identifier;
        let home = std::path::PathBuf::from(home);
        folders.push(home.join("Library/WebKit").join(id));
        folders.push(home.join("Library/Saved Application State").join(format!("{id}.savedState")));
    }
    folders.sort();
    folders.dedup();
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let quit_soon = |app: tauri::AppHandle, ms: u64| {
        tauri::async_runtime::spawn(async move {
            tokio::time::sleep(Duration::from_millis(ms)).await;
            app.exit(0);
        });
    };

    #[cfg(target_os = "macos")]
    {
        for f in &folders { let _ = std::fs::remove_dir_all(f); }
        let bundle = exe.ancestors().find(|p| p.extension().map_or(false, |e| e == "app")).map(|p| p.to_path_buf());
        if let Some(bundle) = bundle {
            trash::delete(&bundle).map_err(|e| format!("Couldn't move DocuMind to the Trash: {e}"))?;
        }
        quit_soon(app, 2500);
        return Ok("removed".into());
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_NO_WINDOW: u32 = 0x00000008 | 0x08000000;
        // The window's own browser data is in use until DocuMind closes, so a small helper waits
        // a few seconds, then deletes the folders and runs the uninstaller.
        let mut script = String::from("ping -n 5 127.0.0.1 >nul");
        for f in &folders { script.push_str(&format!(" & rmdir /s /q \"{}\"", f.display())); }
        let uninstaller = exe.parent().map(|d| d.join("uninstall.exe"));
        let manual = match &uninstaller {
            Some(u) if u.exists() => { script.push_str(&format!(" & \"{}\" /S", u.display())); None }
            _ => Some("manual:Open Settings, then Apps, then Installed apps, find DocuMind and choose Uninstall."),
        };
        // raw_arg: cmd.exe needs the quotes exactly as written (Rust's own quoting would break them)
        std::process::Command::new("cmd").arg("/C").raw_arg(format!("\"{script}\""))
            .creation_flags(DETACHED_NO_WINDOW).spawn().map_err(|e| e.to_string())?;
        if let Some(m) = manual {
            let _ = std::process::Command::new("cmd").args(["/C", "start", "ms-settings:appsfeatures"])
                .creation_flags(DETACHED_NO_WINDOW).spawn();
            quit_soon(app, 8000);   // DocuMind must be closed for Windows to uninstall it
            return Ok(m.into());
        }
        quit_soon(app, 2500);
        return Ok("removed".into());
    }

    #[cfg(target_os = "linux")]
    {
        for f in &folders { let _ = std::fs::remove_dir_all(f); }
        if let Ok(appimage) = std::env::var("APPIMAGE") {
            std::fs::remove_file(&appimage).map_err(|e| format!("Couldn't delete {appimage}: {e}"))?;
            quit_soon(app, 2500);
            return Ok("removed".into());
        }
        let cmd = if std::path::Path::new("/usr/bin/dpkg").exists() { "sudo apt remove docu-mind" } else { "sudo dnf remove docu-mind" };
        let _ = exe;
        return Ok(format!("manual:{cmd}"));
    }

    #[allow(unreachable_code)]
    Ok("removed".into())
}

#[tauri::command]
fn quit_app(app: tauri::AppHandle) {
    app.exit(0);
}

#[tauri::command]
async fn backend_info(state: tauri::State<'_, Backend>) -> Result<Value, String> {
    for _ in 0..900 {
        if let Some(info) = state.info.lock().unwrap().clone() {
            return Ok(info);
        }
        if let Some(err) = state.error.lock().unwrap().clone() {
            return Err(err);
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Err("DocuMind's engine did not start within 90 seconds.".into())
}

/// Identity of this copy of DocuMind: the app file's number on disk, size and time. Every downloaded
/// or reinstalled copy is a new file, so it gets a new identity, and the engine then starts with no
/// previous data. (In-app updates also make a new file; the app marks them first, so data is kept.)
/// The path isn't part of it, so moving the app (or macOS running it from a temporary place) doesn't count.
fn install_id() -> String {
    let Ok(exe) = std::env::current_exe() else { return String::new() };
    #[cfg(target_os = "linux")]
    let target = std::env::var_os("APPIMAGE").map(std::path::PathBuf::from).unwrap_or(exe);
    #[cfg(not(target_os = "linux"))]
    let target = exe;
    let Ok(meta) = std::fs::metadata(&target) else { return String::new() };
    let modified = meta.modified().ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos()).unwrap_or(0);
    #[cfg(unix)]
    let file_number = { use std::os::unix::fs::MetadataExt; meta.ino() as u128 };
    #[cfg(windows)]
    let file_number = { use std::os::windows::fs::MetadataExt; meta.creation_time() as u128 };
    format!("{file_number}-{}-{modified}", meta.len())
}

fn start_backend(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    let data_dir = app.path().app_data_dir()?;
    std::fs::create_dir_all(&data_dir)?;

    let (mut rx, child) = app
        .shell()
        .sidecar("documind-backend")?
        .args(["--data-dir".to_string(), data_dir.to_string_lossy().to_string(),
               "--install-id".to_string(), install_id()])
        .spawn()?;
    *app.state::<Backend>().child.lock().unwrap() = Some(child);

    let handle = app.handle().clone();
    tauri::async_runtime::spawn(async move {
        while let Some(event) = rx.recv().await {
            match event {
                CommandEvent::Stdout(line) => {
                    let text = String::from_utf8_lossy(&line);
                    match serde_json::from_str::<Value>(text.trim()) {
                        Ok(v) if v.get("event").and_then(|e| e.as_str()) == Some("ready") => {
                            *handle.state::<Backend>().info.lock().unwrap() = Some(v);
                        }
                        _ => println!("[backend] {}", text.trim_end()),
                    }
                }
                CommandEvent::Stderr(line) => {
                    let text = String::from_utf8_lossy(&line).trim_end().to_string();
                    eprintln!("[backend] {}", text);
                    let state = handle.state::<Backend>();
                    let mut log = state.log.lock().unwrap();
                    log.push(text);
                    if log.len() > 12 {
                        log.remove(0);
                    }
                }
                CommandEvent::Error(err) => {
                    *handle.state::<Backend>().error.lock().unwrap() = Some(err);
                }
                CommandEvent::Terminated(payload) => {
                    let state = handle.state::<Backend>();
                    let log = state.log.lock().unwrap().join("\n");
                    let mut msg = match payload.code {
                        Some(code) => format!("DocuMind's engine stopped (exit code {code})."),
                        None => "DocuMind's engine stopped.".to_string(),
                    };
                    if !log.trim().is_empty() {
                        msg.push_str("\n\nDetails:\n");
                        msg.push_str(log.trim());
                    }
                    *state.error.lock().unwrap() = Some(msg);
                }
                _ => {}
            }
        }
    });
    Ok(())
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .manage(Backend::default())
        .invoke_handler(tauri::generate_handler![backend_info, open_link, stop_backend, uninstall_app, quit_app])
        .setup(|app| {
            if let Err(err) = start_backend(app) {
                *app.state::<Backend>().error.lock().unwrap() =
                    Some(format!("Could not start DocuMind's engine: {err}"));
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building DocuMind")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                if let Some(mut child) = app.state::<Backend>().child.lock().unwrap().take() {
                    // Ask the engine to quit by itself first, so it can free the AI models it
                    // kept loaded in Ollama; then make sure it's gone.
                    if child.write(b"q").is_ok() {
                        std::thread::sleep(Duration::from_millis(600));
                    }
                    let _ = child.kill();
                }
            }
        });
}
