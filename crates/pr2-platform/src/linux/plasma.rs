use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use std::fs;
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use zbus::blocking::Connection;

pub const PLUGIN_ID: &str = "io.github.laplamgor.pr2";
const PLASMA_SERVICE: &str = "org.kde.plasmashell";
const PLASMA_PATH: &str = "/PlasmaShell";
const PLASMA_IFACE: &str = "org.kde.PlasmaShell";
const KWIN_SERVICE: &str = "org.kde.KWin";
const SCRIPTING_PATH: &str = "/Scripting";
const SCRIPTING_IFACE: &str = "org.kde.kwin.Scripting";
const REPORT_PATH: &str = "/org/pr2/Desktop";

const METADATA_JSON: &str = include_str!("../../assets/plasma-wallpaper/metadata.json");
const MAIN_XML: &str = include_str!("../../assets/plasma-wallpaper/main.xml");
const MAIN_QML: &str = include_str!("../../assets/plasma-wallpaper/main.qml");

#[derive(Debug, Clone, Copy, Default)]
pub struct KwinReport {
    pub cursor_nx: f32,
    pub cursor_ny: f32,
    pub fullscreen: bool,
    pub at: Option<Instant>,
}

#[derive(Debug, Deserialize)]
struct ReportWire {
    nx: f32,
    ny: f32,
    fullscreen: bool,
}

struct ReportObject {
    state: Arc<Mutex<KwinReport>>,
}

#[zbus::interface(name = "org.pr2.Desktop1")]
impl ReportObject {
    fn report(&self, payload: &str) {
        if let Ok(wire) = serde_json::from_str::<ReportWire>(payload) {
            if let Ok(mut state) = self.state.lock() {
                state.cursor_nx = wire.nx.clamp(-1.0, 1.0);
                state.cursor_ny = wire.ny.clamp(-1.0, 1.0);
                state.fullscreen = wire.fullscreen;
                state.at = Some(Instant::now());
            }
        }
    }
}

pub struct PlasmaSession {
    dbus: Connection,
    report: Arc<Mutex<KwinReport>>,
    token: String,
    script_plugin: String,
    script_path: PathBuf,
    script_loaded: bool,
    wallpaper_switched: bool,
    power_conn: Option<Connection>,
    power_cache: std::cell::RefCell<Option<(Instant, crate::PowerState)>>,
}

impl PlasmaSession {
    pub fn begin(output_name: &str) -> Result<Self> {
        install_wallpaper_package()?;

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let token = format!("{}-{stamp}", std::process::id());
        let script_plugin = format!("pr2-wallpaper-{}-{stamp}", std::process::id());

        let report = Arc::new(Mutex::new(KwinReport::default()));
        let dbus = zbus::blocking::connection::Builder::session()
            .context("Failed to open session D-Bus for KDE Plasma integration")?
            .method_timeout(Duration::from_secs(10))
            .serve_at(
                REPORT_PATH,
                ReportObject {
                    state: Arc::clone(&report),
                },
            )
            .context("Failed to register pr2 KWin report D-Bus object")?
            .build()
            .context("Failed to connect to the session bus")?;

        let power_conn = zbus::blocking::connection::Builder::session()
            .ok()
            .and_then(|b| b.method_timeout(Duration::from_millis(300)).build().ok());

        let mut session = Self {
            dbus,
            report,
            token: token.clone(),
            script_plugin,
            script_path: script_dir().join(format!("{token}.js")),
            script_loaded: false,
            wallpaper_switched: false,
            power_conn,
            power_cache: std::cell::RefCell::new(None),
        };

        session.ensure_plasma_running()?;
        // Remove orphaned script files from a previously killed daemon.
        cleanup_stale_scripts();
        // Recover desktops left transparent by an interrupted earlier run.
        session.restore_desktops()?;
        session.switch_desktops()?;

        let script = build_kwin_script(
            session
                .dbus
                .unique_name()
                .map(|n| n.to_string())
                .unwrap_or_default()
                .as_str(),
            &session.script_plugin,
            output_name,
        );
        write_private_file(&session.script_path, &script)?;
        session.load_kwin_script()?;

        Ok(session)
    }

    pub fn report_state(&self) -> KwinReport {
        self.report.lock().map(|s| *s).unwrap_or_default()
    }

    pub fn is_script_alive(&self) -> bool {
        self.report
            .lock()
            .ok()
            .and_then(|s| s.at)
            .is_some_and(|at| at.elapsed() < Duration::from_secs(5))
    }

    pub fn query_power_state(&self) -> crate::PowerState {
        let report = self.report_state();
        if report
            .at
            .is_some_and(|t| t.elapsed() < Duration::from_secs(5))
            && report.fullscreen
        {
            return crate::PowerState::FullscreenApp;
        }

        if let Some((at, state)) = *self.power_cache.borrow() {
            if at.elapsed() < Duration::from_secs(5) {
                return state;
            }
        }
        let state = self
            .query_powerdevil_state()
            .unwrap_or(crate::PowerState::Active);
        *self.power_cache.borrow_mut() = Some((Instant::now(), state));
        state
    }

    fn query_powerdevil_state(&self) -> Option<crate::PowerState> {
        let conn = self.power_conn.as_ref()?;
        let call_bool = |method: &str| -> Option<bool> {
            let reply = conn
                .call_method(
                    Some("org.kde.Solid.PowerManagement"),
                    "/org/kde/Solid/PowerManagement",
                    Some("org.kde.Solid.PowerManagement"),
                    method,
                    &(),
                )
                .ok()?;
            reply.body().deserialize::<bool>().ok()
        };
        if call_bool("isLidPresent") == Some(true) && call_bool("isLidClosed") == Some(true) {
            return Some(crate::PowerState::Sleeping);
        }
        let reply = conn
            .call_method(
                Some("org.kde.Solid.PowerManagement"),
                "/org/kde/Solid/PowerManagement",
                Some("org.kde.Solid.PowerManagement"),
                "currentProfile",
                &(),
            )
            .ok()?;
        let profile = reply.body().deserialize::<String>().ok()?;
        if profile.to_ascii_lowercase().contains("lowbattery") {
            Some(crate::PowerState::LowPower)
        } else {
            None
        }
    }

    pub fn deactivate(&mut self) {
        self.unload_kwin_script();
        if self.wallpaper_switched {
            match self.restore_desktops() {
                Ok(()) => self.wallpaper_switched = false,
                Err(err) => log::warn!("Failed to restore Plasma wallpaper on shutdown: {err:#}"),
            }
        }
        let _ = fs::remove_file(&self.script_path);
    }

    pub fn restore_wallpapers_now() -> Result<String> {
        let conn =
            zbus::blocking::Connection::session().context("Failed to connect to session D-Bus")?;
        ensure_plasma_on_connection(&conn)?;
        cleanup_stale_scripts();
        restore_desktops_on(&conn)
    }

    fn ensure_plasma_running(&self) -> Result<()> {
        ensure_plasma_on_connection(&self.dbus)
    }

    fn evaluate_script(&self, script: &str) -> Result<String> {
        evaluate_script_on(&self.dbus, script)
    }

    fn switch_desktops(&mut self) -> Result<()> {
        let script = ENABLE_SCRIPT
            .replace("__PLUGIN__", &json_quote(PLUGIN_ID))
            .replace("__TOKEN__", &json_quote(&self.token));
        self.evaluate_script(&script)
            .context("Plasma refused wallpaper switch")?;

        let confirm_script = CONFIRM_SCRIPT
            .replace("__PLUGIN__", &json_quote(PLUGIN_ID))
            .replace("__TOKEN__", &json_quote(&self.token));
        let deadline = Instant::now() + Duration::from_secs(12);
        let mut last_status = String::new();
        while Instant::now() < deadline {
            if let Ok(answer) = self.evaluate_script(&confirm_script) {
                last_status = answer.clone();
                if let Ok(status) = serde_json::from_str::<ConfirmStatus>(&answer) {
                    if status.total > 0 && status.shown == status.total {
                        self.wallpaper_switched = true;
                        return Ok(());
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(150));
        }

        let _ = self.restore_desktops();
        bail!(
            "Plasma did not load the pr2 transparent wallpaper type (last status: {last_status}). \
             Your previous wallpaper was restored."
        )
    }

    fn restore_desktops(&self) -> Result<()> {
        restore_desktops_on(&self.dbus).map(|_| ())
    }

    fn load_kwin_script(&mut self) -> Result<()> {
        let path = self
            .script_path
            .to_str()
            .context("KWin script path is not valid UTF-8")?;
        let reply = self
            .dbus
            .call_method(
                Some(KWIN_SERVICE),
                SCRIPTING_PATH,
                Some(SCRIPTING_IFACE),
                "loadScript",
                &(path, &self.script_plugin),
            )
            .context("Failed to call KWin loadScript")?;
        let id: i32 = reply
            .body()
            .deserialize()
            .context("Unexpected reply from KWin loadScript")?;
        if id < 0 {
            bail!("KWin refused to load pr2 wallpaper script (plugin name collision)");
        }
        self.script_loaded = true;
        self.dbus
            .call_method(
                Some(KWIN_SERVICE),
                SCRIPTING_PATH,
                Some(SCRIPTING_IFACE),
                "start",
                &(),
            )
            .context("Failed to start KWin pr2 wallpaper script")?;
        Ok(())
    }

    fn unload_kwin_script(&mut self) {
        if !self.script_loaded {
            return;
        }
        let _ = self.dbus.call_method(
            Some(KWIN_SERVICE),
            SCRIPTING_PATH,
            Some(SCRIPTING_IFACE),
            "unloadScript",
            &(&self.script_plugin,),
        );
        self.script_loaded = false;
    }
}

impl Drop for PlasmaSession {
    fn drop(&mut self) {
        self.deactivate();
    }
}

fn install_wallpaper_package() -> Result<PathBuf> {
    let data_home = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .map(|home| home.join(".local/share"))
        })
        .context(
            "Neither XDG_DATA_HOME nor HOME is set; cannot install Plasma wallpaper package",
        )?;
    let dir = data_home.join("plasma/wallpapers").join(PLUGIN_ID);
    fs::create_dir_all(dir.join("contents/ui"))?;
    fs::create_dir_all(dir.join("contents/config"))?;
    write_if_changed(&dir.join("metadata.json"), METADATA_JSON)?;
    write_if_changed(&dir.join("contents/config/main.xml"), MAIN_XML)?;
    write_if_changed(&dir.join("contents/ui/main.qml"), MAIN_QML)?;
    Ok(dir)
}

fn write_if_changed(path: &PathBuf, content: &str) -> Result<()> {
    if fs::read_to_string(path).ok().as_deref() == Some(content) {
        return Ok(());
    }
    fs::write(path, content).with_context(|| format!("Failed to write {}", path.display()))
}

fn script_dir() -> PathBuf {
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(std::env::temp_dir);
    base.join(format!("pr2-kwin-{}", unsafe { libc::geteuid() }))
}

fn cleanup_stale_scripts() {
    let Ok(entries) = fs::read_dir(script_dir()) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "js") {
            let _ = fs::remove_file(path);
        }
    }
}

fn write_private_file(path: &PathBuf, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)
            .with_context(|| format!("Failed to create {}", parent.display()))?;
    }
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("Failed to create {}", path.display()))?;
    file.write_all(content.as_bytes())?;
    Ok(())
}

fn json_quote(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_string())
}

#[derive(Debug, Deserialize)]
struct ConfirmStatus {
    total: u32,
    shown: u32,
}

fn ensure_plasma_on_connection(conn: &Connection) -> Result<()> {
    let reply = conn
        .call_method(
            Some("org.freedesktop.DBus"),
            "/org/freedesktop/DBus",
            Some("org.freedesktop.DBus"),
            "NameHasOwner",
            &(PLASMA_SERVICE,),
        )
        .context("Failed to query org.freedesktop.DBus for plasmashell")?;
    let present: bool = reply.body().deserialize().unwrap_or(false);
    if !present {
        bail!(
            "KDE Plasma Shell ({PLASMA_SERVICE}) is not running on this session bus. \
             Please run pr2 inside a KDE Plasma session."
        );
    }
    Ok(())
}

fn evaluate_script_on(conn: &Connection, script: &str) -> Result<String> {
    let reply = conn
        .call_method(
            Some(PLASMA_SERVICE),
            PLASMA_PATH,
            Some(PLASMA_IFACE),
            "evaluateScript",
            &(script,),
        )
        .map_err(|err| anyhow!("Plasma evaluateScript failed: {err}"))?;
    let text: String = reply
        .body()
        .deserialize()
        .context("Unexpected Plasma evaluateScript return type")?;
    Ok(text.trim().to_string())
}

fn restore_desktops_on(conn: &Connection) -> Result<String> {
    let script = RESTORE_SCRIPT.replace("__PLUGIN__", &json_quote(PLUGIN_ID));
    evaluate_script_on(conn, &script)
}

const ENABLE_SCRIPT: &str = r#"
const PLUGIN = __PLUGIN__;
const TOKEN = __TOKEN__;
const previous = [];
for (const d of desktops()) {
    if (d.wallpaperPlugin === PLUGIN) continue;
    const before = d.wallpaperPlugin || "org.kde.image";
    d.currentConfigGroup = ["Wallpaper", PLUGIN, "General"];
    d.writeConfig("PreviousPlugin", before);
    d.writeConfig("LoadedToken", "");
    d.writeConfig("ExpectedToken", TOKEN);
    d.wallpaperPlugin = PLUGIN;
    previous.push(before);
}
print(JSON.stringify(previous));
"#;

const CONFIRM_SCRIPT: &str = r#"
const PLUGIN = __PLUGIN__;
const TOKEN = __TOKEN__;
let total = 0;
let shown = 0;
for (const d of desktopsForActivity(currentActivity())) {
    if (d.screen < 0 || d.screen >= screenCount) continue;
    total += 1;
    if (d.wallpaperPlugin !== PLUGIN) continue;
    d.currentConfigGroup = ["Wallpaper", PLUGIN, "General"];
    if (d.readConfig("LoadedToken", "") === TOKEN) shown += 1;
}
print(JSON.stringify({total: total, shown: shown}));
"#;

const RESTORE_SCRIPT: &str = r#"
const PLUGIN = __PLUGIN__;
const restored = [];
for (const d of desktops()) {
    if (d.wallpaperPlugin !== PLUGIN) continue;
    d.currentConfigGroup = ["Wallpaper", PLUGIN, "General"];
    const before = d.readConfig("PreviousPlugin", "") || "org.kde.image";
    d.writeConfig("PreviousPlugin", "");
    d.writeConfig("ExpectedToken", "");
    d.writeConfig("LoadedToken", "");
    d.wallpaperPlugin = before || "org.kde.image";
    restored.push(before);
}
print(JSON.stringify(restored));
"#;

const KWIN_SCRIPT_TEMPLATE: &str = r#"
"use strict";

const PEER = __PEER__;
const PLUGIN = __PLUGIN__;
const TARGET_OUTPUT = __OUTPUT__;
const REPORT_PATH = "/org/pr2/Desktop";
const REPORT_IFACE = "org.pr2.Desktop1";

function isPr2(w) {
    return !!(w && !w.deleted && !w.desktopWindow && (
        w.resourceClass === "pr2" ||
        w.resourceClass === "pr2-daemon" ||
        w.resourceName === "pr2" ||
        w.resourceName === "pr2-daemon" ||
        w.caption === "pr2"
    ));
}

function isPlasma(w) {
    return !!(w && !w.deleted && w.desktopWindow &&
        (w.resourceClass === "plasmashell" || w.resourceClass === "org.kde.plasmashell"));
}

// Keep persistent references so QJSEngine's garbage collector cannot destroy
// the timers while they are pending.
let cursorTimer = null;
let housekeepingTimer = null;
let holding = false;

function holdStacking() {
    if (holding) return;
    holding = true;
    try {
        const outs = Array.from(workspace.screens || []);
        for (const out of outs) {
            // Re-read stacking order after each raise because indices shift.
            for (let pass = 0; pass < 4; pass++) {
                const stack = Array.from(workspace.stackingOrder || []);
                const mine = stack.filter(w => isPr2(w) && w.output === out);
                const plasma = stack.filter(w => isPlasma(w) && w.output === out)[0];
                if (!mine.length || !plasma) break;
                const pIndex = stack.indexOf(plasma);
                // stackingOrder is bottom-to-top: lower index = further back.
                // pr2 belongs directly below Plasma's desktop window.
                if (mine.every(w => stack.indexOf(w) < pIndex)) break;
                // Plasma's desktop window owns icons and context menus, so it
                // must stay above pr2's background surface.
                workspace.raiseWindow(plasma);
            }
        }
    } catch (e) {
    }
    holding = false;
}

function watchWindow(w) {
    if (!isPr2(w) && !isPlasma(w)) return;
    try { if (w.outputChanged) w.outputChanged.connect(holdStacking); } catch (e) {}
}

const onWindowAdded = function(w) {
    watchWindow(w);
    holdStacking();
};
if (workspace.windowAdded) workspace.windowAdded.connect(onWindowAdded);
else if (workspace.clientAdded) workspace.clientAdded.connect(onWindowAdded);
if (workspace.windowRemoved) workspace.windowRemoved.connect(holdStacking);
else if (workspace.clientRemoved) workspace.clientRemoved.connect(holdStacking);
if (workspace.screensChanged) workspace.screensChanged.connect(holdStacking);
if (workspace.windowList) {
    Array.from(workspace.windowList()).forEach(watchWindow);
} else if (workspace.clientList) {
    Array.from(workspace.clientList()).forEach(watchWindow);
}

function targetOutput() {
    const outs = Array.from(workspace.screens || []);
    if (TARGET_OUTPUT) {
        for (const out of outs) {
            if (out.name === TARGET_OUTPUT) return out;
        }
    }
    return outs.length ? outs[0] : null;
}

let lastPayload = "";
let forceSend = false;
function reportCursor() {
    const out = targetOutput();
    if (!out) return;
    const geom = out.geometry;
    const pos = workspace.cursorPos;
    if (!geom || !pos || geom.width <= 0 || geom.height <= 0) return;
    const nx = ((pos.x - geom.x) / geom.width) * 2.0 - 1.0;
    const ny = ((pos.y - geom.y) / geom.height) * 2.0 - 1.0;
    const active = workspace.activeWindow || workspace.activeClient || null;
    const fullscreen = !!(active && !active.minimized && active.fullScreen);
    const payload = JSON.stringify({
        nx: Math.max(-1.0, Math.min(1.0, nx)),
        ny: Math.max(-1.0, Math.min(1.0, ny)),
        fullscreen: fullscreen
    });
    if (forceSend || payload !== lastPayload) {
        lastPayload = payload;
        callDBus(PEER, REPORT_PATH, REPORT_IFACE, "Report", payload);
    }
}

let ticks = 0;
function housekeeping() {
    holdStacking();
    ticks++;
    if (ticks % 4 === 0) {
        forceSend = true;
        reportCursor();
        forceSend = false;
        callDBus("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "NameHasOwner", PEER, function(owned) {
            if (!owned) {
                callDBus("org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting", "unloadScript", PLUGIN);
            }
        });
    }
}

holdStacking();
cursorTimer = new QTimer();
cursorTimer.singleShot = false;
cursorTimer.interval = 16;
cursorTimer.timeout.connect(reportCursor);
cursorTimer.start();

housekeepingTimer = new QTimer();
housekeepingTimer.singleShot = false;
housekeepingTimer.interval = 250;
housekeepingTimer.timeout.connect(housekeeping);
housekeepingTimer.start();
reportCursor();
"#;

fn build_kwin_script(peer: &str, plugin: &str, output_name: &str) -> String {
    KWIN_SCRIPT_TEMPLATE
        .replace("__PEER__", &json_quote(peer))
        .replace("__PLUGIN__", &json_quote(plugin))
        .replace("__OUTPUT__", &json_quote(output_name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kwin_script_has_no_unreplaced_placeholders() {
        let script = build_kwin_script(":1.42", "pr2-test", "DP-1");
        assert!(!script.contains("__PEER__"));
        assert!(!script.contains("__PLUGIN__"));
        assert!(!script.contains("__OUTPUT__"));
        assert!(script.contains("\"pr2-test\""));
        assert!(script.contains("\"DP-1\""));
    }
}
