"""macOS: when DocuMind.app is moved to the Bin, erase DocuMind's data.

macOS runs none of an app's code when it is deleted, so DocuMind registers a small background job
with macOS (a LaunchAgent in ~/Library/LaunchAgents). It runs when the folder holding DocuMind changes,
every 10 minutes and at login. If DocuMind.app is gone, and isn't simply somewhere else now, the job:
  1. frees the models DocuMind kept loaded in Ollama (the downloaded models stay),
  2. deletes DocuMind's data, settings, logs, caches and saved window state,
  3. removes itself.
While DocuMind is still running (it can be moved to the Bin while open) it waits until it quits.
"""
import os
import plistlib
import subprocess
import sys
from pathlib import Path

APP_ID = "com.documind.app"
LABEL = f"{APP_ID}.cleanup"


def bundle_path():
    """DocuMind.app, when this engine runs from inside it (never while it runs from the disk image
    or from macOS's temporary copy of an app that hasn't been moved out of Downloads yet)."""
    if sys.platform != "darwin" or not getattr(sys, "frozen", False):
        return None
    exe = Path(sys.executable).resolve()
    bundle = next((p for p in exe.parents if p.suffix == ".app"), None)
    if bundle is None:
        return None
    text = str(bundle)
    if text.startswith("/Volumes/") or "/AppTranslocation/" in text or "/.Trash/" in text:
        return None
    return bundle


def script(bundle: Path, home: Path) -> str:
    q = lambda p: "'" + str(p).replace("'", "'\\''") + "'"
    data = home / "Library" / "Application Support" / APP_ID
    folders = [data, home / "Library" / "Caches" / APP_ID, home / "Library" / "WebKit" / APP_ID,
               home / "Library" / "Logs" / APP_ID, home / "Library" / "HTTPStorages" / APP_ID,
               home / "Library" / "Saved Application State" / f"{APP_ID}.savedState"]
    plist = home / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    return f"""B={q(bundle)}
ID={APP_ID}
[ -d "$B/Contents/MacOS" ] && exit 0
# Moved somewhere else rather than deleted? Then keep everything (DocuMind notes its new place when it opens).
for p in /Applications/DocuMind.app "$HOME/Applications/DocuMind.app"; do [ -d "$p/Contents/MacOS" ] && exit 0; done
mdfind "kMDItemCFBundleIdentifier == '$ID'" 2>/dev/null | grep -v '/\\.Trash/' | while IFS= read -r p; do
  [ -d "$p/Contents/MacOS" ] && echo found; done | grep -q found && exit 0
# Still open from the Bin: wait until DocuMind quits.
# (the brackets keep this line from matching its own text)
pgrep -f 'DocuMind[.]app/Contents/MacO[S]/' >/dev/null 2>&1 && exit 0
# DocuMind was deleted: free the models it kept loaded (downloaded models stay), then erase its data.
K={q(data / "kept_models.json")}
if [ -f "$K" ]; then
  /usr/bin/osascript -l JavaScript -e 'function run(a){{ObjC.import("Foundation");var s=$.NSString.stringWithContentsOfFileEncodingError(a[0],$.NSUTF8StringEncoding,null);return s.isNil()?"":JSON.parse(s.js).join("\\n")}}' "$K" 2>/dev/null |
  while IFS= read -r m; do [ -n "$m" ] && curl -s -m 5 http://localhost:11434/api/generate -d "{{\\"model\\":\\"$m\\",\\"keep_alive\\":0}}" >/dev/null 2>&1; done
fi
rm -rf {' '.join(q(f) for f in folders)}
rm -f {q(home / "Library" / "Preferences" / f"{APP_ID}.plist")} {q(plist)}
launchctl bootout "gui/$(id -u)/{LABEL}" >/dev/null 2>&1
exit 0
"""


def register() -> None:
    """Install (or update, when DocuMind has moved) the cleanup job. Safe to call on every start."""
    bundle = bundle_path()
    if bundle is None:
        return
    home = Path.home()
    agents = home / "Library" / "LaunchAgents"
    plist_path = agents / f"{LABEL}.plist"
    job = {
        "Label": LABEL,
        "ProgramArguments": ["/bin/sh", "-c", script(bundle, home)],
        "WatchPaths": [str(bundle.parent)],
        "StartInterval": 600,
        "RunAtLoad": True,
        "ProcessType": "Background",
        "LowPriorityIO": True,
    }
    new = plistlib.dumps(job)
    try:
        if plist_path.exists() and plist_path.read_bytes() == new:
            return                                   # already set up for this place
        agents.mkdir(parents=True, exist_ok=True)
        plist_path.write_bytes(new)
        domain = f"gui/{os.getuid()}"
        subprocess.run(["launchctl", "bootout", f"{domain}/{LABEL}"], capture_output=True, timeout=10)
        subprocess.run(["launchctl", "bootstrap", domain, str(plist_path)], capture_output=True, timeout=10)
    except Exception as e:
        print(f"Couldn't set up the cleanup for when DocuMind is deleted: {e}", file=sys.stderr)
