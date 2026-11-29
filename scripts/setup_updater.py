"""One-time setup for DocuMind's in-app updates. Run from the project folder:

    python scripts/setup_updater.py

1. Creates an update signing key in ~/.tauri/documind.key (asks you for a password).
2. Puts its public half into frontend/src-tauri/tauri.conf.json.
3. Adds the private key and password to GitHub as Actions secrets (with the `gh` tool if it's
   installed; otherwise it tells you what to paste on GitHub).

Keep ~/.tauri/documind.key and its password safe (for example in a password manager). Installed
apps only accept updates signed with this key: if it's lost, people must download the next
version from the website by hand.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONF = ROOT / "frontend" / "src-tauri" / "tauri.conf.json"
KEY = pathlib.Path.home() / ".tauri" / "documind.key"
PUB = KEY.with_name(KEY.name + ".pub")
WINDOWS = os.name == "nt"


def run(cmd, **kw):
    return subprocess.run(cmd, shell=WINDOWS, **kw)


def main():
    if not PUB.exists():
        KEY.parent.mkdir(parents=True, exist_ok=True)
        print("Creating the update signing key. Choose a password (GitHub needs a non-empty one).\n")
        r = run(["npx", "tauri", "signer", "generate", "-w", str(KEY)], cwd=ROOT / "frontend")
        if r.returncode != 0 or not PUB.exists():
            sys.exit("Could not create the key. Run `npm install` in frontend/ first, then try again.")
    else:
        print(f"Using the existing key {KEY}")

    pubkey = PUB.read_text().strip()
    conf = json.loads(CONF.read_text(encoding="utf-8"))
    conf.setdefault("plugins", {}).setdefault("updater", {})["pubkey"] = pubkey
    CONF.write_text(json.dumps(conf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Public key saved in frontend/src-tauri/tauri.conf.json")

    if shutil.which("gh"):
        print("\nAdding GitHub secrets with gh…")
        with open(KEY, "rb") as f:
            ok = run(["gh", "secret", "set", "TAURI_SIGNING_PRIVATE_KEY"], stdin=f, cwd=ROOT).returncode == 0
        print("Type the key's password and press Enter:")
        ok = run(["gh", "secret", "set", "TAURI_SIGNING_PRIVATE_KEY_PASSWORD"], cwd=ROOT).returncode == 0 and ok
        if ok:
            print("\nDone. Commit tauri.conf.json and release a new version as usual.")
            return
    print(f"""
Now add two secrets on GitHub: your repository > Settings > Secrets and variables > Actions >
New repository secret.

  1. Name: TAURI_SIGNING_PRIVATE_KEY
     Value: the whole contents of {KEY}
     (Mac: run   pbcopy < {KEY}   then paste)
  2. Name: TAURI_SIGNING_PRIVATE_KEY_PASSWORD
     Value: the password you chose

Then commit tauri.conf.json and release a new version as usual.""")


if __name__ == "__main__":
    main()
