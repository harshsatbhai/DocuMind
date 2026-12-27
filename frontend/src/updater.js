// In-app updates (desktop app only).
//
// The Tauri updater reads latest.json from the newest GitHub Release, compares versions, and checks
// the download's signature against the public key in tauri.conf.json before installing it.
// The check sends nothing about the user's documents or settings: it's one request to GitHub.
import { invoke } from '@tauri-apps/api/core';
import { isDesktop, apiJson } from './api';

export const DOWNLOAD_PAGE = 'https://documind-desktop.onrender.com';

// Returns the update ({version, currentVersion, download, install}) or null if up to date.
export async function checkForUpdate() {
  if (!isDesktop) return null;
  const { check } = await import('@tauri-apps/plugin-updater');
  return await check({ timeout: 20000 });
}

// Downloads (onProgress gets 0..1, or null while the size is unknown), stops the engine so its
// files can be replaced, installs, then restarts DocuMind. Windows closes the app by itself while
// its installer runs and opens it again afterwards.
export async function installUpdate(update, onProgress, onInstalling) {
  let total = 0;
  let received = 0;
  await update.download((event) => {
    if (event.event === 'Started') {
      total = event.data.contentLength || 0;
      onProgress(total ? 0 : null);
    } else if (event.event === 'Progress') {
      received += event.data.chunkLength;
      onProgress(total ? Math.min(received / total, 1) : null);
    } else if (event.event === 'Finished') {
      onProgress(1);
    }
  });
  onInstalling();
  // An update isn't a new download: mark it, so the new version keeps this user's data
  // (a copy downloaded from the website always starts fresh).
  await apiJson('/install/update-pending', { method: 'POST' }).catch(() => {});
  await invoke('stop_backend');
  await update.install();
  await restartApp();
}

export async function restartApp() {
  const { relaunch } = await import('@tauri-apps/plugin-process');
  await relaunch();
}
