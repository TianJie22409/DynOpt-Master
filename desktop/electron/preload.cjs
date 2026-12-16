/**
 * Preload Script — Secure Context Bridge (contextIsolation: true, nodeIntegration: false)
 */
const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("dynoptDesktop", {
  isDesktop: true,
  hasNativeContextMenu: true,
  platform: process.platform,
  getInfo: () => ipcRenderer.invoke("desktop:get-info"),
  openLogsDir: () => ipcRenderer.invoke("desktop:open-logs-dir"),
  pickProjectRoot: () => ipcRenderer.invoke("desktop:pick-project-root"),
  pickPythonExe: () => ipcRenderer.invoke("desktop:pick-python-exe"),
  restartBackend: () => ipcRenderer.invoke("desktop:restart-backend"),
  openInBrowser: () => ipcRenderer.invoke("desktop:open-in-browser"),
  onStatus: (callback) => {
    if (typeof callback !== "function") return () => {};
    const handler = (_event, payload) => callback(payload);
    ipcRenderer.on("desktop:status", handler);
    return () => ipcRenderer.removeListener("desktop:status", handler);
  },
});
