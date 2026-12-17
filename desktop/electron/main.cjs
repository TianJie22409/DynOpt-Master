/**
 * DynOpt-Master Desktop Main Process (Electron + Local FastAPI Workbench)
 *
 * 特性：
 *   - 单实例锁：重复双击 DynOpt-Master.exe 自动唤起已有主窗口；
 *   - 自动绕过本机代理访问 127.0.0.1（防止 Clash/v2ray 拦截本地 FastAPI）；
 *   - 静默托管本机 MyPytorch FastAPI 后端（无黑框，退出时 taskkill /T /F 彻底回收）；
 *   - 记住窗口位置/大小、持久化登录会话密钥、系统托盘与简洁中文菜单；
 *   - 严格上下文隔离（contextIsolation: true, nodeIntegration: false, sandbox: true）。
 */

const fs = require("fs");
const path = require("path");
const {
  app,
  BrowserWindow,
  clipboard,
  dialog,
  ipcMain,
  Menu,
  nativeImage,
  session,
  shell,
  Tray,
} = require("electron");
const {
  BackendManager,
  isExecutableFile,
  isValidProjectRoot,
  loadDesktopConfig,
  saveDesktopConfig,
} = require("./backend.cjs");

function resolveAsset(filename) {
  const packed = path.join(__dirname, "..", "assets", filename);
  const unpacked = packed.replace("app.asar", "app.asar.unpacked");
  if (unpacked !== packed && fs.existsSync(unpacked)) {
    return unpacked;
  }
  return packed;
}

const ICON_ICO = resolveAsset("icon.ico");
const ICON_PNG = resolveAsset("icon.png");
const TRAY_PNG = resolveAsset("tray.png");
const SPLASH_HTML = path.join(__dirname, "splash.html");

let mainWindow = null;
let tray = null;
let backend = null;
let currentUrl = "";
let isQuitting = false;

// 强制单实例：二次双击 exe 时聚焦已有窗口
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
}

app.on("second-instance", () => {
  if (mainWindow) {
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.show();
    mainWindow.focus();
  }
});

function sendSplashStatus(payload) {
  if (mainWindow && !mainWindow.isDestroyed()) {
    try {
      mainWindow.webContents.send("desktop:status", payload);
    } catch {
      // ignore if already navigated to workbench
    }
  }
}

function getWindowBoundsFromConfig(userDataDir) {
  const cfg = loadDesktopConfig(userDataDir);
  const b = cfg.windowBounds || {};
  const width = Number.isFinite(b.width) && b.width >= 1024 ? b.width : 1440;
  const height = Number.isFinite(b.height) && b.height >= 680 ? b.height : 900;
  return {
    width,
    height,
    x: Number.isFinite(b.x) ? b.x : undefined,
    y: Number.isFinite(b.y) ? b.y : undefined,
    maximized: Boolean(b.maximized),
  };
}

function persistWindowBounds() {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  const userDataDir = app.getPath("userData");
  const cfg = loadDesktopConfig(userDataDir);
  const maximized = mainWindow.isMaximized();
  const bounds = maximized ? mainWindow.getNormalBounds() : mainWindow.getBounds();
  cfg.windowBounds = {
    x: bounds.x,
    y: bounds.y,
    width: bounds.width,
    height: bounds.height,
    maximized,
  };
  saveDesktopConfig(userDataDir, cfg);
}

async function pickProjectRootDialog() {
  const result = await dialog.showOpenDialog(mainWindow || undefined, {
    title: "选择 DynOpt-Master 项目根目录",
    properties: ["openDirectory"],
  });
  if (result.canceled || !result.filePaths.length) {
    return { updated: false };
  }
  const chosen = result.filePaths[0];
  if (!isValidProjectRoot(chosen)) {
    await dialog.showMessageBox(mainWindow || undefined, {
      type: "warning",
      title: "目录无效",
      message: "所选文件夹内未找到 app/main.py 与 dynopt/__init__.py，请选择 DynOpt-Master 根目录。",
    });
    return { updated: false };
  }
  const userDataDir = app.getPath("userData");
  const cfg = loadDesktopConfig(userDataDir);
  cfg.projectRoot = chosen;
  saveDesktopConfig(userDataDir, cfg);
  return { updated: true, projectRoot: chosen };
}

async function pickPythonExeDialog() {
  const result = await dialog.showOpenDialog(mainWindow || undefined, {
    title: "选择 Python 解释器（例如 MyPytorch\\python.exe）",
    filters: [{ name: "Python Executable", extensions: ["exe"] }],
    properties: ["openFile"],
  });
  if (result.canceled || !result.filePaths.length) {
    return { updated: false };
  }
  const chosen = result.filePaths[0];
  if (!isExecutableFile(chosen)) {
    return { updated: false };
  }
  const userDataDir = app.getPath("userData");
  const cfg = loadDesktopConfig(userDataDir);
  cfg.pythonPath = chosen;
  saveDesktopConfig(userDataDir, cfg);
  return { updated: true, pythonPath: chosen };
}

async function bootBackendAndLoad() {
  if (!backend) {
    backend = new BackendManager(app.getPath("userData"), (st) => {
      sendSplashStatus(st);
    });
  } else {
    backend.stopSync();
  }

  if (mainWindow && !mainWindow.isDestroyed()) {
    await mainWindow.loadFile(SPLASH_HTML);
  }

  try {
    const info = await backend.start();
    currentUrl = info.url;
    await new Promise((r) => setTimeout(r, 180));
    if (mainWindow && !mainWindow.isDestroyed()) {
      await mainWindow.loadURL(currentUrl);
    }
    refreshTrayMenu();
  } catch (err) {
    sendSplashStatus({
      phase: "error",
      message: "本地科研引擎启动失败",
      error: err instanceof Error ? err.message : String(err),
    });
  }
}

function buildAppMenu() {
  const template = [
    {
      label: "文件",
      submenu: [
        {
          label: "选择项目目录…",
          click: async () => {
            const res = await pickProjectRootDialog();
            if (res.updated) await bootBackendAndLoad();
          },
        },
        {
          label: "选择 Python 解释器…",
          click: async () => {
            const res = await pickPythonExeDialog();
            if (res.updated) await bootBackendAndLoad();
          },
        },
        { type: "separator" },
        {
          label: "打开后端日志目录",
          click: () => {
            if (backend) shell.openPath(backend.logsDir);
          },
        },
        {
          label: "在系统浏览器中打开",
          click: () => {
            if (currentUrl) shell.openExternal(currentUrl);
          },
        },
        { type: "separator" },
        {
          label: "重启本地后端",
          click: () => bootBackendAndLoad(),
        },
        {
          label: "退出 DynOpt-Master",
          accelerator: "Alt+F4",
          click: () => {
            isQuitting = true;
            app.quit();
          },
        },
      ],
    },
    {
      label: "编辑",
      submenu: [
        { role: "undo", label: "撤销" },
        { role: "redo", label: "重做" },
        { type: "separator" },
        { role: "cut", label: "剪切" },
        { role: "copy", label: "复制" },
        { role: "paste", label: "粘贴" },
        { role: "selectAll", label: "全选" },
      ],
    },
    {
      label: "视图",
      submenu: [
        { role: "reload", label: "刷新页面" },
        { role: "forceReload", label: "强制刷新（清缓存）" },
        { role: "toggleDevTools", label: "开发者工具" },
        { type: "separator" },
        { role: "resetZoom", label: "重置缩放" },
        { role: "zoomIn", label: "放大" },
        { role: "zoomOut", label: "缩小" },
        { type: "separator" },
        { role: "togglefullscreen", label: "切换全屏" },
      ],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

function refreshTrayMenu() {
  if (!tray) return;
  const apiUrl = currentUrl ? `${currentUrl}/v1` : "http://127.0.0.1:8002/v1";
  tray.setContextMenu(
    Menu.buildFromTemplate([
      {
        label: "显示 DynOpt-Master",
        click: () => {
          if (mainWindow) {
            if (mainWindow.isMinimized()) mainWindow.restore();
            mainWindow.show();
            mainWindow.focus();
          }
        },
      },
      {
        label: "在浏览器中打开",
        enabled: Boolean(currentUrl),
        click: () => {
          if (currentUrl) shell.openExternal(currentUrl);
        },
      },
      {
        label: `复制 Cherry Studio 接口 (${apiUrl})`,
        click: () => clipboard.writeText(apiUrl),
      },
      { type: "separator" },
      {
        label: "打开后端日志目录",
        click: () => {
          if (backend) shell.openPath(backend.logsDir);
        },
      },
      {
        label: "重启科研引擎",
        click: () => bootBackendAndLoad(),
      },
      { type: "separator" },
      {
        label: "退出并关闭后端",
        click: () => {
          isQuitting = true;
          app.quit();
        },
      },
    ])
  );
}

function createTray() {
  try {
    const img = nativeImage.createFromPath(TRAY_PNG);
    const trayIcon = img.isEmpty() ? nativeImage.createFromPath(ICON_ICO) : img.resize({ width: 16, height: 16 });
    tray = new Tray(trayIcon);
    tray.setToolTip("DynOpt-Master 科研工作台");
    refreshTrayMenu();
    tray.on("click", () => {
      if (!mainWindow) return;
      if (mainWindow.isVisible()) {
        mainWindow.focus();
      } else {
        mainWindow.show();
        mainWindow.focus();
      }
    });
  } catch {
    tray = null;
  }
}

async function createMainWindow() {
  const bounds = getWindowBoundsFromConfig(app.getPath("userData"));
  const icoPath = process.platform === "win32" && fs.existsSync(ICON_ICO) ? ICON_ICO : ICON_PNG;
  const windowIcon = nativeImage.createFromPath(icoPath);

  mainWindow = new BrowserWindow({
    width: bounds.width,
    height: bounds.height,
    x: bounds.x,
    y: bounds.y,
    minWidth: 1024,
    minHeight: 680,
    title: "DynOpt-Master · 科研工作台",
    icon: icoPath,
    backgroundColor: "#f4f6f9",
    autoHideMenuBar: true,
    show: false,
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      spellcheck: false,
    },
  });

  if (!windowIcon.isEmpty()) {
    try {
      mainWindow.setIcon(windowIcon);
    } catch {
      // ignore on platforms without runtime setIcon
    }
  }

  if (bounds.maximized) {
    mainWindow.maximize();
  }

  mainWindow.once("ready-to-show", () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.show();
    }
  });

  // 补齐桌面壳原生中文右键菜单（仅在页面未调用 event.preventDefault() 接管专属菜单时触发）
  mainWindow.webContents.on("context-menu", (_event, params) => {
    if (!mainWindow || mainWindow.isDestroyed()) return;
    const template = [];
    const hasSelection = Boolean(params.selectionText && params.selectionText.trim());

    if (params.isEditable) {
      template.push(
        { role: "undo", label: "撤销", enabled: Boolean(params.editFlags?.canUndo) },
        { role: "redo", label: "重做", enabled: Boolean(params.editFlags?.canRedo) },
        { type: "separator" },
        { role: "cut", label: "剪切", enabled: Boolean(params.editFlags?.canCut) },
        { role: "copy", label: "复制", enabled: Boolean(params.editFlags?.canCopy) },
        { role: "paste", label: "粘贴", enabled: Boolean(params.editFlags?.canPaste) },
        { type: "separator" },
        { role: "selectAll", label: "全选", enabled: Boolean(params.editFlags?.canSelectAll) }
      );
    } else {
      if (hasSelection) {
        template.push({ role: "copy", label: "复制选中内容" });
      }
      if (params.linkURL) {
        if (template.length > 0) template.push({ type: "separator" });
        template.push({
          label: "复制链接地址",
          click: () => clipboard.writeText(params.linkURL),
        });
        if (/^https?:\/\//i.test(params.linkURL)) {
          template.push({
            label: "在系统浏览器中打开",
            click: () => shell.openExternal(params.linkURL),
          });
        }
      }
      if (params.mediaType === "image" && params.srcURL) {
        if (template.length > 0) template.push({ type: "separator" });
        template.push({
          label: "复制图片",
          click: () => {
            if (mainWindow && !mainWindow.isDestroyed()) {
              mainWindow.webContents.copyImageAt(params.x, params.y);
            }
          },
        });
      }
      if (template.length > 0) {
        template.push({ type: "separator" });
      }
      template.push({ role: "selectAll", label: "全选" });
    }

    if (template.length > 0) {
      Menu.buildFromTemplate(template).popup({ window: mainWindow });
    }
  });

  // 外部链接统一交由系统浏览器打开，本地 127.0.0.1 下载/预览留在应用内处理
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    try {
      const parsed = new URL(url);
      const isLocal = parsed.hostname === "127.0.0.1" || parsed.hostname === "localhost";
      if (!isLocal && (parsed.protocol === "http:" || parsed.protocol === "https:")) {
        shell.openExternal(url);
        return { action: "deny" };
      }
      // 本地图片/PDF 在新窗或系统默认程序打开
      if (isLocal) {
        shell.openExternal(url);
        return { action: "deny" };
      }
    } catch {
      // ignore
    }
    return { action: "deny" };
  });

  mainWindow.on("close", () => {
    persistWindowBounds();
  });

  mainWindow.on("closed", () => {
    mainWindow = null;
  });

  await bootBackendAndLoad();
}

function registerIpc() {
  ipcMain.handle("desktop:get-info", () => {
    const cfg = loadDesktopConfig(app.getPath("userData"));
    return {
      version: app.getVersion(),
      projectRoot: cfg.projectRoot,
      pythonPath: cfg.pythonPath,
      url: currentUrl,
      logsDir: backend ? backend.logsDir : path.join(app.getPath("userData"), "logs"),
    };
  });

  ipcMain.handle("desktop:open-logs-dir", async () => {
    const dir = backend ? backend.logsDir : path.join(app.getPath("userData"), "logs");
    await shell.openPath(dir);
    return { ok: true };
  });

  ipcMain.handle("desktop:pick-project-root", () => pickProjectRootDialog());
  ipcMain.handle("desktop:pick-python-exe", () => pickPythonExeDialog());

  ipcMain.handle("desktop:restart-backend", async () => {
    await bootBackendAndLoad();
    return { ok: true };
  });

  ipcMain.handle("desktop:open-in-browser", async () => {
    if (currentUrl) await shell.openExternal(currentUrl);
    return { ok: Boolean(currentUrl) };
  });
}

if (process.platform === "win32") {
  app.setAppUserModelId("com.dynopt.master.workbench.s6");
}

app.whenReady().then(async () => {
  // 强制绕过系统代理直连 127.0.0.1，避免本机代理软件拦截本地 FastAPI
  try {
    await session.defaultSession.setProxy({
      mode: "system",
      proxyBypassRules: "localhost,127.0.0.1,<local>",
    });
  } catch {
    // fallback silently
  }

  buildAppMenu();
  registerIpc();
  createTray();
  await createMainWindow();
});

app.on("before-quit", () => {
  isQuitting = true;
  persistWindowBounds();
  if (backend) {
    backend.stopSync();
  }
});

app.on("window-all-closed", () => {
  isQuitting = true;
  if (backend) {
    backend.stopSync();
  }
  app.quit();
});

process.on("exit", () => {
  if (backend) {
    backend.stopSync();
  }
});
