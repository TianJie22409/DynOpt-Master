/**
 * DynOpt-Master Desktop Python Backend Lifecycle Manager (CommonJS)
 *
 * 职责：
 *   1. 管理桌面端持久化配置（projectRoot、pythonPath、sessionSecret、windowBounds）；
 *   2. 智能端口分配：优先复用已运行的本机 dynopt-master-web（8002），否则优先占 8002，
 *      若 8002 被其他程序占用则自动申请本地空闲端口；
 *   3. 无黑框（windowsHide: true）拉起本机 Python uvicorn FastAPI 后端并落盘日志；
 *   4. 健康检查直连 127.0.0.1（绕过系统代理）等待就绪；
 *   5. 退出时按 Windows 进程树同步 taskkill /T /F 彻底回收，不留僵尸 Python 进程。
 */

const crypto = require("crypto");
const fs = require("fs");
const http = require("http");
const net = require("net");
const path = require("path");
const { execFileSync, spawn } = require("child_process");

const BUILD_DEFAULTS = (() => {
  try {
    return JSON.parse(
      fs.readFileSync(path.join(__dirname, "build-defaults.json"), "utf8")
    );
  } catch {
    return {
      defaultProjectRoot: path.resolve(__dirname, "..", ".."),
      defaultPythonPath: "D:\\anaconda3\\envs\\MyPytorch\\python.exe",
      preferredPort: 8002,
    };
  }
})();

function isValidProjectRoot(dir) {
  if (!dir || typeof dir !== "string") return false;
  try {
    return (
      fs.existsSync(path.join(dir, "app", "main.py")) &&
      fs.existsSync(path.join(dir, "dynopt", "__init__.py"))
    );
  } catch {
    return false;
  }
}

function isExecutableFile(filePath) {
  if (!filePath || typeof filePath !== "string") return false;
  try {
    return fs.existsSync(filePath) && fs.statSync(filePath).isFile();
  } catch {
    return false;
  }
}

function findPythonOnPath() {
  try {
    const out = execFileSync("where", ["python"], {
      windowsHide: true,
      encoding: "utf8",
      timeout: 3000,
    });
    const first = out
      .split(/\r?\n/)
      .map((s) => s.trim())
      .find((s) => s && !s.toLowerCase().includes("windowsapps") && isExecutableFile(s));
    if (first) return first;
  } catch {
    // ignore
  }
  return "";
}

function loadDesktopConfig(userDataDir) {
  const cfgPath = path.join(userDataDir, "desktop-config.json");
  let saved = {};
  try {
    if (fs.existsSync(cfgPath)) {
      saved = JSON.parse(fs.readFileSync(cfgPath, "utf8")) || {};
    }
  } catch {
    saved = {};
  }

  let dirty = false;
  if (!saved.sessionSecret || typeof saved.sessionSecret !== "string" || saved.sessionSecret.length < 32) {
    saved.sessionSecret = crypto.randomBytes(32).toString("hex");
    dirty = true;
  }

  // 解析项目根目录：环境变量 > 用户保存配置 > 相对仓库目录（开发态）> 构建默认值
  const devRoot = path.resolve(__dirname, "..", "..");
  const rootCandidates = [
    process.env.DYNOPT_PROJECT_ROOT,
    saved.projectRoot,
    devRoot,
    BUILD_DEFAULTS.defaultProjectRoot,
  ].filter(Boolean);

  const resolvedRoot = rootCandidates.find(isValidProjectRoot) || saved.projectRoot || BUILD_DEFAULTS.defaultProjectRoot;
  if (saved.projectRoot !== resolvedRoot && isValidProjectRoot(resolvedRoot)) {
    saved.projectRoot = resolvedRoot;
    dirty = true;
  }

  // 解析 Python 解释器：环境变量 > 用户保存配置 > MyPytorch 默认路径 > PATH 中的 python
  const pyCandidates = [
    process.env.DYNOPT_PYTHON,
    saved.pythonPath,
    BUILD_DEFAULTS.defaultPythonPath,
  ].filter(Boolean);

  let resolvedPy = pyCandidates.find(isExecutableFile) || "";
  if (!resolvedPy) {
    resolvedPy = findPythonOnPath() || BUILD_DEFAULTS.defaultPythonPath;
  }
  if (saved.pythonPath !== resolvedPy && isExecutableFile(resolvedPy)) {
    saved.pythonPath = resolvedPy;
    dirty = true;
  }

  if (dirty) {
    saveDesktopConfig(userDataDir, saved);
  }
  return saved;
}

function saveDesktopConfig(userDataDir, config) {
  try {
    fs.mkdirSync(userDataDir, { recursive: true });
    const cfgPath = path.join(userDataDir, "desktop-config.json");
    const tmpPath = `${cfgPath}.tmp`;
    fs.writeFileSync(tmpPath, JSON.stringify(config, null, 2), "utf8");
    fs.renameSync(tmpPath, cfgPath);
  } catch {
    // non-fatal
  }
}

/**
 * 直连 127.0.0.1 探测 /api/health（强制使用 Node 原生 http.request，不受系统代理干扰）。
 */
function probeDynoptHealth(port, timeoutMs = 1500) {
  return new Promise((resolve) => {
    const req = http.request(
      {
        hostname: "127.0.0.1",
        port,
        path: "/api/health",
        method: "GET",
        timeout: timeoutMs,
      },
      (res) => {
        let body = "";
        res.setEncoding("utf8");
        res.on("data", (chunk) => {
          body += chunk;
        });
        res.on("end", () => {
          if (res.statusCode !== 200) {
            resolve({ ok: false, isDynopt: false });
            return;
          }
          try {
            const parsed = JSON.parse(body);
            resolve({
              ok: parsed && parsed.status === "ok",
              isDynopt: parsed && parsed.service === "dynopt-master-web",
              payload: parsed,
            });
          } catch {
            resolve({ ok: false, isDynopt: false });
          }
        });
      }
    );
    req.on("timeout", () => {
      req.destroy();
      resolve({ ok: false, isDynopt: false });
    });
    req.on("error", () => resolve({ ok: false, isDynopt: false }));
    req.end();
  });
}

function checkPortFree(port) {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", () => resolve(false));
    srv.listen(port, "127.0.0.1", () => {
      srv.close(() => resolve(true));
    });
  });
}

function allocateFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      const port = typeof addr === "object" && addr ? addr.port : 8002;
      srv.close(() => resolve(port));
    });
  });
}

class BackendManager {
  constructor(userDataDir, onStatus) {
    this.userDataDir = userDataDir;
    this.onStatus = typeof onStatus === "function" ? onStatus : () => {};
    this.logsDir = path.join(userDataDir, "logs");
    this.logFile = path.join(this.logsDir, "backend.log");
    this.child = null;
    this.owned = false;
    this.port = BUILD_DEFAULTS.preferredPort || 8002;
    this.url = `http://127.0.0.1:${this.port}`;
    this.recentLogs = [];
    this.logStream = null;
    this.stopping = false;
  }

  _appendLog(line) {
    const clean = String(line || "").replace(/\r/g, "");
    if (!clean) return;
    for (const part of clean.split("\n")) {
      if (!part) continue;
      this.recentLogs.push(part);
      if (this.recentLogs.length > 80) this.recentLogs.shift();
    }
    if (this.logStream) {
      try {
        this.logStream.write(clean);
      } catch {
        // ignore
      }
    }
  }

  getTailLogs(maxLines = 20) {
    return this.recentLogs.slice(-maxLines).join("\n");
  }

  async start() {
    this.stopping = false;
    const cfg = loadDesktopConfig(this.userDataDir);
    const preferredPort = Number(process.env.DYNOPT_WEB_PORT || BUILD_DEFAULTS.preferredPort || 8002);

    // 1. 优先检查 8002 是否已有健康的 DynOpt-Master 服务在运行（例如同时开了 start.bat）
    this.onStatus({ phase: "probing", message: `检查本地端口 ${preferredPort}` });
    const existing = await probeDynoptHealth(preferredPort, 1000);
    if (existing.ok && existing.isDynopt) {
      this.port = preferredPort;
      this.url = `http://127.0.0.1:${preferredPort}`;
      this.owned = false;
      this.onStatus({ phase: "ready", message: `已连接现有服务 (${this.url})`, url: this.url });
      return { url: this.url, port: this.port, reused: true };
    }

    // 2. 校验项目目录与 Python 解释器
    if (!isValidProjectRoot(cfg.projectRoot)) {
      throw new Error(
        `未找到 DynOpt-Master 项目目录（缺少 app/main.py 或 dynopt/）：\n${cfg.projectRoot || "未配置"}`
      );
    }
    if (!isExecutableFile(cfg.pythonPath)) {
      throw new Error(
        `未找到 Python 解释器：\n${cfg.pythonPath || "未配置"}\n请点击下方按钮重新指定 MyPytorch 的 python.exe。`
      );
    }

    // 3. 选择端口：8002 空闲则优先占用（兼容 Cherry Studio 默认配置），被他程序占用则自动分配空闲端口
    const preferredFree = await checkPortFree(preferredPort);
    this.port = preferredFree ? preferredPort : await allocateFreePort();
    this.url = `http://127.0.0.1:${this.port}`;

    // 4. 准备日志流并静默启动 uvicorn
    fs.mkdirSync(this.logsDir, { recursive: true });
    this.recentLogs = [];
    try {
      this.logStream = fs.createWriteStream(this.logFile, { flags: "a", encoding: "utf8" });
      this.logStream.write(`\n===== [${new Date().toISOString()}] Starting DynOpt-Master on 127.0.0.1:${this.port} =====\n`);
    } catch {
      this.logStream = null;
    }

    this.onStatus({
      phase: "starting",
      message: `正在启动本地科研引擎 (127.0.0.1:${this.port})`,
    });

    const spawnEnv = {
      ...process.env,
      PYTHONUTF8: "1",
      PYTHONIOENCODING: "utf-8",
      DYNOPT_WEB_HOST: "127.0.0.1",
      DYNOPT_WEB_PORT: String(this.port),
      DYNOPT_WEB_SECRET: cfg.sessionSecret,
    };

    const child = spawn(
      cfg.pythonPath,
      [
        "-B",
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        String(this.port),
      ],
      {
        cwd: cfg.projectRoot,
        env: spawnEnv,
        windowsHide: true,
        stdio: ["ignore", "pipe", "pipe"],
      }
    );

    this.child = child;
    this.owned = true;

    let earlyExitCode = null;
    let spawnError = null;

    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk) => this._appendLog(chunk));
    child.stderr.on("data", (chunk) => this._appendLog(chunk));
    child.on("error", (err) => {
      spawnError = err;
      this._appendLog(`[spawn error] ${err.message}\n`);
    });
    child.on("exit", (code) => {
      earlyExitCode = code;
      this._appendLog(`[backend exited] code=${code}\n`);
    });

    // 5. 轮询 /api/health 等待服务就绪（MCP 连接最长 12s，总预算 40s）
    const deadline = Date.now() + 40000;
    while (Date.now() < deadline) {
      if (this.stopping) {
        throw new Error("启动已取消");
      }
      if (spawnError) {
        throw new Error(`启动 Python 失败：${spawnError.message}`);
      }
      if (earlyExitCode !== null) {
        const tail = this.getTailLogs(16);
        throw new Error(
          `后端进程提前退出（退出码 ${earlyExitCode}）。\n${tail || "请查看后端日志排查依赖。"}`
        );
      }

      const health = await probeDynoptHealth(this.port, 1200);
      if (health.ok && health.isDynopt) {
        this.onStatus({ phase: "ready", message: "科研工作台就绪", url: this.url });
        return { url: this.url, port: this.port, reused: false };
      }

      await new Promise((r) => setTimeout(r, 250));
    }

    this.stopSync();
    const tail = this.getTailLogs(16);
    throw new Error(`等待后端就绪超时（40 秒）。\n${tail || "请打开日志目录查看详情。"}`);
  }

  stopSync() {
    this.stopping = true;
    const child = this.child;
    this.child = null;
    if (this.owned && child && child.pid) {
      try {
        if (process.platform === "win32") {
          execFileSync("taskkill", ["/PID", String(child.pid), "/T", "/F"], {
            windowsHide: true,
            stdio: "ignore",
            timeout: 5000,
          });
        } else {
          child.kill("SIGTERM");
        }
      } catch {
        try {
          child.kill("SIGKILL");
        } catch {
          // already exited
        }
      }
    }
    this.owned = false;
    if (this.logStream) {
      try {
        this.logStream.end();
      } catch {
        // ignore
      }
      this.logStream = null;
    }
  }
}

module.exports = {
  BUILD_DEFAULTS,
  BackendManager,
  allocateFreePort,
  checkPortFree,
  isExecutableFile,
  isValidProjectRoot,
  loadDesktopConfig,
  probeDynoptHealth,
  saveDesktopConfig,
};
