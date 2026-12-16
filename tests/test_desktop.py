"""DynOpt-Master Electron 桌面外壳自动化回归测试（零 Token、完全隔离临时目录）。"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DESKTOP_DIR = ROOT / "desktop"


def test_desktop_electron_files_icons_and_security_invariants() -> None:
    """校验 Electron 桌面壳核心文件、多尺寸 .ico 图标、纯 ASCII 构建脚本与安全隔离铁律。"""
    required = [
        DESKTOP_DIR / "package.json",
        DESKTOP_DIR / "electron-builder.yml",
        DESKTOP_DIR / "electron" / "main.cjs",
        DESKTOP_DIR / "electron" / "preload.cjs",
        DESKTOP_DIR / "electron" / "backend.cjs",
        DESKTOP_DIR / "electron" / "splash.html",
        DESKTOP_DIR / "electron" / "build-defaults.json",
        DESKTOP_DIR / "assets" / "icon.ico",
        DESKTOP_DIR / "assets" / "icon.png",
        DESKTOP_DIR / "assets" / "tray.png",
        ROOT / "build_desktop.bat",
    ]
    for p in required:
        assert p.is_file(), f"Missing desktop artifact: {p}"
        assert p.stat().st_size > 0, f"Empty desktop artifact: {p}"

    # 校验 .ico 头（00 00 01 00）
    ico_header = (DESKTOP_DIR / "assets" / "icon.ico").read_bytes()[:4]
    assert ico_header == b"\x00\x00\x01\x00", "icon.ico must be a valid Windows ICO file"

    # 校验 build_desktop.bat 满足 Windows 纯 ASCII + CRLF 铁律
    bat_bytes = (ROOT / "build_desktop.bat").read_bytes()
    bat_bytes.decode("ascii")
    assert b"\r\n" in bat_bytes

    # 校验主进程与 preload 安全铁律（严禁 nodeIntegration，强制 contextIsolation + sandbox + 绕过本地代理）
    main_js = (DESKTOP_DIR / "electron" / "main.cjs").read_text(encoding="utf-8")
    preload_js = (DESKTOP_DIR / "electron" / "preload.cjs").read_text(encoding="utf-8")
    backend_js = (DESKTOP_DIR / "electron" / "backend.cjs").read_text(encoding="utf-8")

    assert "contextIsolation: true" in main_js
    assert "nodeIntegration: false" in main_js
    assert "sandbox: true" in main_js
    assert "requestSingleInstanceLock" in main_js
    assert "proxyBypassRules" in main_js
    assert '"context-menu"' in main_js
    assert "复制选中内容" in main_js
    assert "contextBridge.exposeInMainWorld" in preload_js
    assert "hasNativeContextMenu: true" in preload_js
    assert "taskkill" in backend_js
    assert "windowsHide: true" in backend_js


def test_desktop_backend_manager_config_health_and_reuse(tmp_path: Path) -> None:
    """实跑 Node.js 验证 backend.cjs 的会话密钥持久化、项目根目录识别、健康探测与复用逻辑。"""
    user_data = tmp_path / "electron_userdata"
    empty_dir = tmp_path / "not_a_repo"
    empty_dir.mkdir(parents=True, exist_ok=True)

    script = r"""
const assert = require("assert");
const http = require("http");
const path = require("path");
const {
  BackendManager,
  isValidProjectRoot,
  loadDesktopConfig,
  probeDynoptHealth,
} = require(process.env.BACKEND_JS);

(async () => {
  const userData = process.env.TEST_USER_DATA;
  const repoRoot = process.env.TEST_REPO_ROOT;
  const emptyDir = process.env.TEST_EMPTY_DIR;

  // 1. 项目目录合法性判定
  assert.strictEqual(isValidProjectRoot(repoRoot), true);
  assert.strictEqual(isValidProjectRoot(emptyDir), false);

  // 2. 会话密钥自动生成并跨重启持久化稳定不变
  const cfg1 = loadDesktopConfig(userData);
  const cfg2 = loadDesktopConfig(userData);
  assert.strictEqual(typeof cfg1.sessionSecret, "string");
  assert.ok(cfg1.sessionSecret.length >= 64);
  assert.strictEqual(cfg1.sessionSecret, cfg2.sessionSecret);
  assert.strictEqual(path.resolve(cfg1.projectRoot), path.resolve(repoRoot));

  // 3. 本地 /api/health 探测与已有健康实例零重复复用
  const srv = http.createServer((req, res) => {
    if (req.url === "/api/health") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ status: "ok", service: "dynopt-master-web", port: srv.address().port }));
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise((resolve) => srv.listen(0, "127.0.0.1", resolve));
  const port = srv.address().port;
  try {
    const h = await probeDynoptHealth(port, 2000);
    assert.strictEqual(h.ok, true);
    assert.strictEqual(h.isDynopt, true);

    process.env.DYNOPT_WEB_PORT = String(port);
    const mgr = new BackendManager(userData);
    const started = await mgr.start();
    assert.strictEqual(started.port, port);
    assert.strictEqual(started.reused, true);
    assert.strictEqual(mgr.owned, false);
    mgr.stopSync();
  } finally {
    await new Promise((resolve) => srv.close(resolve));
  }

  console.log(JSON.stringify({ ok: true }));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    env = {
        **dict(__import__("os").environ),
        "BACKEND_JS": str((DESKTOP_DIR / "electron" / "backend.cjs").resolve()),
        "TEST_USER_DATA": str(user_data.resolve()),
        "TEST_REPO_ROOT": str(ROOT.resolve()),
        "TEST_EMPTY_DIR": str(empty_dir.resolve()),
    }
    proc = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        timeout=20,
        env=env,
    )
    assert proc.returncode == 0, f"Node backend.cjs test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    assert parsed["ok"] is True


def test_passwordless_local_mode_reuses_existing_user_and_bootstraps_empty_db(tmp_path: Path, monkeypatch) -> None:
    """验证默认免密直进模式：默认 require_auth=False，已有账号自动直连原账号，空库自动创建本地默认用户。"""
    from fastapi.testclient import TestClient

    from app.config import WebSettings, build_default_web_settings
    from app.db import AppDatabase
    from app.main import create_app

    monkeypatch.delenv("DYNOPT_REQUIRE_AUTH", raising=False)
    assert build_default_web_settings().require_auth is False

    # 1. 已有历史账号（如 researcher_demo）时，无 Cookie 访问 /api/auth/me 和 /api/chats 直接复用该账号及数据
    db1_path = tmp_path / "existing.sqlite"
    db1 = AppDatabase(db1_path)
    existing = db1.create_user("researcher_demo", "old_pw_ignored")
    db1.create_chat(existing["user_id"], title="已有历史会话")

    ws1 = WebSettings(
        app_db_path=db1_path,
        runs_dir=tmp_path / "runs1",
        data_dir=tmp_path / "data1",
        papers_upload_dir=tmp_path / "papers1",
        static_dir=ROOT / "static",
        session_secret="test_secret_passwordless_1",
        require_auth=False,
    )
    client1 = TestClient(create_app(web_settings=ws1))
    r_me = client1.get("/api/auth/me")
    assert r_me.status_code == 200
    assert r_me.json()["user"]["username"] == "researcher_demo"
    assert r_me.json()["auth_enabled"] is False
    r_chats = client1.get("/api/chats")
    assert r_chats.status_code == 200
    assert [c["title"] for c in r_chats.json()["chats"]] == ["已有历史会话"]

    # 2. 全新空库时，无 Cookie 访问 /api/auth/me 自动创建本地用户并直接进入工作台
    ws2 = WebSettings(
        app_db_path=tmp_path / "empty.sqlite",
        runs_dir=tmp_path / "runs2",
        data_dir=tmp_path / "data2",
        papers_upload_dir=tmp_path / "papers2",
        static_dir=ROOT / "static",
        session_secret="test_secret_passwordless_2",
        require_auth=False,
    )
    client2 = TestClient(create_app(web_settings=ws2))
    r_me2 = client2.get("/api/auth/me")
    assert r_me2.status_code == 200
    assert r_me2.json()["user"]["username"] == "local"
    assert r_me2.json()["auth_enabled"] is False
    assert client2.get("/api/chats").status_code == 200

