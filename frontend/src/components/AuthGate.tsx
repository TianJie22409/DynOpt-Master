import React, { useState } from "react";
import { motion } from "motion/react";
import { ArrowRight, Lock, User } from "lucide-react";
import { api } from "@/lib/api";
import { ProjectLogo } from "@/components/AgentAvatar";
import { IOS_MODAL_ANIMATE, IOS_MODAL_INITIAL, IOS_SPRING } from "@/lib/motion";
import type { UserInfo } from "@/types";

interface AuthGateProps {
  onSuccess: (user: UserInfo) => void;
}

export const AuthGate: React.FC<AuthGateProps> = ({ onSuccess }) => {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const submit = async (kind: "login" | "register") => {
    setError("");
    setLoading(true);
    try {
      const res = await api<{ user: UserInfo }>(`/api/auth/${kind}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: username.trim(), password }),
      });
      onSuccess(res.user);
    } catch (e: any) {
      setError(e.message || "认证失败，请检查用户名与密码。");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="workbench-canvas fixed inset-0 z-50 flex items-center justify-center p-6">
      <motion.div
        initial={IOS_MODAL_INITIAL}
        animate={IOS_MODAL_ANIMATE}
        transition={IOS_SPRING}
        className="surface-popover w-full max-w-[400px] rounded-2xl p-8"
      >
        <div className="mb-6 flex items-center gap-3">
          <ProjectLogo size={40} />
          <div className="min-w-0">
            <h1 className="m-0 text-[18px] font-semibold leading-tight text-[var(--ink)]">
              DynOpt-Master
            </h1>
            <p className="mt-0.5 text-[12px] text-[var(--ink-muted)]">
              科研工作台
            </p>
          </div>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            submit("login");
          }}
          className="space-y-4"
        >
          <div>
            <label className="mb-1.5 block text-[12px] font-medium text-[var(--ink-secondary)]">
              研究员账号
            </label>
            <div className="relative">
              <User
                strokeWidth={1.65}
                className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--ink-muted)]"
              />
              <input
                type="text"
                autoComplete="username"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="用户名（至少 2 位）"
                className="h-10 w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] pl-10 pr-3 text-[14px] text-[var(--ink)] transition-colors focus:border-[var(--accent)]"
              />
            </div>
          </div>

          <div>
            <label className="mb-1.5 block text-[12px] font-medium text-[var(--ink-secondary)]">
              登录密码
            </label>
            <div className="relative">
              <Lock
                strokeWidth={1.65}
                className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--ink-muted)]"
              />
              <input
                type="password"
                autoComplete="current-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="密码（至少 4 位）"
                className="h-10 w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] pl-10 pr-3 text-[14px] text-[var(--ink)] transition-colors focus:border-[var(--accent)]"
              />
            </div>
          </div>

          {error && (
            <motion.div
              initial={{ opacity: 0, y: -4 }}
              animate={{ opacity: 1, y: 0 }}
              transition={IOS_SPRING}
              className="rounded-lg border border-[var(--danger)]/30 bg-[var(--danger-soft)] px-3 py-2 text-[13px] text-[var(--danger)]"
            >
              {error}
            </motion.div>
          )}

          <div className="flex gap-2 pt-2">
            <button
              type="submit"
              disabled={loading}
              className="btn-primary inline-flex h-10 flex-1 items-center justify-center gap-2 rounded-lg px-4 text-[14px] font-medium disabled:opacity-50"
            >
              <span>登录工作台</span>
              <ArrowRight strokeWidth={1.65} className="h-4 w-4" />
            </button>
            <button
              type="button"
              disabled={loading}
              onClick={() => submit("register")}
              className="btn-press inline-flex h-10 items-center justify-center rounded-lg border border-[var(--border-strong)] bg-[var(--bg-rail)] px-4 text-[14px] font-medium text-[var(--ink)] hover:bg-[var(--bg-subtle)] disabled:opacity-50"
            >
              注册
            </button>
          </div>
        </form>
      </motion.div>
    </div>
  );
};
