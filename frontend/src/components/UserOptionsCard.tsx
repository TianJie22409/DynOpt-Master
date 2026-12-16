import React, { useMemo, useState } from "react";
import { motion } from "motion/react";
import { Check, ListChecks, PencilLine, Send, X } from "lucide-react";
import { IOS_SPRING } from "@/lib/motion";
import type { UserOptionAnswer, UserOptionsCardData } from "@/types";

interface UserOptionsCardProps {
  data: UserOptionsCardData;
  onSubmit: (questionId: string, answers: UserOptionAnswer[], cancelled: boolean) => Promise<void>;
}

export const UserOptionsCard: React.FC<UserOptionsCardProps> = ({ data, onSubmit }) => {
  const [selectedMap, setSelectedMap] = useState<Record<string, string[]>>({});
  const [customEnabledMap, setCustomEnabledMap] = useState<Record<string, boolean>>({});
  const [customTextMap, setCustomTextMap] = useState<Record<string, string>>({});
  const [submitting, setSubmitting] = useState(false);

  const isPending = data.status === "pending";

  // 计算每题的推荐项（供「一键采纳推荐」按钮使用）
  const recommendedByQuestion = useMemo(() => {
    const out: Record<string, string[]> = {};
    for (const q of data.questions) {
      const recs = q.options.filter((o) => o.recommended).map((o) => o.label);
      if (recs.length > 0) {
        out[q.id] = q.multi_select ? recs : [recs[0]];
      } else if (q.options.length > 0) {
        out[q.id] = [q.options[0].label];
      }
    }
    return out;
  }, [data.questions]);

  const hasAnyRecommended = useMemo(
    () => data.questions.some((q) => q.options.some((o) => o.recommended)),
    [data.questions]
  );

  // 已提交 / 回放状态下，整理每题已选文本集合以便回显高亮
  const resolvedMap = useMemo(() => {
    const map: Record<string, { selected: Set<string>; customText: string }> = {};
    for (const a of data.answers || []) {
      map[a.question_id] = {
        selected: new Set(a.selected || []),
        customText: a.custom_text || "",
      };
    }
    return map;
  }, [data.answers]);

  const toggleOption = (qId: string, label: string, multi: boolean) => {
    if (!isPending || submitting) return;
    setSelectedMap((prev) => {
      const cur = prev[qId] || [];
      if (multi) {
        const exists = cur.includes(label);
        return { ...prev, [qId]: exists ? cur.filter((x) => x !== label) : [...cur, label] };
      }
      // 单选模式下选中预设选项时关闭自定义选中态
      setCustomEnabledMap((ce) => ({ ...ce, [qId]: false }));
      return { ...prev, [qId]: [label] };
    });
  };

  const toggleCustom = (qId: string, multi: boolean) => {
    if (!isPending || submitting) return;
    setCustomEnabledMap((prev) => {
      const next = !prev[qId];
      if (!multi && next) {
        setSelectedMap((sm) => ({ ...sm, [qId]: [] }));
      }
      return { ...prev, [qId]: next };
    });
  };

  const canSubmit = useMemo(() => {
    if (!isPending || submitting) return false;
    return data.questions.every((q) => {
      const picks = selectedMap[q.id] || [];
      const customOn = Boolean(customEnabledMap[q.id]);
      const customVal = (customTextMap[q.id] || "").trim();
      return picks.length > 0 || (customOn && customVal.length > 0);
    });
  }, [isPending, submitting, data.questions, selectedMap, customEnabledMap, customTextMap]);

  const handleConfirm = async () => {
    if (!canSubmit) return;
    setSubmitting(true);
    try {
      const answers: UserOptionAnswer[] = data.questions.map((q) => ({
        question_id: q.id,
        question: q.question,
        selected: selectedMap[q.id] || [],
        custom_text: customEnabledMap[q.id] ? (customTextMap[q.id] || "").trim() : "",
      }));
      await onSubmit(data.question_id, answers, false);
    } finally {
      setSubmitting(false);
    }
  };

  const handleAdoptRecommended = async () => {
    if (!isPending || submitting) return;
    setSubmitting(true);
    try {
      const answers: UserOptionAnswer[] = data.questions.map((q) => ({
        question_id: q.id,
        question: q.question,
        selected: recommendedByQuestion[q.id] || [],
        custom_text: "",
      }));
      await onSubmit(data.question_id, answers, false);
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async () => {
    if (!isPending || submitting) return;
    setSubmitting(true);
    try {
      await onSubmit(data.question_id, [], true);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={IOS_SPRING}
      data-user-options-card={data.question_id}
      className={`surface-card overflow-hidden rounded-xl ${
        isPending ? "border-[var(--accent-border)]" : ""
      }`}
    >
      {/* Card Header */}
      <div className="flex items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--bg-rail)] px-4 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <ListChecks
            strokeWidth={1.65}
            className={`h-4 w-4 shrink-0 ${
              isPending ? "text-[var(--accent)]" : "text-[var(--ink-muted)]"
            }`}
          />
          <span className="truncate text-[13px] font-semibold text-[var(--ink)]">
            {data.title || "确认偏好选项"}
          </span>
        </div>

        {isPending ? (
          <span className="inline-flex shrink-0 items-center gap-1.5 font-mono-code text-[12px] text-[var(--accent)]">
            <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent)]" />
            <span>等待选择</span>
          </span>
        ) : data.status === "answered" ? (
          <span className="inline-flex shrink-0 items-center gap-1 text-[12px] font-medium text-[var(--ok)]">
            <Check strokeWidth={1.65} className="h-3.5 w-3.5" />
            <span>已确认</span>
          </span>
        ) : (
          <span className="inline-flex shrink-0 items-center gap-1 text-[12px] text-[var(--ink-muted)]">
            <X strokeWidth={1.65} className="h-3.5 w-3.5" />
            <span>已跳过</span>
          </span>
        )}
      </div>

      {/* Questions Body */}
      <div className="space-y-4 px-4 py-4">
        {data.questions.map((q, qi) => {
          const curPicks = isPending
            ? new Set(selectedMap[q.id] || [])
            : resolvedMap[q.id]?.selected || new Set<string>();
          const customActive = isPending
            ? Boolean(customEnabledMap[q.id])
            : Boolean(resolvedMap[q.id]?.customText);
          const customVal = isPending
            ? customTextMap[q.id] || ""
            : resolvedMap[q.id]?.customText || "";

          return (
            <div key={q.id} className="space-y-2">
              <div className="flex flex-wrap items-center gap-2 text-[13px] font-medium text-[var(--ink)]">
                <span>
                  {data.questions.length > 1 ? `${qi + 1}. ` : ""}
                  {q.question}
                </span>
                {q.multi_select && (
                  <span className="rounded border border-[var(--border)] bg-[var(--bg-rail)] px-1.5 py-0.5 text-[11px] font-normal text-[var(--ink-muted)]">
                    可多选
                  </span>
                )}
              </div>

              <div className="space-y-1.5">
                {q.options.map((opt) => {
                  const chosen = curPicks.has(opt.label);
                  return (
                    <button
                      key={opt.index}
                      type="button"
                      disabled={!isPending || submitting}
                      data-option-label={opt.label}
                      data-option-recommended={opt.recommended ? "true" : "false"}
                      onClick={() => toggleOption(q.id, opt.label, q.multi_select)}
                      className={`group flex w-full items-start gap-2.5 rounded-lg border px-3 py-2 text-left transition-colors ${
                        chosen
                          ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                          : isPending
                          ? "border-[var(--border)] bg-[var(--bg-canvas)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-rail)]"
                          : "border-[var(--border)] bg-[var(--bg-rail)]/50 opacity-65"
                      } ${isPending ? "cursor-pointer" : "cursor-default"}`}
                    >
                      {/* Number / Check indicator */}
                      <span
                        className={`mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center border font-mono-code text-[11px] font-medium transition-colors ${
                          q.multi_select ? "rounded" : "rounded-full"
                        } ${
                          chosen
                            ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                            : "border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--ink-muted)] group-hover:border-[var(--accent-border)] group-hover:text-[var(--accent)]"
                        }`}
                      >
                        {chosen ? <Check strokeWidth={2} className="h-3 w-3" /> : opt.index}
                      </span>

                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-[13px] font-medium leading-snug text-[var(--ink)]">
                            {opt.label}
                          </span>
                          {opt.recommended && (
                            <span
                              data-recommended-badge="true"
                              className="inline-flex items-center rounded border border-[var(--accent-border)] bg-[var(--accent-soft)] px-1.5 py-0.5 text-[11px] font-medium text-[var(--accent)]"
                            >
                              推荐
                            </span>
                          )}
                        </div>
                        {opt.description && (
                          <div className="mt-0.5 text-[12px] leading-relaxed text-[var(--ink-secondary)]">
                            {opt.description}
                          </div>
                        )}
                      </div>
                    </button>
                  );
                })}

                {/* Built-in "Other / Custom" row */}
                {q.allow_custom && (isPending || customActive) && (
                  <div
                    onClick={() => {
                      if (isPending && !customActive) toggleCustom(q.id, q.multi_select);
                    }}
                    className={`flex items-start gap-2.5 rounded-lg border px-3 py-2 transition-colors ${
                      customActive
                        ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                        : "border-dashed border-[var(--border-strong)] bg-[var(--bg-canvas)] hover:border-[var(--accent-border)]"
                    } ${isPending ? "cursor-pointer" : ""}`}
                  >
                    <button
                      type="button"
                      disabled={!isPending || submitting}
                      onClick={(e) => {
                        e.stopPropagation();
                        toggleCustom(q.id, q.multi_select);
                      }}
                      className={`mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center border text-[11px] transition-colors ${
                        q.multi_select ? "rounded" : "rounded-full"
                      } ${
                        customActive
                          ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                          : "border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--ink-muted)]"
                      }`}
                    >
                      {customActive ? (
                        <Check strokeWidth={2} className="h-3 w-3" />
                      ) : (
                        <PencilLine strokeWidth={1.65} className="h-3 w-3" />
                      )}
                    </button>
                    <div className="min-w-0 flex-1">
                      <div className="text-[13px] font-medium text-[var(--ink-secondary)]">
                        其他（自定义说明）
                      </div>
                      {customActive &&
                        (isPending ? (
                          <input
                            type="text"
                            autoFocus
                            value={customVal}
                            placeholder="输入自定义参数或补充要求"
                            onClick={(e) => e.stopPropagation()}
                            onChange={(e) =>
                              setCustomTextMap((prev) => ({ ...prev, [q.id]: e.target.value }))
                            }
                            onKeyDown={(e) => {
                              if (e.key === "Enter" && canSubmit) {
                                e.preventDefault();
                                handleConfirm();
                              }
                            }}
                            className="mt-1.5 h-8 w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] px-2.5 text-[13px] text-[var(--ink)] placeholder:text-[var(--ink-muted)]"
                          />
                        ) : (
                          <div className="mt-0.5 text-[13px] text-[var(--ink)]">{customVal}</div>
                        ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {/* Footer Actions / Summary */}
      {isPending ? (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border)] bg-[var(--bg-rail)] px-4 py-2.5">
          <button
            type="button"
            disabled={submitting}
            onClick={handleCancel}
            className="btn-press inline-flex h-8 items-center gap-1 rounded-lg px-2.5 text-[12px] text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)] disabled:opacity-45"
          >
            <span>跳过 / 取消</span>
          </button>

          <div className="flex items-center gap-2">
            {hasAnyRecommended && (
              <button
                type="button"
                data-btn-adopt-recommended="true"
                disabled={submitting}
                onClick={handleAdoptRecommended}
                className="btn-press inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 text-[12px] font-medium text-[var(--accent)] hover:bg-[var(--accent-soft-2)] disabled:opacity-45"
              >
                <Check strokeWidth={1.65} className="h-3.5 w-3.5" />
                <span>一键采纳推荐</span>
              </button>
            )}
            <button
              type="button"
              data-btn-submit-options="true"
              disabled={!canSubmit}
              onClick={handleConfirm}
              className="btn-primary inline-flex h-8 items-center gap-1.5 rounded-lg px-3.5 text-[12px] font-medium disabled:opacity-40"
            >
              <Send strokeWidth={1.65} className="h-3.5 w-3.5" />
              <span>{submitting ? "提交中" : "确认提交"}</span>
            </button>
          </div>
        </div>
      ) : data.summary ? (
        <div className="border-t border-[var(--border)] bg-[var(--bg-rail)] px-4 py-2 text-[12px] text-[var(--ink-secondary)]">
          已选：{data.summary}
        </div>
      ) : null}
    </motion.div>
  );
};
