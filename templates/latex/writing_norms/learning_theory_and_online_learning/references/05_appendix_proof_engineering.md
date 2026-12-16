# 附录证明工程细则（learning_theory_and_online_learning）

附录是第七类论文最厚重、最容易在评审中被逐行挑错的部分。写得杂乱无章的附录会直接导致审稿人拒稿，因此必须严格执行以下四项附录工程规范：

## 一、铁律 1：附录开头必给 `Contents of Appendix` 目录/组织段

在 `\appendix` 开头第一屏直接列出全附录结构清单，逐条写明 `Appendix A` 到 `Appendix Z` 每一节分别证哪条定理或哪个辅助工具。
- 库内标杆范例（《Online Convex Optimization with a Separation Oracle》）：单设 `"Contents of Appendix"` 小节，逐条列出 Appendix C、Appendix D、Appendix E 及其各自所证的定理与辅助引理。

## 二、铁律 2：每一附录节标题严格写清“所证对象”并给节首归约导读

严禁使用 `"Appendix A. Additional Proofs"` 或 `"Appendix B. Technical Lemmas"` 这类模糊标题！每一节必须同时具备：
1. 精确指向所证对象的节标题；
2. 节首 2 到 3 句归约导读，交代本节如何从前置小引理一步步合成最终定理。
- 库内直接标杆（《Online Convex Optimization with a Separation Oracle》）：
  > Appendix E. OCO Analysis: Proof of Theorem 4.1.
  > This appendix provides the proof of Theorem 4.1. We begin in Appendix E.1 by proving the main reduction result in Lemma 4.1, which bounds the instantaneous regret ... In Appendix E.2 we establish the self-concordant barrier stability estimate ... Finally, in Appendix E.3, we present the complete proof of Theorem 4.1.

## 三、铁律 3：常规计算一句带过但必须指明精确去处

对于繁琐但标准的代数化简、集中不等式应用或常规求导，允许在主证明中一句话收束，但必须给出**精确的附录节号与引理号**，绝不能含糊写 “by straightforward calculation” 了事：
- 库内标杆范例（《Reconstructing weighted voting schemes from partial information about their power indices》）：
  > The proofs of Lemma 47 and Lemma 48 are a sequence of routine calculations and are given in Appendix I.

## 四、铁律 4：跨正文与附录的编号连续性与精准互指

1. 引理编号跨正文与附录连续（或清晰采用带节前缀如 `Lemma E.1` 且全文唯一），严禁正文和附录同时出现两个不同的 `Lemma 1`。
2. 附录中重述被证定理时使用 `restatable`（`thmtools`）或明确标注 `"Proof of Theorem 4.1 (restated from Section 3)"`，避免编号漂移。
3. 所有不等式推导每一步的依据（Cauchy-Schwarz、Azuma-Hoeffding、Assumption 2、Lemma E.1）用 `\stackrel{(a)}{\le}` 或行间注释标清，确保审稿人零阻力复核。
4. 全文证明结束符（QED `\qed` / `\blacksquare`）保持完全一致。
