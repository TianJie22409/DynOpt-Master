"""DynOpt-Master 确定性六维校验引擎包（覆盖全 6 大领域硬门禁）。"""

from dynopt.verifiers.checks import (
    CompiledProblem,
    DynamicsCheckOutput,
    check_dynamics_and_constraints,
    check_hjb_hji_residual,
    check_invariants_and_bc,
    check_mfg_coupled_equilibrium,
    check_nash_exploitability,
    check_neural_operator_generalization,
    check_pde_control_kkt,
    check_stochastic_bsde_shjb,
    check_symbolic_consistency,
    compile_problem,
    load_policy_evaluator,
)
from dynopt.verifiers.engine import DeterministicVerifier, VerifierThresholds
from dynopt.verifiers.tools import (
    get_default_verifier_runs_dir,
    set_default_verifier_runs_dir,
    verify_solution_artifacts,
)

__all__ = [
    "CompiledProblem",
    "DynamicsCheckOutput",
    "compile_problem",
    "load_policy_evaluator",
    "check_symbolic_consistency",
    "check_dynamics_and_constraints",
    "check_invariants_and_bc",
    "check_hjb_hji_residual",
    "check_nash_exploitability",
    "check_pde_control_kkt",
    "check_stochastic_bsde_shjb",
    "check_mfg_coupled_equilibrium",
    "check_neural_operator_generalization",
    "VerifierThresholds",
    "DeterministicVerifier",
    "set_default_verifier_runs_dir",
    "get_default_verifier_runs_dir",
    "verify_solution_artifacts",
]
