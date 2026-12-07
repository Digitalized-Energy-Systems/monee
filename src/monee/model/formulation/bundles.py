"""Sector formulation constants and sector-complete network bundles.

Per-sector building blocks follow ``<SECTOR>_<CLASS>_FORMULATION``; the
network-wide bundles cover all three sectors with one consistent
optimization class:

* :data:`SMOOTH_NLP_FORMULATION` - smooth non-convex NLP (IPOPT/APOPT):
  polar AC + smooth Weymouth + smooth Darcy-Weisbach.
* :data:`CONVEX_MIQCQP_FORMULATION` - convex relaxations a MISOCP/MIQCQP
  solver can certify: branch-flow MISOCP + epigraph-relaxed Weymouth +
  McCormick district heating (incl. convex heat-exchanger variants).
* :data:`NONCONVEX_MIQCQP_FORMULATION` - quadratic models for global solvers
  (SCIP, Gurobi): exact branch flow + exact Weymouth + bilinear
  Darcy-Weisbach, whose hydraulics are epigraph-relaxed (restored exactly on
  tree islands after the solve, see
  :func:`~monee.model.formulation.miqcqp.nonconvex.heat.restore_exact_heat_pressures`).
* :data:`DEFAULT_SIMULATION_FORMULATION` - the deliberate hybrid
  :class:`~monee.model.network.Network` applies by default (polar-AC NLP +
  relaxed Weymouth + bilinear Darcy-Weisbach; continuous backends swap the gas
  part for the smooth Weymouth, which needs no binary).
"""

from monee.model.branch import (
    GasPipe,
    GenericPowerBranch,
    HeatExchanger,
    PassiveHeatExchanger,
    WaterPipe,
)
from monee.model.child import PowerShunt
from monee.model.core import ChildModel
from monee.model.grid import GasGrid, PowerGrid, WaterGrid
from monee.model.node import Bus, Junction

from .common import GasNodeFormulation, WaterNodeFormulation
from .core import NetworkFormulation
from .milp.gas import PwlWeymouthBranchFormulation
from .milp.heat import (
    FixedFlowHeatExchangerFormulation,
    McCormickHeatBranchFormulation,
    McCormickHeatExchangerFormulation,
    McCormickHeatNodeFormulation,
    McCormickPassiveHeatExchangerFormulation,
)
from .miqcqp.convex.el import (
    MISOCPElectricityBranchFormulation,
    MISOCPElectricityNodeFormulation,
    MISOCPShuntFormulation,
)
from .miqcqp.convex.gas import RelaxedWeymouthBranchFormulation
from .miqcqp.nonconvex.el import (
    ExactBranchFlowBranchFormulation,
    ExactBranchFlowNodeFormulation,
)
from .miqcqp.nonconvex.gas import ExactWeymouthBranchFormulation
from .miqcqp.nonconvex.heat import (
    BilinearDarcyWeisbachBranchFormulation,
    BilinearPassiveHeatExchangerFormulation,
    PwlDarcyWeisbachBranchFormulation,
)
from .nlp.el import (
    AcPolarNlpBranchFormulation,
    AcPolarNlpNodeFormulation,
    AcPolarNlpShuntFormulation,
)
from .nlp.gas import SmoothWeymouthBranchFormulation
from .nlp.heat import (
    SmoothDarcyWeisbachBranchFormulation,
    SmoothHeatExchangerFormulation,
    SmoothPassiveHeatExchangerFormulation,
)
from .quadratic_convex.cq_with_switch import (
    QCElectricityBranchFormulation,
    QCElectricityNodeFormulation,
)
from .quadratic_convex.qc_mixed_int import (MIQCBranchFormulation, MIQCNodeFormulation)
from .linear.DC import (
    DcLinearBranchFormulation,
    DcLinearChildFormulation,
    DcLinearNodeFormulation,
    DcLinearShuntFormulation,
)

def combine(*network_formulations: NetworkFormulation) -> NetworkFormulation:
    """Merge per-sector :class:`NetworkFormulation` objects into one apply.
    Later arguments win on type collisions."""
    branch, node, child, compound = {}, {}, {}, {}
    for nf in network_formulations:
        branch.update(nf.branch_type_to_formulations)
        node.update(nf.node_type_to_formulations)
        child.update(nf.child_type_to_formulations)
        compound.update(nf.compound_type_to_formulations)
    return NetworkFormulation(
        branch_type_to_formulations=branch,
        node_type_to_formulations=node,
        child_type_to_formulations=child,
        compound_type_to_formulations=compound,
    )


# ---------------------------------------------------------------------------
# Electricity
# ---------------------------------------------------------------------------

# Single AC formulation for both modes. Under a simulation solve the node
# formulation's ``ensure_var(simulation=True)`` demotes vm_pu_squared to a
# PostProcess report (no solver variable), removing the phantom DOF so an
# IMODE=1 square solve is feasible; the optimization solve keeps it.
EL_NLP_FORMULATION = NetworkFormulation(
    branch_type_to_formulations={GenericPowerBranch: AcPolarNlpBranchFormulation()},
    node_type_to_formulations={Bus: AcPolarNlpNodeFormulation()},
    child_type_to_formulations={PowerShunt: AcPolarNlpShuntFormulation()},
)

EL_MISOCP_FORMULATION = NetworkFormulation(
    branch_type_to_formulations={
        GenericPowerBranch: MISOCPElectricityBranchFormulation()
    },
    node_type_to_formulations={Bus: MISOCPElectricityNodeFormulation()},
    child_type_to_formulations={PowerShunt: MISOCPShuntFormulation()},
)

EL_NONCONVEX_MIQCQP_FORMULATION = NetworkFormulation(
    branch_type_to_formulations={
        GenericPowerBranch: ExactBranchFlowBranchFormulation()
    },
    node_type_to_formulations={Bus: ExactBranchFlowNodeFormulation()},
    child_type_to_formulations={PowerShunt: MISOCPShuntFormulation()},
)

EL_QC_FORMULATION = NetworkFormulation(
    branch_type_to_formulations={
        GenericPowerBranch: QCElectricityBranchFormulation()
    },
    node_type_to_formulations={Bus: QCElectricityNodeFormulation()},
)

EL_MIQC_FORMULATION = NetworkFormulation(
    branch_type_to_formulations={
        GenericPowerBranch: MIQCBranchFormulation()
    },
    node_type_to_formulations={Bus: MIQCNodeFormulation()},
)

# Lossless linear DC power flow (MATPOWER manual v8.1, Sect. 3.7): active
# power and bus angles only, |V| = 1 p.u., no reactive power. An LP.
EL_DC_FORMULATION = NetworkFormulation(
    branch_type_to_formulations={
        GenericPowerBranch: DcLinearBranchFormulation()
    },
    node_type_to_formulations={Bus: DcLinearNodeFormulation()},
    # Order matters: on multiple matches the last registration wins, so the
    # shunt-specific formulation must come after the generic power-grid child.
    child_type_to_formulations={
        (ChildModel, PowerGrid): DcLinearChildFormulation(),
        PowerShunt: DcLinearShuntFormulation(),
    },
)

# ---------------------------------------------------------------------------
# Gas
# ---------------------------------------------------------------------------

GAS_CONVEX_MIQCQP_FORMULATION = NetworkFormulation(
    branch_type_to_formulations={
        GasPipe: RelaxedWeymouthBranchFormulation(),
    },
    node_type_to_formulations={(Junction, GasGrid): GasNodeFormulation()},
)

GAS_NONCONVEX_MIQCQP_FORMULATION = NetworkFormulation(
    branch_type_to_formulations={
        GasPipe: ExactWeymouthBranchFormulation(),
    },
    node_type_to_formulations={(Junction, GasGrid): GasNodeFormulation()},
)


def make_gas_milp_pwl_formulation(n_breakpoints: int = 12) -> NetworkFormulation:
    r"""Variable-friction Weymouth via per-pipe PWL of :math:`\varphi(m) = friction(Re(m)) \cdot m^2`.

    Opt-in alternative to :data:`GAS_CONVEX_MIQCQP_FORMULATION` for networks
    where laminar-regime accuracy matters (``Re < 2300`` on lightly-loaded
    pipes). See
    :class:`monee.model.formulation.milp.gas.PwlWeymouthBranchFormulation`
    for details and trade-offs.
    """
    return NetworkFormulation(
        branch_type_to_formulations={
            GasPipe: PwlWeymouthBranchFormulation(n_breakpoints=n_breakpoints),
        },
        node_type_to_formulations={(Junction, GasGrid): GasNodeFormulation()},
    )


def make_gas_nlp_formulation(
    friction_model: str = "constant",
    smoothing_eps: float = 1e-3,
) -> NetworkFormulation:
    """Pure-NLP Weymouth gas formulation for GEKKO IPOPT/APOPT.

    Binary-free (no ``direction`` switch), numerically smooth signed pressure
    drop. ``friction_model`` selects ``"constant"`` / ``"pwl"`` / ``"nonlinear"``
    friction. Opt-in alternative to :data:`GAS_CONVEX_MIQCQP_FORMULATION` for
    full-MES solves where the MISOCP-shaped default stalls IPOPT.
    """
    return NetworkFormulation(
        branch_type_to_formulations={
            GasPipe: SmoothWeymouthBranchFormulation(
                friction_model=friction_model,
                smoothing_eps=smoothing_eps,
            ),
        },
        node_type_to_formulations={(Junction, GasGrid): GasNodeFormulation()},
    )


GAS_NLP_FORMULATION = make_gas_nlp_formulation()


# ---------------------------------------------------------------------------
# Water / heat
# ---------------------------------------------------------------------------


def make_heat_nonconvex_miqcqp_formulation(
    segment_length_m: float | None = None,
) -> NetworkFormulation:
    """Bilinear Darcy-Weisbach water/heat formulation (the default MIQCQP heat
    bundle). ``segment_length_m`` applies the insulation loss to equal cells of
    at most that length, which brings the outlet temperature towards the exact
    exponential law at low flow
    (:func:`~monee.model.formulation.common.pipe_attenuation_eqs`)."""
    return NetworkFormulation(
        branch_type_to_formulations={
            WaterPipe: BilinearDarcyWeisbachBranchFormulation(
                segment_length_m=segment_length_m
            ),
            HeatExchanger: FixedFlowHeatExchangerFormulation(),
            PassiveHeatExchanger: BilinearPassiveHeatExchangerFormulation(),
        },
        node_type_to_formulations={(Junction, WaterGrid): WaterNodeFormulation()},
    )


HEAT_NONCONVEX_MIQCQP_FORMULATION = make_heat_nonconvex_miqcqp_formulation()


def make_heat_nonconvex_pwl_formulation(
    n_breakpoints: int = 12,
    segment_length_m: float | None = None,
) -> NetworkFormulation:
    r"""Variable-friction Darcy-Weisbach via per-pipe PWL of :math:`\varphi(m)`.

    Opt-in alternative to :data:`HEAT_NONCONVEX_MIQCQP_FORMULATION` for
    laminar-heavy networks (Re < 2300); the default's asymptotic shortcut
    under-estimates pressure drop there. HeatExchanger formulations are
    unaffected. ``segment_length_m`` as in
    :func:`make_heat_nonconvex_miqcqp_formulation`.
    """
    return NetworkFormulation(
        branch_type_to_formulations={
            WaterPipe: PwlDarcyWeisbachBranchFormulation(
                n_breakpoints=n_breakpoints, segment_length_m=segment_length_m
            ),
            HeatExchanger: FixedFlowHeatExchangerFormulation(),
            PassiveHeatExchanger: BilinearPassiveHeatExchangerFormulation(),
        },
        node_type_to_formulations={(Junction, WaterGrid): WaterNodeFormulation()},
    )


def make_heat_convex_milp_formulation(
    num_partitions: int = 1,
    include_heat_exchangers: bool = True,
) -> NetworkFormulation:
    """McCormick district-heating relaxation: LP for ``num_partitions == 1``,
    piecewise MILP above. Raise the partition count only when
    :func:`~monee.model.formulation.milp.heat.mccormick_dhs_gap_bound_k` shows
    the LP corner is non-physical on the network at hand.

    ``include_heat_exchangers`` also maps the active/passive heat exchangers
    to their convex variants so the sector has no non-convex fallback; disable
    it to reproduce the legacy pipes-only McCormick apply.
    """
    branch_map = {
        WaterPipe: McCormickHeatBranchFormulation(num_partitions=num_partitions),
    }
    if include_heat_exchangers:
        branch_map[HeatExchanger] = McCormickHeatExchangerFormulation()
        branch_map[PassiveHeatExchanger] = McCormickPassiveHeatExchangerFormulation(
            num_partitions=num_partitions
        )
    return NetworkFormulation(
        branch_type_to_formulations=branch_map,
        node_type_to_formulations={
            (Junction, WaterGrid): McCormickHeatNodeFormulation(
                num_partitions=num_partitions
            ),
        },
    )


HEAT_CONVEX_MILP_FORMULATION = make_heat_convex_milp_formulation(num_partitions=1)


def make_heat_nlp_formulation(
    friction_model: str = "constant",
    smoothing_eps: float = 1e-3,
    heat_loss: str = "rational",
    segment_length_m: float | None = None,
) -> NetworkFormulation:
    """Pure-NLP Darcy-Weisbach water/heat formulation for GEKKO IPOPT/APOPT.

    Binary-free smooth signed flow, smooth temperature upwinding and an active /
    passive heat-exchanger pair with their ``direction`` binaries removed.
    ``friction_model`` selects ``"constant"`` / ``"pwl"`` / ``"nonlinear"``;
    ``heat_loss="exact"`` and ``segment_length_m`` select the pipe loss law
    (:class:`~monee.model.formulation.nlp.heat.SmoothDarcyWeisbachBranchFormulation`).
    Opt-in alternative to :data:`HEAT_NONCONVEX_MIQCQP_FORMULATION`.
    """
    return NetworkFormulation(
        branch_type_to_formulations={
            WaterPipe: SmoothDarcyWeisbachBranchFormulation(
                friction_model=friction_model,
                smoothing_eps=smoothing_eps,
                heat_loss=heat_loss,
                segment_length_m=segment_length_m,
            ),
            HeatExchanger: SmoothHeatExchangerFormulation(),
            PassiveHeatExchanger: SmoothPassiveHeatExchangerFormulation(
                friction_model=friction_model,
                smoothing_eps=smoothing_eps,
            ),
        },
        node_type_to_formulations={(Junction, WaterGrid): WaterNodeFormulation()},
    )


HEAT_NLP_FORMULATION = make_heat_nlp_formulation()


# ---------------------------------------------------------------------------
# Sector-complete bundles
# ---------------------------------------------------------------------------


def make_smooth_nlp_formulation(friction_model: str = "constant"):
    """Combined polar-AC + smooth gas + smooth heat formulation in one apply.

    Pure-NLP across all three carriers. Solve with ``run_energy_flow`` for a
    fast square steady-state simulation (GEKKO IMODE=1, falls back to IMODE=3 if
    not square), or pass an optimization problem for an IMODE=3 optimize. The
    simulation squaring (phantom-var pinning, flow-limit drop, vm_pu_squared
    demotion) is applied by the solver from its ``simulation`` flag - there is
    no separate simulation formulation."""
    return combine(
        EL_NLP_FORMULATION,
        make_gas_nlp_formulation(friction_model),
        make_heat_nlp_formulation(friction_model),
    )


"""
Full NLP Formulation, specialized to use with IPOPT.

Electricity Full AC
Gas Full Weymouth with constant friction model
Heat Full Non-Convex bilinear heat model
"""
SMOOTH_NLP_FORMULATION = make_smooth_nlp_formulation()


def make_convex_miqcqp_formulation(num_partitions: int = 1) -> NetworkFormulation:
    """Convex MIQCQP across all three carriers: branch-flow MISOCP electricity,
    epigraph-relaxed Weymouth gas and McCormick district heating (incl. the
    convex heat-exchanger variants). Every constraint is certifiable by a
    convex MIQCQP/MISOCP solver; solutions are relaxation optima - check the
    documented gap bounds where exactness matters."""
    return combine(
        EL_MISOCP_FORMULATION,
        GAS_CONVEX_MIQCQP_FORMULATION,
        make_heat_convex_milp_formulation(num_partitions=num_partitions),
    )


"""
Convex MIQCQP formulation

Uses MISOCP relaxation for electricity, convex weymouth relaxation, and
McCormick-Heat relaxation (MILP)
"""
CONVEX_MIQCQP_FORMULATION = make_convex_miqcqp_formulation()

"""
Nonconvex MIQCQP formulation

Quadratic models for global MIQCQP solvers (SCIP, Gurobi), no trigonometric
terms. Electricity and gas are exact; the heat hydraulics are epigraph-relaxed
and restored exactly only on tree islands, meshed ones are reported.
"""
NONCONVEX_MIQCQP_FORMULATION = combine(
    EL_NONCONVEX_MIQCQP_FORMULATION,
    GAS_NONCONVEX_MIQCQP_FORMULATION,
    HEAT_NONCONVEX_MIQCQP_FORMULATION,
)

"""
EL NLP
GAS CONVEX MIQCQP
HEAT NONConvex MIQCQP

The epigraph-relaxed gas part needs a solver that enforces its ``direction``
binary. Continuous backends substitute the binary-free smooth Weymouth (see
:func:`monee.solver.casadi.CasADiSolver.solve`); the bundle keeps the
MIQCQP-shaped form so a default solve stays writable for MIP backends.
"""
DEFAULT_SIMULATION_FORMULATION = combine(
    EL_NLP_FORMULATION,
    GAS_CONVEX_MIQCQP_FORMULATION,
    HEAT_NONCONVEX_MIQCQP_FORMULATION,
)

"""
Binary-free substitutes a continuous back-end swaps in for branches that
still carry the untouched MIQCQP-shaped defaults (smooth Weymouth for gas,
smooth Darcy-Weisbach and heat exchangers for water/heat). Applied only to
default formulations - never to a pinned, solver-requested or network-level
choice (see monee.solver.casadi._substitute_relaxed_defaults).
"""
SMOOTH_SUBSTITUTE_FORMULATION = combine(
    GAS_NLP_FORMULATION,
    HEAT_NLP_FORMULATION,
)
