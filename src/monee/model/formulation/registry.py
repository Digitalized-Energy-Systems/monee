"""Formulation registry and solve-time attachment.

Formulations are a property of the *solve*, not of the network data: the
solver backends call :func:`attach_formulations` on their internal network
copy right before model assembly. The registry maps short string keys to the
built-in bundles so a solve can be parameterised as
``solve(net, formulation="convex_miqcqp")`` without imports.

Resolution order per component (most specific wins):

1. a per-component formulation pinned via the ``formulation=`` keyword of the
   :class:`~monee.model.network.Network` builder methods,
2. the ``formulation`` argument handed to the solver,
3. the network-level choice recorded by
   :meth:`~monee.model.network.Network.apply_formulation`,
4. :data:`~monee.model.formulation.bundles.DEFAULT_SIMULATION_FORMULATION`.
"""

import warnings
from collections.abc import Sequence

from ..core import Var
from .bundles import (
    CONVEX_MIQCQP_FORMULATION,
    DEFAULT_SIMULATION_FORMULATION,
    EL_MISOCP_FORMULATION,
    EL_NLP_FORMULATION,
    EL_NONCONVEX_MIQCQP_FORMULATION,
    EL_QC_FORMULATION,
    EL_DC_FORMULATION,
    GAS_CONVEX_MIQCQP_FORMULATION,
    GAS_NLP_FORMULATION,
    GAS_NONCONVEX_MIQCQP_FORMULATION,
    HEAT_CONVEX_MILP_FORMULATION,
    HEAT_NLP_FORMULATION,
    HEAT_NONCONVEX_MIQCQP_FORMULATION,
    NONCONVEX_MIQCQP_FORMULATION,
    SMOOTH_NLP_FORMULATION,
    combine,
    make_gas_milp_pwl_formulation,
    make_heat_nonconvex_pwl_formulation,
)
from .core import NetworkFormulation

# str key -> NetworkFormulation, or a zero-arg factory returning one.
FORMULATIONS: dict = {
    "default": DEFAULT_SIMULATION_FORMULATION,
    # bundles
    "smooth_nlp": SMOOTH_NLP_FORMULATION,
    "convex_miqcqp": CONVEX_MIQCQP_FORMULATION,
    "nonconvex_miqcqp": NONCONVEX_MIQCQP_FORMULATION,
    # electricity
    "el_nlp": EL_NLP_FORMULATION,
    "el_misocp": EL_MISOCP_FORMULATION,
    "el_qc": EL_QC_FORMULATION,
    "el_dc": EL_DC_FORMULATION,
    "el_nonconvex_miqcqp": EL_NONCONVEX_MIQCQP_FORMULATION,
    # gas
    "gas_nlp": GAS_NLP_FORMULATION,
    "gas_convex_miqcqp": GAS_CONVEX_MIQCQP_FORMULATION,
    "gas_nonconvex_miqcqp": GAS_NONCONVEX_MIQCQP_FORMULATION,
    "gas_milp_pwl": make_gas_milp_pwl_formulation,
    # water / heat
    "heat_nlp": HEAT_NLP_FORMULATION,
    "heat_convex_milp": HEAT_CONVEX_MILP_FORMULATION,
    "heat_nonconvex_miqcqp": HEAT_NONCONVEX_MIQCQP_FORMULATION,
    "heat_nonconvex_pwl": make_heat_nonconvex_pwl_formulation,
}


def register_formulation(key: str, formulation) -> None:
    """Register *formulation* (a :class:`NetworkFormulation` or a zero-arg
    factory returning one) under *key* for use as a solve-time shortcut."""
    FORMULATIONS[key] = formulation


def resolve_formulation(spec) -> NetworkFormulation | None:
    """Resolve a formulation spec into a single :class:`NetworkFormulation`.

    Accepts ``None`` (no solver-level formulation), a registry key string, a
    :class:`NetworkFormulation`, or a sequence of either - sequences are
    merged left to right via :func:`~monee.model.formulation.bundles.combine`
    (later entries win on type collisions), e.g.
    ``("smooth_nlp", EL_MISOCP_FORMULATION)``.
    """
    if spec is None:
        return None
    if isinstance(spec, NetworkFormulation):
        return spec
    if isinstance(spec, str):
        try:
            entry = FORMULATIONS[spec]
        except KeyError:
            raise KeyError(
                f"Unknown formulation key {spec!r}. Registered keys: "
                f"{sorted(FORMULATIONS)}"
            ) from None
        return entry() if callable(entry) else entry
    if isinstance(spec, Sequence):
        return combine(*[resolve_formulation(item) for item in spec])
    raise TypeError(
        "formulation must be None, a registry key, a NetworkFormulation or a "
        f"sequence of those, got {type(spec).__name__}"
    )


_INTEGRALITY_CLASSES: frozenset | None = None


def _integrality_classes() -> frozenset:
    """Formulation classes whose equations need their integer Vars enforced.

    Derived from the MILP/MIQCQP bundles minus everything the binary-free NLP
    bundles also use, so a formulation shared by both families never counts.
    """
    global _INTEGRALITY_CLASSES
    if _INTEGRALITY_CLASSES is None:
        discrete = {
            type(f)
            for bundle in (
                CONVEX_MIQCQP_FORMULATION,
                NONCONVEX_MIQCQP_FORMULATION,
                GAS_CONVEX_MIQCQP_FORMULATION,
                GAS_NONCONVEX_MIQCQP_FORMULATION,
                EL_MISOCP_FORMULATION,
                EL_NONCONVEX_MIQCQP_FORMULATION,
                HEAT_CONVEX_MILP_FORMULATION,
                HEAT_NONCONVEX_MIQCQP_FORMULATION,
                make_gas_milp_pwl_formulation(),
                make_heat_nonconvex_pwl_formulation(),
            )
            for _, f in bundle.items()
        }
        smooth = {
            type(f)
            for bundle in (
                SMOOTH_NLP_FORMULATION,
                EL_NLP_FORMULATION,
                GAS_NLP_FORMULATION,
                HEAT_NLP_FORMULATION,
            )
            for _, f in bundle.items()
        }
        _INTEGRALITY_CLASSES = frozenset(discrete - smooth)
    return _INTEGRALITY_CLASSES


def _integrality_pinned(component) -> bool:
    """True when the component's discrete formulation pins its integer
    ``direction`` through its own equality constraints, so a continuous
    relaxation changes nothing: active heat exchangers always pin the flow
    direction, and a unidirectional :class:`~monee.model.branch.WaterPipe`
    under the bilinear Darcy-Weisbach formulation adds ``direction == 0``.
    The relaxation warning still fires for any discrete formulation that
    leaves a direction binary free (bidirectional water pipes, gas pipes)."""
    from .milp.heat import FixedFlowHeatExchangerFormulation
    from .miqcqp.nonconvex.heat import BilinearDarcyWeisbachBranchFormulation

    f = component.formulation
    if isinstance(f, FixedFlowHeatExchangerFormulation):
        return True
    return type(f) is BilinearDarcyWeisbachBranchFormulation and bool(
        getattr(component.model, "unidirectional", False)
    )


def warn_relaxed_integrality(network, backend_name: str = "the selected back-end"):
    """Warn about components whose formulation needs integrality *backend_name*
    cannot enforce, and return them.

    A continuous back-end (CasADi/IPOPT, GEKKO's IPOPT default) treats an
    integer Var as continuous, so a MILP/MIQCQP formulation silently converges
    on a fractional ``direction`` - a physically meaningless blend of both flow
    directions reported as a successful solve. Components whose direction is
    pinned by the formulation itself (see :func:`_integrality_pinned`) have
    nothing to relax and are not reported.
    """
    discrete = _integrality_classes()
    affected = [
        component
        for component in network.all_components()
        if type(component.formulation) in discrete
        and not _integrality_pinned(component)
    ]
    if affected:
        named = ", ".join(
            f"{type(c.model).__name__}({getattr(c, 'id', '?')})" for c in affected[:5]
        )
        more = f" and {len(affected) - 5} more" if len(affected) > 5 else ""
        warnings.warn(
            f"{backend_name} relaxes integer variables, but {len(affected)} "
            f"component(s) carry a formulation that needs them enforced: "
            f"{named}{more}. Results can be physically meaningless (fractional "
            "flow directions). Solve with a MIQCQP/MINLP back-end (e.g. "
            "solver='scip' or 'gurobi') or pass a binary-free formulation "
            "(e.g. formulation='smooth_nlp' / 'heat_nlp' / 'gas_nlp').",
            stacklevel=2,
        )
    return affected


def declare_vars(formulation, model, simulation: bool = False, grid=None) -> None:
    """``formulation.ensure_var``, then put back the values a previous solve
    persisted (``_solved_values``, see :func:`monee.solver.core.persist_solution`)
    into every Var it declared or re-seeded: it does so at fixed seeds on every
    solve, which would leave a warm start inconsistent. Vars it left alone keep
    their own value, so data written into them is never overridden."""
    # Holding the Vars keeps a replaced one alive, so its id cannot be reused.
    before = {
        id(v): (v, v.value) for v in model.__dict__.values() if isinstance(v, Var)
    }
    formulation.ensure_var(model, simulation=simulation, grid=grid)
    solved = getattr(model, "_solved_values", None)
    if not solved:
        return
    for key, val in model.__dict__.items():
        if not isinstance(val, Var) or key not in solved:
            continue
        held = before.get(id(val))
        if held is None or held[1] != val.value:
            val.value = solved[key]


def attach_formulations(
    network,
    formulation=None,
    simulation: bool = False,
    supports_integrality: bool = True,
) -> None:
    """Attach the effective formulation to every component of *network* and
    declare its variables (``ensure_var``).

    Called by the solver backends on their internal network copy, after
    extension ``prepare()`` and before problem application / variable
    injection. *formulation* is any spec accepted by
    :func:`resolve_formulation`; it overrides the network-level
    ``apply_formulation`` choice but not per-component pinned formulations.
    Back-ends that cannot enforce integrality pass
    ``supports_integrality=False`` to get :func:`warn_relaxed_integrality`.
    """
    solver_nf = resolve_formulation(formulation)

    for component in network.all_components():
        effective = None
        if getattr(component, "formulation_pinned", False):
            effective = component.formulation
        if effective is None and solver_nf is not None:
            effective = solver_nf.lookup(component.model, component.grid)
        if effective is None:
            effective = network.lookup_formulation(component.model, component.grid)
        if effective is None:
            # Manually assigned (component.formulation = ...) or left over from
            # a previous attach when re-solving a solver result network.
            effective = component.formulation
        if effective is None:
            effective = DEFAULT_SIMULATION_FORMULATION.lookup(
                component.model, component.grid
            )
        component.formulation = effective
        if effective is not None:
            declare_vars(
                effective, component.model, simulation=simulation, grid=component.grid
            )
    if not supports_integrality:
        warn_relaxed_integrality(network)
