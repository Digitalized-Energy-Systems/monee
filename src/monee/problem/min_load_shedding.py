"""Minimal load shedding optimisation for multi-energy grids.

Minimises total unserved energy across electrical, gas, and thermal carriers
(single- or multi-period).
"""

import functools
import logging
import math
import warnings

from monee.model.branch import (
    GenericPowerBranch,
    HeatExchanger,
    HeatExchangerGenerator,
    HeatExchangerLoad,
    PassiveHeatExchanger,
    PassiveHeatExchangerGenerator,
    PassiveHeatExchangerLoad,
    hx_is_consuming,
    hx_is_generating,
)
from monee.model.child import (
    ExtHydrGrid,
    ExtPowerGrid,
    HeatGenerator,
    HeatLoad,
    PowerGenerator,
    PowerLoad,
    Sink,
    Source,
)
from monee.model.core import Var, upper, value
from monee.model.grid import (
    DEFAULT_GAS_HHV_KWH_PER_KG,
    KGPS_KWHPERKG_TO_MW,
    GasGrid,
    WaterGrid,
)
from monee.model.multi import (
    CHPControlNode,
    CHPHGControlNode,
    GasToHeatControlNode,
    GasToHeatHG,
    GasToPower,
    PowerToGas,
    PowerToHeatControlNode,
    PowerToHeatHG,
    SubHE,
)
from monee.model.node import Junction
from monee.problem.core import (
    REGULATION_ATTR,
    Constraints,
    Objectives,
    OptimizationProblem,
    _counterpart,
    nan_to_zero,
)
from monee.problem.utils import (
    bound_water_slack_heat,
    cp_input_rated_mw,
    line_loading_limit,
    make_node_var_bounds_hook,
    make_vm_bounds_hook,
    make_water_temperature_bounds_hook,
)

WEIGHT_DEMAND = 1e3
WEIGHT_GENERATOR = 0.1
# 10x weaker than the demand-shed cost so ties prefer self-sufficiency.
EXT_SLACK_WEIGHT_RATIO = 0.1

# Fallback HHV (kWh/kg) for Sink/Source on a grid without higher_heating_value_kwh_per_kg.
_HHV_DEFAULT = DEFAULT_GAS_HHV_KWH_PER_KG

# Types that participate in the load-shedding objective.
_DEMAND_TYPES = (
    PowerLoad,
    HeatLoad,
    HeatExchangerLoad,
    PassiveHeatExchangerLoad,
    Sink,
)
_GENERATOR_TYPES = (
    PowerGenerator,
    HeatGenerator,
    HeatExchangerGenerator,
    PassiveHeatExchangerGenerator,
    Source,
)
# HE types for the objective; SubHE is excluded via exact type() checks.
_HE_OBJECTIVE_TYPES = (
    HeatExchangerLoad,
    HeatExchangerGenerator,
    PassiveHeatExchanger,
    PassiveHeatExchangerLoad,
    PassiveHeatExchangerGenerator,
)
# Coupling-point models (control nodes + branch HG variants).  When the
# load-shedding problem is constructed with ``include_coupling_points=True``
# every CP regulation cut is penalised at the demand weight, scaled by the
# CP's nameplate input MW.
_COUPLING_POINT_TYPES = (
    CHPControlNode,
    CHPHGControlNode,
    GasToHeatControlNode,
    PowerToHeatControlNode,
    GasToPower,
    PowerToGas,
    PowerToHeatHG,
    GasToHeatHG,
)


def _is_consuming_demand(model):
    """True for the demand-class models a ``weight_for_load`` callback applies
    to. HX branches count only when their setpoint marks them as consuming;
    generating HXs keep the generator weighting path."""
    if isinstance(model, (HeatExchanger, PassiveHeatExchanger)):
        return hx_is_consuming(model)
    return isinstance(model, _DEMAND_TYPES)


def _gas_mw_factor(grid):
    """Return ``KGPS_KWHPERKG_TO_MW * HHV`` (kg/s -> MW); falls back to :data:`_HHV_DEFAULT`."""
    hhv = getattr(grid, "higher_heating_value_kwh_per_kg", _HHV_DEFAULT)
    return KGPS_KWHPERKG_TO_MW * hhv


_SQRT_3 = math.sqrt(3.0)

# Shed-headroom detector thresholds: shed below 1e-4 MW-eq is solver noise
# (mirrors _SERVED_ABS_TOL in monee.solver.core); a slack within 1e-6 of its
# import bound counts as binding.
_SHED_HEADROOM_TOL_MW = 1e-4
_SLACK_AT_BOUND_TOL = 1e-6
_MAX_NAMED_SHED_LOADS = 5

_CARRIER_LABEL = {"el": "power", "gas": "gas", "heat": "heat"}
_SLACK_UNIT = {"el": "MW", "gas": "kg/s", "heat": "kg/s"}


def _finite(v):
    v = value(v)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v):
        return None
    return float(v)


def _component_shed(component):
    """``(carrier, shed_mw)`` for an active load component, ``None`` otherwise.

    Mirrors the accounting of ``GeneralResiliencePerformanceMetric.calc`` for
    active loads: regulated childs at ``upper - value * regulation``, consuming
    heat exchangers at the setpoint-to-duty gap, gas Sinks HHV-converted.
    """
    model = component.model
    reg = _finite(getattr(model, "regulation", 1))
    if reg is None:
        reg = 1.0
    if isinstance(model, PowerLoad):
        return _tagged_gap("el", _regulated_gap(model.p_mw, reg))
    if isinstance(model, HeatLoad):
        return _tagged_gap("heat", _regulated_gap(model.q_mw_heat, reg))
    if isinstance(model, Sink):
        return _sink_shed(component, model, reg)
    if hx_is_consuming(model):
        return _consuming_hx_shed(model)
    return None


def _regulated_gap(var, reg):
    v = _finite(var)
    if v is None:
        return None
    return upper(var) - v * reg


def _tagged_gap(carrier, gap):
    if gap is None:
        return None
    return carrier, gap


def _sink_shed(component, model, reg):
    grid = getattr(component, "grid", None)
    if not isinstance(grid, GasGrid):
        return None
    gap_kgs = _regulated_gap(model.mass_flow_kgs, reg)
    if gap_kgs is None:
        return None
    return "gas", gap_kgs * _gas_mw_factor(grid)


def _consuming_hx_shed(model):
    q_set = _finite(getattr(model, "q_mw_set", None))
    q = _finite(getattr(model, "q_mw", None))
    if q_set is None or q is None:
        return None
    return "heat", q_set - q


def _slack_import_headroom(component):
    """``(carrier, headroom)`` of an ext-grid slack in native units (MW resp.
    kg/s), measured toward the import bound (load convention: import is
    negative, so headroom is ``value - lower_bound``); ``inf`` when unbounded."""
    model = component.model
    if isinstance(model, ExtPowerGrid):
        carrier, var = "el", model.p_mw
    elif isinstance(model, ExtHydrGrid):
        grid = getattr(component, "grid", None)
        if isinstance(grid, GasGrid):
            carrier = "gas"
        elif isinstance(grid, WaterGrid):
            carrier = "heat"
        else:
            return None
        var = model.mass_flow_kgs
    else:
        return None
    v = _finite(var)
    if v is None:
        return None
    lo = var.min if type(var) is Var else None
    if lo is None or math.isinf(lo):
        return carrier, math.inf
    return carrier, v - float(lo)


def _island_of_node(network) -> dict:
    """``{node id: island index}`` over the active topology: a branch only
    connects its two nodes when the branch and both of its nodes are active
    and not ignored."""
    import networkx as nx

    graph = network.graph
    active = nx.Graph()
    active.add_nodes_from(graph.nodes)
    for u, v, data in graph.edges(data=True):
        branch = data.get("internal_branch")
        if branch is None or not branch.active or branch.ignored:
            continue
        if any(
            not graph.nodes[n]["internal_node"].active
            or graph.nodes[n]["internal_node"].ignored
            for n in (u, v)
        ):
            continue
        active.add_edge(u, v)
    return {
        node: index
        for index, island in enumerate(nx.connected_components(active))
        for node in island
    }


def _island_key(component, islands):
    node_id = getattr(component, "node_id", None)
    if node_id is None:
        node_id = getattr(component, "from_node_id", None)
    return islands.get(node_id, node_id)


def _shed_headroom_advice(result) -> str:
    """Cross-check advice that never names the back-end that produced the
    result (mirrors ``_relaxation_advice`` in ``monee.solver.core``)."""
    from monee.solver.core import _mip_solver_example

    return (
        "The point may be a local optimum of this back-end; re-solve or "
        f"cross-check with solver='{_mip_solver_example(getattr(result, 'solver_used', None))}'"
    )


def _shed_headroom_validator(network, result):
    """Cheap local-optimality check for load-shedding results.

    Fires one warning per carrier and island when the active shed there
    exceeds ``_SHED_HEADROOM_TOL_MW`` while at least one ext-grid slack of the
    same carrier *in the same connected component* still has import headroom
    above ``_SLACK_AT_BOUND_TOL`` (or is unbounded). Stays silent when the
    shed is solver noise, when no reachable ext slack of that carrier exists
    (an island fed by a grid-forming unit is a supply limit, not a solver
    artefact), or when every reachable slack sits at its import bound.
    Inactive, ignored and pruned loads are structural losses and never counted
    here. A proven optimum of a global back-end (termination ``optimal`` on
    Gurobi or SCIP) has no better point to miss, so the shed there comes from
    a binding limit and the check stays silent.
    """
    from monee.solver.core import _INTEGRALITY_ENFORCING_SOLVERS, ResultWarning

    if (
        getattr(result, "termination_condition", None) == "optimal"
        and (getattr(result, "solver_used", None) or "").lower()
        in _INTEGRALITY_ENFORCING_SOLVERS
    ):
        return []
    islands = _island_of_node(network)
    shed: dict[tuple, float] = {}
    shed_loads: dict[tuple, list] = {}
    headroom: dict[tuple, tuple[float, object]] = {}
    for component in list(network.childs) + list(network.branches):
        _record_shed_or_headroom(component, islands, shed, shed_loads, headroom)

    entries = []
    for key, total in sorted(shed.items(), key=lambda kv: str(kv[0])):
        entry = _shed_headroom_entry(
            key, total, headroom, shed_loads, result, ResultWarning
        )
        if entry is not None:
            entries.append(entry)
    return entries


def _record_shed_or_headroom(component, islands, shed, shed_loads, headroom):
    if not component.active or component.ignored:
        return
    load = _component_shed(component)
    if load is not None:
        carrier, mw = load
        if mw > _SHED_HEADROOM_TOL_MW:
            key = (carrier, _island_key(component, islands))
            shed[key] = shed.get(key, 0.0) + mw
            shed_loads.setdefault(key, []).append((mw, component))
        return
    slack = _slack_import_headroom(component)
    if slack is not None:
        carrier, room = slack
        key = (carrier, _island_key(component, islands))
        if key not in headroom or room > headroom[key][0]:
            headroom[key] = (room, component)


def _shed_headroom_entry(key, total, headroom, shed_loads, result, warning_cls):
    carrier = key[0]
    if key not in headroom:
        return None
    room, slack_component = headroom[key]
    if room <= _SLACK_AT_BOUND_TOL:
        return None
    loads = sorted(shed_loads[key], reverse=True, key=lambda t: t[0])
    named = ", ".join(
        f"{type(c.model).__name__}({c.id}): {mw:.4g} MW"
        for mw, c in loads[:_MAX_NAMED_SHED_LOADS]
    )
    more = (
        f" and {len(loads) - _MAX_NAMED_SHED_LOADS} more"
        if len(loads) > _MAX_NAMED_SHED_LOADS
        else ""
    )
    room_str = "unbounded" if math.isinf(room) else f"{room:.4g} {_SLACK_UNIT[carrier]}"
    slack_name = f"{type(slack_component.model).__name__}({slack_component.id})"
    return warning_cls(
        "shed_headroom",
        f"{total:.4g} MW of {_CARRIER_LABEL[carrier]} demand is shed "
        f"({named}{more}) although the carrier slack {slack_name} in "
        f"the same island still has import headroom ({room_str}). "
        f"{_shed_headroom_advice(result)}. The problems/load_shedding "
        "docs page explains this check",
        value=total,
    )


def _attach_shed_headroom_validator(network):
    validators = getattr(network, "_result_validators", None)
    if validators is None:
        validators = []
        network._result_validators = validators
    if _shed_headroom_validator not in validators:
        validators.append(_shed_headroom_validator)


def _aux_objective_upper_bound(  # NOSONAR
    network,
    *,
    vm_pu_fallback: float = 1.1,
    max_line_loading: float | None = None,
) -> float:
    """Upper bound on ``|Sigma aux_obj|`` over the formulation-level minimize hooks.

    Contributors:
      * MISOCP electricity: ``current_pu_squared*br_r_pu`` capped by ``min(SOC_bound,
        line_loading_bound)``;
      * Linear HE: ``|q_mw_set|``;
      * NL gas/water epigraph (eps=1e-5): ``1e-5*2*M^2`` per branch;
      * McCormick-DHS t_pu pull (eps=1e-6): ``1e-6*2`` per junction.
    Triangle inequality absorbs signs.
    """
    total = 0.0
    for component in network.all_components():
        m = component.model
        # br_r_pu/br_x_pu on PowerLine/Trafo are computed in equations() - at
        # _apply time they are still 0, so call calc_r_x to read them now.
        br_r_pu = getattr(m, "br_r_pu", None)
        br_x_pu = getattr(m, "br_x_pu", None)
        from_model = to_model = None
        if hasattr(component, "from_node_id"):
            try:
                from_model = network.node_by_id(component.from_node_id).model
                to_model = network.node_by_id(component.to_node_id).model
                if hasattr(m, "calc_r_x"):
                    br_r_pu, br_x_pu = m.calc_r_x(component.grid, from_model, to_model)
            except Exception:
                from_model = to_model = None
        if isinstance(br_r_pu, (int, float)) and isinstance(br_x_pu, (int, float)):
            denom = br_r_pu * br_r_pu + br_x_pu * br_x_pu
            if denom > 0 and br_r_pu > 0:
                vm_max = getattr(component.grid, "vm_pu_max", vm_pu_fallback)
                w_max = vm_max * vm_max
                current_pu_max = 4.0 * w_max / denom  # SOC physics bound
                # Tighten via line-loading constraint:
                # current_pu_squared <= max_loading^2 * (max_i_ka / I_base)^2
                max_i_ka = getattr(m, "max_i_ka", None)
                grid = component.grid
                if (
                    max_line_loading is not None
                    and isinstance(max_i_ka, (int, float))
                    and from_model is not None
                    and to_model is not None
                    and getattr(grid, "sn_mva", None)
                    and getattr(from_model, "base_kv", None)
                    and getattr(to_model, "base_kv", None)
                ):
                    tap = getattr(m, "tap", 1.0) or 1.0
                    i_base_from = grid.sn_mva / (_SQRT_3 * from_model.base_kv) / tap
                    i_base_to = grid.sn_mva / (_SQRT_3 * to_model.base_kv)
                    i_base_min = min(i_base_from, i_base_to)
                    loading_bound = max_line_loading**2 * (max_i_ka / i_base_min) ** 2
                    current_pu_max = min(current_pu_max, loading_bound)
                total += current_pu_max * br_r_pu
        # Linear HX: |q_mw_delivered| <= |q_mw_set*regulation| => bound |q_mw_set|.
        q_mw_set = getattr(m, "q_mw_set", None)
        if isinstance(q_mw_set, (int, float)):
            total += abs(q_mw_set)
        # NL gas/water epigraph eps*(m_pos^2+m_neg^2) (eps~1e-5; use 1e-4 for safety).
        m_pos_sq = getattr(m, "mass_flow_pos_kgs_squared", None)
        m_neg_sq = getattr(m, "mass_flow_neg_kgs_squared", None)
        if m_pos_sq is not None and m_neg_sq is not None:
            max_pos = getattr(m_pos_sq, "max", None)
            max_neg = getattr(m_neg_sq, "max", None)
            ub_pos = max_pos if max_pos is not None else 100.0**2
            ub_neg = max_neg if max_neg is not None else 100.0**2
            total += 1e-4 * (ub_pos + ub_neg)
        # McCormick-DHS t_pu pull: eps*(1-t_pu), t_pu in [0,2].
        t_pu = getattr(m, "t_pu", None)
        if t_pu is not None:
            total += 1e-6 * 2.0
    return total


def _make_auto_priority_floor_hook(  # NOSONAR
    weights: dict,
    *,
    alpha: float,
    debug: bool,
    max_line_loading: float | None,
    weight_for_load=None,
):
    """Return a problem hook (``OptimizationProblem.add_hook``) that retunes
    *weights*.

    Sets ``weights['demand'] = max(weights['demand'], alpha*A_max)`` and scales
    ``weights['generator']`` by the same factor so the user-set ratio is kept.
    A number returned by ``weight_for_load`` is explicit and never rescaled; one
    the lift leaves below the lifted default is warned about.
    """
    _log = logging.getLogger(__name__)
    base_weights = dict(weights)

    def _hook(network):
        # The hook retunes *weights* in place, so a problem applied a second
        # time (a retry, or one period per apply) would compound its own scale.
        weights.update(base_weights)
        a_max = _aux_objective_upper_bound(network, max_line_loading=max_line_loading)
        floor = alpha * a_max

        old_demand = weights["demand"]
        if floor > old_demand:
            scale = floor / old_demand if old_demand > 0 else 1.0
            weights["demand"] = floor
            weights["generator"] = weights["generator"] * scale
            if debug:
                _log.warning(
                    "Auto priority floor: A_max=%.3g, alpha=%.3g -> "
                    "demand_weight %.3g -> %.3g (generator scaled x%.3g)",
                    a_max,
                    alpha,
                    old_demand,
                    weights["demand"],
                    scale,
                )
            if weight_for_load is not None:
                _warn_inverted_priorities(network, weight_for_load, old_demand, floor)
        elif debug:
            _log.warning(
                "Auto priority floor: A_max=%.3g, alpha*A_max=%.3g already "
                "covered by user-supplied demand_weight=%.3g - no change.",
                a_max,
                floor,
                old_demand,
            )

    return _hook


def _warn_inverted_priorities(network, weight_for_load, old_demand, floor):
    """Warn about explicit load weights in ``[old_demand, floor)``: meant to rank
    at or above the default loads, they now rank below the lifted default."""
    inverted = []
    for component in network.all_components():
        if not component.active or not _is_consuming_demand(component.model):
            continue
        w = weight_for_load(component.model)
        if w is not None and old_demand <= float(w) < floor:
            inverted.append(
                getattr(component, "name", None)
                or f"{type(component.model).__name__}({component.id})"
            )
    if inverted:
        shown = ", ".join(inverted[:8]) + (", ..." if len(inverted) > 8 else "")
        warnings.warn(
            f"auto_priority_floor lifted demand_weight from {old_demand:.4g} to "
            f"{floor:.4g}, but weight_for_load gives {len(inverted)} load(s) an "
            f"explicit weight in between, so they are now shed before the "
            f"default loads: {shown}. Return weights of at least {floor:.4g}, or "
            "pass auto_priority_floor=False.",
            stacklevel=2,
        )


def _shedding_mw(model, gas_mw_factor=None, cp_rated_mw=None):  # NOSONAR
    """Unserved-energy expression for *model* in MW-equivalent.

    For LinearHX branches the under-delivery gap ``|q_mw_set - q_mw_delivered|``
    captures both regulation cuts and physical shortfall from a narrow DeltaT,
    which a pure ``(1-reg)`` proxy would miss. External grids return 0.
    CP types (when ``include_coupling_points=True``) are penalised by
    ``cp_rated_mw * (1 - regulation)``.
    """
    reg = getattr(model, "regulation", 1)

    if isinstance(model, _COUPLING_POINT_TYPES):
        rated = cp_rated_mw if cp_rated_mw is not None else 0
        return rated * (1 - reg)

    if isinstance(model, (PowerLoad, PowerGenerator)):
        p = nan_to_zero(model.p_mw)
        # Sign-known by construction: PowerLoad.p_mw >= 0, PowerGenerator <= 0.
        if isinstance(model, PowerLoad):
            return p * (1 - reg)
        return (-p) * (1 - reg)

    if isinstance(model, (HeatLoad, HeatGenerator)):
        q = nan_to_zero(model.q_mw_heat)
        if isinstance(model, HeatLoad):
            return q * (1 - reg)
        return (-q) * (1 - reg)

    if isinstance(model, _HE_OBJECTIVE_TYPES) or type(model) is HeatExchanger:
        q_mw_set = getattr(model, "q_mw_set", 0)
        q_mw_delivered = getattr(model, "q_mw_delivered", None)
        if q_mw_delivered is not None and isinstance(q_mw_set, (int, float)):
            if q_mw_set > 0:
                return q_mw_set - q_mw_delivered
            if q_mw_set < 0:
                return q_mw_delivered - q_mw_set
        if isinstance(q_mw_set, (int, float)):
            return abs(q_mw_set) * (1 - reg)
        return q_mw_set * (1 - reg)

    if isinstance(model, (Sink, Source)):
        mf = nan_to_zero(model.mass_flow_kgs)
        factor = (
            gas_mw_factor
            if gas_mw_factor is not None
            else KGPS_KWHPERKG_TO_MW * _HHV_DEFAULT
        )
        if isinstance(model, Sink):
            return mf * factor * (1 - reg)
        return (-mf) * factor * (1 - reg)

    return 0


def _calc_objective(model_to_data):
    """Sum weighted unserved energy.

    ``model_to_data: {model -> (weight, gas_factor|None, cp_rated_mw|None)}``.
    ``cp_rated_mw`` is only populated for coupling-point models when
    ``include_coupling_points=True``; ``gas_factor`` only for Sink/Source.
    """
    return sum(
        _shedding_mw(model, gas_mw_factor=g, cp_rated_mw=cp) * weight
        for model, (weight, g, cp) in model_to_data.items()
    )


def _warn_replaced_demand_regulation(network):
    """Warn when the shedding variable replaces a demand's input regulation.

    ``REGULATION_ATTR`` promotes every demand's ``regulation`` to a fresh
    [0, 1] decision measured against the setpoint, so a part-load encoded in
    ``regulation`` (e.g. a timeseries driving a heat exchanger) is silently
    replaced by the full setpoint."""
    replaced = [
        component
        for component in network.all_components()
        if component.active
        and not getattr(component, "ignored", False)
        and (
            (isinstance(component.model, _DEMAND_TYPES) and _demand_sink(component))
            or hx_is_consuming(component.model)
        )
        and isinstance(getattr(component.model, "regulation", 1), int | float)
        and not isinstance(component.model.regulation, bool)
        and abs(component.model.regulation - 1) > 1e-9
    ]
    if not replaced:
        return
    first = replaced[0]
    warnings.warn(
        f"The load-shedding problem replaces the regulation of {len(replaced)} "
        f"demand(s) (e.g. {type(first.model).__name__} {first.id!r} at "
        f"{first.model.regulation:g}) by its [0, 1] shedding variable and "
        "measures the shed against the full setpoint, so a part load encoded "
        "in regulation is dropped. Write the demand into the setpoint instead "
        "(p_mw, q_mw_set, mass_flow_kgs, q_mw_heat). See the "
        "problems/load_shedding docs page.",
        stacklevel=2,
    )


def _mark_coupler_duty_exact(network):
    for component in network.all_components():
        if isinstance(component.model, SubHE) and component.active:
            component.model._he_duty_exact = True


def _demand_sink(component) -> bool:
    # Water sinks are hydraulic boundaries, not demands (see controllable_demands).
    return type(component.model) is not Sink or type(component.grid) is GasGrid


def _add_shedding_controllables(problem, include_ext_grids, include_storages):
    problem.controllable_demands(REGULATION_ATTR, optional=True)
    problem.add_hook(_warn_replaced_demand_regulation)
    problem.controllable_generators(REGULATION_ATTR, optional=True)
    problem.controllable_cps(REGULATION_ATTR, optional=True)
    problem.controllable_backup_lines(optional=True)
    if include_ext_grids:
        problem.controllable_ext(optional=True)
    if include_storages:
        problem.controllable_storages()
    problem.add_hook(_attach_shed_headroom_validator)


def _explicit_weights_hook(problem, weight_for_load):
    # The solve runs on a copy: weight_for_load gets the caller's model instead.
    def _resolve_explicit_weights(network):
        for component in network.all_components():
            if _is_consuming_demand(component.model):
                try:
                    model = _counterpart(problem._applying_source, component).model
                except (KeyError, ValueError):
                    model = component.model
                component.model._explicit_weight = weight_for_load(model)

    return _resolve_explicit_weights


def _explicit_weight(model, weight_for_load):
    if hasattr(model, "_explicit_weight"):
        return model._explicit_weight
    return weight_for_load(model)


def _add_state_bounds(
    problem,
    *,
    bounds_vm,
    bounds_pressure,
    bounds_t,
    bounds_t_k,
    pressure_grids,
    check_vm,
    check_pressure,
    check_t,
):
    if check_vm:
        # Bound the actual decision var (vm_pu under the AC NLP, vm_pu_squared
        # under MISOCP); a static bound on vm_pu alone is a no-op when it is
        # only a reporting Intermediate.
        problem.add_hook(make_vm_bounds_hook(bounds_vm))
    if check_pressure:
        # Bound the actual decision var (pressure_pu under NLP, pressure_squared_pu
        # under the linearised gas formulation); a static bound on pressure_pu is
        # a no-op when it is only a reporting Intermediate.
        problem.add_hook(
            make_node_var_bounds_hook(
                Junction,
                "pressure_pu",
                "pressure_squared_pu",
                bounds_pressure,
                grid_types=pressure_grids,
            )
        )
    if check_t:
        problem.bounds(
            bounds_t,
            lambda m, g: type(m) is Junction and type(g) is WaterGrid,
            ["t_pu"],
            optional=True,
            looked_for="Junction nodes on a WaterGrid",
        )
    if bounds_t_k is not None:
        problem.add_hook(make_water_temperature_bounds_hook(bounds_t_k))


def _shed_weight(model, weights, weight_for_load):
    if weight_for_load is not None and _is_consuming_demand(model):
        w = _explicit_weight(model, weight_for_load)
        if w is not None:
            return float(w)
    if isinstance(model, _DEMAND_TYPES):
        return weights["demand"]
    # CPs are penalised at the demand weight when include_coupling_points
    # is on - the input draw is treated as a load on its input carrier.
    if isinstance(model, _COUPLING_POINT_TYPES):
        return weights["demand"]
    # Bare HeatExchanger / PassiveHeatExchanger: route by sign of q_mw_set.
    if isinstance(model, (HeatExchanger, PassiveHeatExchanger)):
        key = "generator" if hx_is_generating(model) else "demand"
        return weights[key]
    if isinstance(model, _GENERATOR_TYPES):
        return weights["generator"]
    return 1


def _is_gas_grid(g):
    # Water-grid Sinks/Sources are heating-loop mass flow, not gas demand;
    # applying HHV would yield phantom MW-scale shed penalty.
    if g is None:
        return False
    grids = g if isinstance(g, list) else [g]
    return any(
        gg is not None and hasattr(gg, "higher_heating_value_kwh_per_kg")
        for gg in grids
    )


class _ShedObjective:
    """Models and data of the shedding objective. Like Objectives.select, but
    water-grid Sinks/Sources (heating loop != gas demand) are left out and the
    coupling points (opt-in) folded in. ``models`` records what ``data`` reads:
    each model's grid (Sink/Source HHV lookup) and a coupling point's
    nameplate input MW."""

    def __init__(self, weights, weight_for_load, include_coupling_points):
        # Lookups go through weights so the auto-priority-floor can retune.
        self._weights = weights
        self._weight_for_load = weight_for_load
        self._include_coupling_points = include_coupling_points
        self._types = _DEMAND_TYPES + _GENERATOR_TYPES + _HE_OBJECTIVE_TYPES
        if include_coupling_points:
            self._types = self._types + _COUPLING_POINT_TYPES
        self._grid: dict = {}
        self._cp_mw: dict = {}

    def models(self, network):
        self._grid.clear()
        self._cp_mw.clear()
        out = self._standard_models(network)
        if self._include_coupling_points:
            out += self._coupling_point_models(network)
        return out

    def _is_objective_model(self, m):
        # type() is needed for HeatExchanger to exclude SubHE (compound-internal).
        return isinstance(m, self._types) or type(m) is HeatExchanger

    def _standard_models(self, network):
        # Standard child/branch loads + generators + HX. Inactive/ignored
        # components are excluded (mirroring Constraints.select and the CP
        # loop): their Vars are never registered with the backend, so e.g. an
        # ignored HeatExchangerLoad's q_mw_delivered would otherwise leak a raw
        # monee Var into the objective expression.
        out = []
        for component in network.all_components():
            if not component.active or component.ignored:
                continue
            model = component.model
            grid = getattr(component, "grid", None)
            if not self._is_objective_model(model):
                continue
            if isinstance(model, (Sink, Source)) and not _is_gas_grid(grid):
                continue
            # CP control nodes also surface here, but their rated MW needs
            # ``component`` via cp_input_rated_mw: _coupling_point_models.
            if isinstance(model, _COUPLING_POINT_TYPES):
                continue
            out.append(model)
            self._grid[model] = grid
        return out

    def _coupling_point_models(self, network):
        # Control nodes (in network.nodes) + branch CPs.
        out = []
        for component in list(network.nodes) + list(network.branches):
            if not isinstance(component.model, _COUPLING_POINT_TYPES):
                continue
            if not component.active or component.ignored:
                continue
            cp = cp_input_rated_mw(component)
            if cp is None:
                continue
            model = component.model
            out.append(model)
            self._grid[model] = getattr(component, "grid", None)
            self._cp_mw[model] = cp[1]
        return out

    def data(self, model):
        weight = _shed_weight(model, self._weights, self._weight_for_load)
        gas_factor = None
        cp_rated = None
        if isinstance(model, (Sink, Source)):
            gas_factor = _gas_mw_factor(self._grid.get(model))
        if isinstance(model, _COUPLING_POINT_TYPES):
            cp_rated = self._cp_mw.get(model)
        return (weight, gas_factor, cp_rated)


def _make_ext_bounds_hook(model_type, attr, bounds, grid_type=None):
    # Mirrors the exchange cap onto the Var bounds (same feasible set as
    # the inequality constraints) so the result validation's bound_active
    # check can report a binding user cap.
    lo, hi = bounds

    def _apply_bounds(network):
        for component in network.all_components():
            if type(component.model) is not model_type:
                continue
            if (
                grid_type is not None
                and type(getattr(component, "grid", None)) is not grid_type
            ):
                continue
            var = getattr(component.model, attr, None)
            if type(var) is Var:
                var.min, var.max = lo, hi

    return _apply_bounds


def _add_ext_grid_bounds(problem, constraints, bounds_el, bounds_gas, bounds_heat):
    if bounds_el is not None:
        _add_ext_power_bounds(problem, constraints, bounds_el)
    for grid_type, bounds, name in (
        (GasGrid, bounds_gas, "bounds_ext_gas"),
        (WaterGrid, bounds_heat, "bounds_ext_heat"),
    ):
        if bounds is not None:
            _add_ext_hydr_bounds(problem, constraints, grid_type, bounds, name)


def _add_ext_power_bounds(problem, constraints, bounds):
    # (0, 0) is the deliberate "no exchange at all" case, not the sign slip.
    if bounds[0] >= 0 and bounds[1] > 0:
        warnings.warn(
            f"bounds_ext_el={tuple(bounds)} forbids importing: "
            "ExtPowerGrid.p_mw follows the load convention, so import is "
            "negative and export positive. To cap the import at X MW pass "
            "bounds_ext_el=(-X, 0). With the current bounds an importing "
            "network can only be balanced by shedding demand. See the "
            "problems/load_shedding docs page.",
            stacklevel=4,
        )
    constraints.select_types(ExtPowerGrid).equation(
        lambda m: m.p_mw >= bounds[0]
    ).equation(lambda m: m.p_mw <= bounds[1])
    problem.add_hook(_make_ext_bounds_hook(ExtPowerGrid, "p_mw", bounds))


def _add_ext_hydr_bounds(problem, constraints, grid_type, bounds, name):
    constraints.select(
        lambda c: type(c.grid) is grid_type and type(c.model) is ExtHydrGrid,
        looked_for=f"ExtHydrGrid components on a {grid_type.__name__} ({name})",
    ).equation(lambda m: m.mass_flow_kgs >= bounds[0]).equation(
        lambda m: m.mass_flow_kgs <= bounds[1]
    )
    problem.add_hook(
        _make_ext_bounds_hook(ExtHydrGrid, "mass_flow_kgs", bounds, grid_type=grid_type)
    )


def create_min_load_shedding_problem(
    *,  # NOSONAR
    demand_weight=WEIGHT_DEMAND,
    generator_weight=WEIGHT_GENERATOR,
    weight_for_load=None,
    bounds_vm=(0.9, 1.1),
    bounds_pressure=(0.9, 1.1),
    bounds_t=(0.9, 1.1),
    max_line_loading=1.5,
    bounds_ext_el=None,
    bounds_ext_gas=None,
    bounds_ext_heat=None,
    bounds_ext_heat_mw=None,
    bounds_t_k=None,
    pressure_grids=None,
    exact_coupler_duty=False,
    regulation_ramp_limit=None,
    include_storages=False,
    include_ext_grids=True,
    include_coupling_points=False,
    check_vm=True,
    check_pressure=True,
    check_t=True,
    check_lp=True,
    lex_objectives=False,
    auto_priority_floor=True,
    priority_safety_factor=10.0,
    debug=False,
):
    """Create a minimal load-shedding optimisation problem for multi-energy grids.

    Each demand/generator/coupling gets a regulation Var in [0,1]; the objective
    penalises ``(1-regulation)`` weighted per category. Gas Sink/Source shed is
    energy-converted via the enclosing grid's HHV. External grids carry no cost:
    they contribute only through the ``bounds_ext_*`` constraints, which are
    applied when ``include_ext_grids=True``. The problems/load_shedding docs
    page states the full mathematical formulation.

    ``bounds_ext_el`` bounds ``ExtPowerGrid.p_mw`` in the load convention, so
    import into the network is negative and export positive: capping the import
    at X MW is ``bounds_ext_el=(-X, 0)``, and a lower bound of zero or more
    forbids importing altogether (a warning is raised). ``bounds_ext_gas`` /
    ``bounds_ext_heat`` do the same for ``ExtHydrGrid.mass_flow_kgs``. All
    three default to ``None``, meaning the exchange is unconstrained; a tight
    default would silently shed load on any network importing more than the
    default allows.

    ``bounds_ext_heat_mw`` = (lo, hi) bounds the heat each water
    ``ExtHydrGrid`` supplies to its island in MW, in the load convention
    (supply negative; ``None`` leaves a side open), exactly like
    ``bounds_ext_heat_mw`` of the economic dispatch. Use it to cap a
    temperature-pinned reference: on a closed loop (reference on the return)
    that slack re-heats the water through its dropped heat balance at almost
    zero exchanged mass flow, so ``bounds_ext_heat`` (kg/s) does not limit
    its heat. ``(0, 0)`` makes the reference heat-neutral. Default ``None``.

    ``bounds_t_k`` = (lo, hi) in K narrows every water temperature Var
    (coupler internals included, multi-grid control nodes excluded) exactly
    like ``bounds_t_k`` of the economic dispatch; the junctions' ``t_pu`` keeps
    the ``bounds_t`` band when ``check_t`` is on. ``None`` (default) adds
    nothing. ``pressure_grids`` restricts the ``bounds_pressure`` bound to
    junctions on grids of these types, e.g. ``(GasGrid,)`` to leave water
    pressures free; ``None`` (default) bounds every junction.
    ``exact_coupler_duty=True`` makes the coupling points'
    internal heat exchangers (``SubHE``) deliver exactly their rated duty times
    regulation, as the economic dispatch does with heat enabled, instead of at
    most that duty.

    ``lex_objectives`` (Pyomo only) solves in two phases: shed first, then
    formulation-tightening aux terms with the phase-1 optimum pinned.
    ``auto_priority_floor`` (default True) scales ``demand_weight`` to
    ``alpha * A_max`` so the shed term dominates aux terms regardless of network size;
    a weight returned by ``weight_for_load`` is used as given, never rescaled.

    ``include_coupling_points`` (default False) extends the demand-side of the
    objective to coupling-point components (CHP / CHPHG / G2H / P2H control
    nodes and the HG branch variants P2G / G2P / P2H_HG / G2H_HG). Each CP is
    penalised at ``demand_weight * cp_input_rated_mw * (1 - regulation)`` -
    i.e. treated like a load on its input carrier (gas or power).
    """
    # The unmet duty of a heat exchanger is the heat shed (_shedding_mw).
    problem = OptimizationProblem(
        debug=debug, lex_objectives=lex_objectives, heat_duty="at_most"
    )

    _weights = {
        "demand": float(demand_weight),
        "generator": float(generator_weight),
    }

    _add_shedding_controllables(problem, include_ext_grids, include_storages)

    explicit_weight = None
    if weight_for_load is not None:
        problem.add_hook(_explicit_weights_hook(problem, weight_for_load))
        explicit_weight = functools.partial(
            _explicit_weight, weight_for_load=weight_for_load
        )

    if auto_priority_floor:
        problem.add_hook(
            _make_auto_priority_floor_hook(
                _weights,
                alpha=priority_safety_factor,
                debug=debug,
                max_line_loading=max_line_loading if check_lp else None,
                weight_for_load=explicit_weight,
            )
        )

    _add_state_bounds(
        problem,
        bounds_vm=bounds_vm,
        bounds_pressure=bounds_pressure,
        bounds_t=bounds_t,
        bounds_t_k=bounds_t_k,
        pressure_grids=pressure_grids,
        check_vm=check_vm,
        check_pressure=check_pressure,
        check_t=check_t,
    )
    if exact_coupler_duty:
        problem.add_hook(_mark_coupler_duty_exact)

    shed = _ShedObjective(_weights, weight_for_load, include_coupling_points)
    objectives = Objectives()
    objectives.with_models(shed.models).data(shed.data).calculate(_calc_objective)
    problem.objectives = objectives

    constraints = Constraints()

    if check_lp:
        constraints.select_types(GenericPowerBranch, optional=True).equation(
            lambda m: line_loading_limit(m, "from", max_line_loading)
        ).equation(lambda m: line_loading_limit(m, "to", max_line_loading))

    if include_ext_grids:
        _add_ext_grid_bounds(
            problem, constraints, bounds_ext_el, bounds_ext_gas, bounds_ext_heat
        )
        if bounds_ext_heat_mw is not None:
            bound_water_slack_heat(constraints, bounds_ext_heat_mw, exact=True)

    if regulation_ramp_limit is not None:
        constraints.regulation_ramp(regulation_ramp_limit)

    problem.constraints = constraints
    return problem
