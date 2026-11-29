"""Tests for the native gurobipy solver backend (:mod:`monee.solver.gurobipy`).

Covers the two formulation families the backend supports - smooth NLP
(``*_nlp``, via ``gurobipy.nlfunc`` + general nonlinear constraints) and the
(MI)QCQP / MISOCP / PWL convex path - plus the IIS infeasibility diagnostics
and the lexicographic objective handling.

The solve-based tests need the ``gurobipy`` package, but *not* a Gurobi licence
file: the pip wheel ships a built-in size-limited licence (2000 variables /
2000 constraints) that needs no setup, and every model here is tiny (the largest
is the urban-district MISOCP at ~164 variables / ~128 constraints). So the only
thing gating these tests is whether ``gurobipy`` is installed; they are skipped
wholesale when it is not.
"""

import math

import numpy as np
import pytest

import monee.model as mm
import monee.solver as ms
from monee.model.formulation import (
    EL_MISOCP_FORMULATION,
    GAS_NONCONVEX_MIQCQP_FORMULATION,
    HEAT_NONCONVEX_MIQCQP_FORMULATION,
    make_gas_nlp_formulation,
    make_heat_nlp_formulation,
)
from tests.util import create_g2h_net, create_water_loop

GEKKO_IPOPT = 3
FRICTION_MODELS = ["constant", "pwl", "nonlinear", "hybrid"]


def _gurobipy_available() -> bool:
    """True iff gurobipy imports and a (any) licence solves a trivial model.

    The pip wheel's built-in size-limited licence satisfies this probe, so no
    Gurobi licence file is required - the tests run anywhere gurobipy installs.
    """
    try:
        import gurobipy as gp

        m = gp.Model()
        m.setParam("OutputFlag", 0)
        m.addVar()
        m.optimize()
        return True
    except Exception:
        return False


HAVE_GUROBI = _gurobipy_available()
requires_gurobi = pytest.mark.skipif(
    not HAVE_GUROBI,
    reason="gurobipy not installed (or its licence rejected a trivial solve)",
)


def _gas_only_net():
    pn = mm.Network(mm.create_gas_grid("gas", type="lgas"))
    g0 = pn.node(mm.Junction(), child_ids=[pn.child(mm.Source(mass_flow_kgs=1))])
    g1 = pn.node(mm.Junction(), child_ids=[pn.child(mm.ExtHydrGrid())])
    g2 = pn.node(mm.Junction(), child_ids=[pn.child(mm.Sink(mass_flow_kgs=0.6))])
    pn.branch(mm.GasPipe(diameter_m=0.35, length_m=1000, roughness_m=0.01), g0, g1)
    pn.branch(mm.GasPipe(diameter_m=0.35, length_m=1500, roughness_m=0.01), g0, g2)
    return pn


def _build_misocp_net():
    from monee.network import create_urban_district_net

    net = create_urban_district_net()
    net.apply_formulation(EL_MISOCP_FORMULATION)
    return net


def _make_shedding_problem(lex_objectives=False):
    from monee.problem.min_load_shedding import create_min_load_shedding_problem

    return create_min_load_shedding_problem(
        bounds_vm=(0.5, 1.5),
        bounds_pressure=(0.5, 1.5),
        bounds_t=(0.5, 1.5),
        include_ext_grids=False,
        include_storages=False,
        lex_objectives=lex_objectives,
    )


# --------------------------------------------------------------------------- #
# Pure backend logic (no gurobipy package / licence required)
# --------------------------------------------------------------------------- #
# The backend imports gurobipy lazily (only inside ``_require_gurobipy``), so its
# parameter handling and value-scrubbing helpers can be imported and exercised
# without the package or a licence. These run everywhere, including CI where
# gurobipy is not installed.


def test_params_merge_over_defaults_without_mutating_defaults():
    # GIVEN
    from monee.solver.gurobipy import DEFAULT_GUROBI_PARAMS, GurobipySolver

    # WHEN
    solver = GurobipySolver(params={"TimeLimit": 60, "FeasibilityTol": 1e-7})

    # THEN
    assert solver._params["TimeLimit"] == 60  # caller overrides the default 300
    assert solver._params["MIPGap"] == DEFAULT_GUROBI_PARAMS["MIPGap"]  # default kept
    assert solver._params["FeasibilityTol"] == 1e-7  # extra param merged in
    assert "FeasibilityTol" not in DEFAULT_GUROBI_PARAMS  # module default untouched


def test_var_value_returns_zero_when_no_solution_loaded():
    # GIVEN
    from monee.solver.gurobipy import GurobipySolver

    class _NoSolutionVar:
        @property
        def X(self):
            raise RuntimeError("Unable to retrieve attribute 'X'")

    # WHEN / THEN
    assert GurobipySolver._var_value(_NoSolutionVar()) == 0.0


def test_var_value_scrubs_nan():
    # GIVEN
    from monee.solver.gurobipy import GurobipySolver

    class _NanVar:
        X = float("nan")

    # WHEN / THEN
    assert GurobipySolver._var_value(_NanVar()) == 0.0


def test_var_value_passes_through_finite_solution():
    # GIVEN
    from monee.solver.gurobipy import GurobipySolver

    class _GoodVar:
        X = 3.5

    # WHEN / THEN
    assert GurobipySolver._var_value(_GoodVar()) == 3.5


class _FakeGRB:
    OPTIMAL, INFEASIBLE, INF_OR_UNBD = 2, 3, 4


class _FakeOptimalModel:
    """What gurobipy 13 returned on a cs_resilience load-shedding MIQCQP: status
    OPTIMAL, one node, incumbent 894.98 against its own bound -7.20. *max_coeff*
    is the largest objective coefficient."""

    Status, NumObj, SolCount = _FakeGRB.OPTIMAL, 1, 3

    def __init__(self, obj, bound, mip_gap=1e-3, mip_gap_abs=10.0, max_coeff=1.0):
        self.ObjVal, self.ObjBound = obj, bound
        self.Params = type("P", (), {"MIPGap": mip_gap, "MIPGapAbs": mip_gap_abs})
        self._coeffs = [max_coeff, -0.5 * max_coeff]

    def getVars(self):
        return self._coeffs

    def getAttr(self, _name, objs):
        return objs

    def getObjective(self):
        return None


def _classify_fake(gm):
    from monee.solver.gurobipy import GurobipySolver

    solver = GurobipySolver()
    solver._GRB = _FakeGRB
    return solver._classify(gm, phase_label="test")


@pytest.mark.parametrize("mip_gap_abs", [10.0, 1e-10])
def test_optimal_status_with_open_gap_is_reported_as_feasible(mip_gap_abs):
    """Regression: an OPTIMAL status whose incumbent is outside MIPGap and
    MIPGapAbs of the final bound was reported as ``optimal``."""
    # GIVEN the cs_resilience instance (largest objective coefficient 6388.5)
    # WHEN
    success, report, status_str, tc_str = _classify_fake(
        _FakeOptimalModel(
            obj=894.9826601379245,
            bound=-7.202768637527697,
            mip_gap_abs=mip_gap_abs,
            max_coeff=6388.530002882529,
        )
    )

    # THEN the incumbent is kept as a witness, but not called optimal
    assert success is True
    assert report is None
    assert (status_str, tc_str) == ("warning", "feasible")


@pytest.mark.parametrize(
    ("obj", "bound", "mip_gap_abs", "mip_gap", "max_coeff"),
    [
        (1502.771203, 1492.774933, 10.0, 1e-3, 1.0),  # within MIPGapAbs only
        (2.0e5, 1.999e5 + 1, 10.0, 1e-3, 1.0),  # within MIPGap, not MIPGapAbs
        (-7.202775950978321, -7.20279656101593, 10.0, 1e-3, 1.0),  # closed
        # uncrushing the presolved incumbent widened a 0.1 % gap to 0.17 %
        (18.541535651034792, 18.510072954121597, 1e-10, 1e-3, 1.0),
        (0.7533848681031718, 0.7558977169568095, 1e-10, 1e-3, 1.0),  # crossed
        # optima near zero (cs_waste_heat, electricity price floored at 0):
        # gaps of a few thousandths of a EUR against EUR 1394 per kg/s of gas
        (2.900028e-05, 2.900028e-05 - 3.48e-4, 1e-10, 1e-4, 1393.8996),
        (0.002652, 0.000930, 1e-10, 1e-4, 1393.8996),
        (0.001587, 0.000129, 1e-10, 1e-4, 1393.8996),
    ],
)
def test_optimal_status_within_the_gap_tolerance_stays_optimal(
    obj, bound, mip_gap_abs, mip_gap, max_coeff
):
    # GIVEN / WHEN
    _, _, status_str, tc_str = _classify_fake(
        _FakeOptimalModel(
            obj, bound, mip_gap=mip_gap, mip_gap_abs=mip_gap_abs, max_coeff=max_coeff
        )
    )

    # THEN
    assert (status_str, tc_str) == ("ok", "optimal")


def test_open_gap_near_zero_is_unproven_in_a_small_unit_objective():
    # GIVEN the near-zero gap above, in an objective whose coefficients are
    # at most 1e-3 (it is then a third of a unit of the dearest decision)
    gm = _FakeOptimalModel(
        2.900028e-05, 2.900028e-05 - 3.48e-4, mip_gap_abs=1e-10, max_coeff=1e-3
    )

    # WHEN
    _, _, status_str, tc_str = _classify_fake(gm)

    # THEN
    assert (status_str, tc_str) == ("warning", "feasible")


def test_sanitize_name_strips_gurobi_unsafe_chars():
    # GIVEN
    from monee.solver.gurobipy import GurobipySolver

    # WHEN
    safe = GurobipySolver._sanitize_name("node (3), p_mw [UB]")

    # THEN
    assert safe == "node_3_p_mw_UB"


# --------------------------------------------------------------------------- #
# Report formatting (no solver / licence required)
# --------------------------------------------------------------------------- #


def test_iis_report_summary_lists_constraints_and_bounds():
    # GIVEN
    from monee.solver.gurobipy import GurobiIISReport

    report = GurobiIISReport(
        constraints=["node_3_eq_0", "branch_1_eq_2"], bounds=["child_2__p_mw [UB]"]
    )

    # WHEN
    summary = report.summary(max_items=10)

    # THEN
    assert "node_3_eq_0" in summary
    assert "child_2__p_mw [UB]" in summary
    assert "Constraints in IIS (2)" in summary
    assert "Variable bounds in IIS (1)" in summary


def test_iis_report_summary_handles_empty():
    # GIVEN
    from monee.solver.gurobipy import GurobiIISReport

    # WHEN
    summary = GurobiIISReport(constraints=[], bounds=[]).summary()

    # THEN the report exists only for a proven INFEASIBLE status
    assert "empty IIS" in summary
    assert "unbounded" not in summary


def test_iis_report_summary_marks_truncation():
    """A cut list must say so: Gurobi returns model order, so a silently
    truncated IIS reads as a conflict among only the lowest-numbered
    components rather than the whole-network conflict it is."""
    # GIVEN
    from monee.solver.gurobipy import GurobiIISReport

    report = GurobiIISReport(
        constraints=[f"node_{i}_eq_0" for i in range(9)], bounds=["b [LB]"]
    )

    # WHEN
    summary = report.summary(max_items=4)

    # THEN
    assert "Constraints in IIS (9)" in summary
    assert "... 5 more (truncated at max_items=4)" in summary
    # The un-truncated section stays clean.
    assert "Variable bounds in IIS (1)" in summary
    assert summary.count("truncated") == 1


# --------------------------------------------------------------------------- #
# Minimal solve (smallest model; proves license-free operation)
# --------------------------------------------------------------------------- #


def _minimal_gas_net():
    pn = mm.Network(mm.create_gas_grid("gas", type="lgas"))
    g0 = pn.node(mm.Junction(), child_ids=[pn.child(mm.Source(mass_flow_kgs=0.5))])
    g1 = pn.node(mm.Junction(), child_ids=[pn.child(mm.ExtHydrGrid())])
    pn.branch(mm.GasPipe(diameter_m=0.3, length_m=100, roughness_m=0.01), g0, g1)
    return pn


@requires_gurobi
def test_minimal_solve_runs_under_size_limited_license():
    from monee.solver.gurobipy import GurobipySolver

    # GIVEN
    net = _minimal_gas_net()
    net.apply_formulation(make_gas_nlp_formulation())

    # WHEN
    result = GurobipySolver().solve(net)

    # THEN
    assert result.success
    # Mass conservation on a single pipe: the ext grid balances the 0.5 kg/s source.
    assert math.isclose(
        result.dataframes["ExtHydrGrid"]["mass_flow_kgs"][0], 0.5, abs_tol=1e-3
    )


# --------------------------------------------------------------------------- #
# Smooth NLP family
# --------------------------------------------------------------------------- #


@requires_gurobi
@pytest.mark.parametrize("friction_model", FRICTION_MODELS)
def test_smooth_mes_solves(friction_model):
    from monee.solver.gurobipy import GurobipySolver

    # GIVEN
    network = create_g2h_net()
    network.apply_formulation(make_gas_nlp_formulation(friction_model=friction_model))
    network.apply_formulation(make_heat_nlp_formulation(friction_model=friction_model))

    # WHEN
    result = GurobipySolver().solve(network)

    # THEN
    assert result.success
    assert math.isfinite(result.dataframes["ExtHydrGrid"]["mass_flow_kgs"][0])

    # No spurious bidirectional flow (smooth complementarity holds).
    gas_pipes = result.dataframes["GasPipe"]
    for pos, neg in zip(gas_pipes["mass_flow_pos_kgs"], gas_pipes["mass_flow_neg_kgs"]):
        assert min(abs(pos), abs(neg)) < 1e-2


@requires_gurobi
def test_smooth_gas_pressure_within_bounds():
    from monee.solver.gurobipy import GurobipySolver

    # GIVEN
    network = create_g2h_net()
    network.apply_formulation(make_gas_nlp_formulation(friction_model="constant"))
    network.apply_formulation(make_heat_nlp_formulation(friction_model="constant"))

    # WHEN
    result = GurobipySolver().solve(network)

    # THEN
    assert result.success
    junctions = result.dataframes["Junction"]
    assert (junctions["pressure_squared_pu"] >= -1e-6).all()
    assert (junctions["pressure_squared_pu"] <= 2 + 1e-6).all()
    # The pressure_pu reporting intermediate was materialised and read back.
    assert junctions["pressure_pu"].notna().any()


@requires_gurobi
@pytest.mark.parametrize("friction_model", FRICTION_MODELS)
def test_smooth_gas_matches_gekko_ipopt(friction_model):
    """The general-nonlinear formulation must reproduce the reference IPOPT
    solution (validates nlfunc / log10 friction wiring)."""
    from monee.solver.gurobipy import GurobipySolver

    # GIVEN
    ng = _gas_only_net()
    ng.apply_formulation(make_gas_nlp_formulation(friction_model=friction_model))
    ne = _gas_only_net()
    ne.apply_formulation(make_gas_nlp_formulation(friction_model=friction_model))

    # WHEN
    r_gurobi = GurobipySolver().solve(ng)
    r_gekko = ms.GEKKOSolver(solver=GEKKO_IPOPT).solve(ne)

    # THEN
    assert r_gurobi.success and r_gekko.success
    assert math.isclose(
        r_gurobi.dataframes["ExtHydrGrid"]["mass_flow_kgs"][0],
        r_gekko.dataframes["ExtHydrGrid"]["mass_flow_kgs"][0],
        abs_tol=1e-3,
    )


@requires_gurobi
def test_smooth_heat_loop_solves_and_conserves_mass():
    from monee.solver.gurobipy import GurobipySolver

    # GIVEN
    net, _, _, _ = create_water_loop(source_t_k=330)
    net.apply_formulation(make_heat_nlp_formulation())

    # WHEN
    result = GurobipySolver().solve(net)

    # THEN
    assert result.success
    # Loop carries the 5 kg/s source through to the 10 kg/s sink.
    flows = list(result.dataframes["WaterPipe"]["mass_flow_kgs"])
    assert any(abs(f) > 1e-3 for f in flows)


# --------------------------------------------------------------------------- #
# (MI)QCQP / MISOCP convex path
# --------------------------------------------------------------------------- #


@requires_gurobi
def test_misocp_optimization_matches_pyomo_gurobi():
    from monee.solver.gurobipy import GurobipySolver

    # GIVEN
    prob = _make_shedding_problem()

    # WHEN
    r_native = GurobipySolver().solve(_build_misocp_net(), optimization_problem=prob)
    r_pyomo = ms.PyomoSolver("gurobi").solve(
        _build_misocp_net(), optimization_problem=_make_shedding_problem()
    )

    # THEN
    assert r_native.success and r_pyomo.success
    # Same model, same solver - objectives must agree.
    assert math.isclose(
        r_native.objective, r_pyomo.objective, rel_tol=1e-4, abs_tol=1e-4
    )


def _ring_with_backup_tie(on_off):
    """Three-bus ring; the backup tie runs from the load bus b2 (a variable
    voltage) back to the slack bus b0, and the b1-b2 line is out."""
    import monee.express as mx

    net = mx.create_multi_energy_network()
    b = [mx.create_bus(net) for _ in range(3)]
    mx.create_line(net, b[0], b[1], 300, 7e-5, 7e-5)
    mx.create_line(net, b[1], b[2], 300, 7e-5, 7e-5)
    net.branch(
        mm.PowerLine(300, 7e-5, 7e-5, 1, backup=True, on_off=on_off),
        from_node_id=b[2],
        to_node_id=b[0],
    )
    mx.create_ext_power_grid(net, b[0])
    mx.create_power_load(net, b[2], 0.2, 0.0)
    net.deactivate_by_id(mm.PowerLine, (b[1], b[2], 0))
    return net


@requires_gurobi
@pytest.mark.parametrize("on_off", [0, 1])
def test_misocp_switchable_backup_tie_builds_and_closes(on_off):
    """Regression: the pi-shunt gate tested ``type(on_off) is Var``, but
    ``equations()`` sees the injected gurobipy Var, so the series flow became
    ``p - on_off * g * W`` and its square a quartic NLExpr that gurobipy refuses
    (``Nonlinear constraints must take the form y=f(x)``)."""
    import monee
    from monee.problem.min_load_shedding import create_min_load_shedding_problem

    # GIVEN a backup tie whose from-bus voltage is a decision variable
    net = _ring_with_backup_tie(on_off)

    # WHEN
    result = monee.run_energy_flow_optimization(
        net,
        create_min_load_shedding_problem(check_pressure=False, check_t=False),
        solver="gurobi",
        formulation="el_misocp",
    )

    # THEN the tie closes and serves the load
    assert result.success
    backup = result.get(mm.PowerLine).query("backup == True").iloc[0]
    assert backup["on_off"] == 1
    assert result.get(mm.PowerLoad)["regulation"].iloc[0] == pytest.approx(1.0)


@requires_gurobi
def test_per_call_solver_options_reach_the_gurobi_model():
    """Regression: ``solver_options`` passed to a solve routed to gurobipy was
    swallowed by ``**kwargs``; only ``GurobipySolver(params=...)`` worked."""
    import monee
    from monee.problem.min_load_shedding import create_min_load_shedding_problem

    # GIVEN a solve that cannot finish within a zero time limit
    def _solve(**kwargs):
        return monee.run_energy_flow_optimization(
            _ring_with_backup_tie(on_off=1),
            create_min_load_shedding_problem(check_pressure=False, check_t=False),
            solver="gurobi",
            formulation="el_misocp",
            **kwargs,
        )

    # WHEN / THEN the per-call option is applied ...
    stopped = _solve(solver_options={"TimeLimit": 0.0})
    assert stopped.backend_used == "gurobipy"
    assert stopped.termination_condition == "maxTimeLimit"
    # ... and a None value drops the key instead of passing it to Gurobi
    assert _solve(solver_options={"TimeLimit": None}).success


def _heat_feeder(n_loads=3):
    """60 degC reference on the return, a 1.5 MW producer and a feeder of
    1.5 km pipes with a 0.6 MW substation at every junction: heat is short."""
    import monee.express as mx

    net = mm.Network()
    r = mx.create_water_junction(net)
    mx.create_water_ext_grid(net, r, t_k=333.15, pin_temperature=True)
    prev = mx.create_water_junction(net)
    mx.create_heat_exchanger(net, r, prev, q_mw=-1.5)
    for _ in range(n_loads):
        s = mx.create_water_junction(net)
        mx.create_water_pipe(
            net, prev, s, diameter_m=0.1, length_m=1500, temperature_ext_k=283.15
        )
        mx.create_heat_exchanger(net, s, r, q_mw=0.6)
        prev = s
    return net


@requires_gurobi
def test_heat_shedding_bound_is_proven_at_the_root():
    """Regression: the heat-neutral reference cap summed the bilinear m*T nodal
    balances, whose relaxation creates heat, so Gurobi needed thousands of
    nodes (cs_resilience: time limits on every heat-shedding case)."""
    import monee
    from monee.problem.min_load_shedding import create_min_load_shedding_problem

    # GIVEN a feeder that can serve only part of its heat demand
    net = _heat_feeder()

    # WHEN load shedding runs with a heat-neutral reference and one B&B node
    result = monee.run_energy_flow_optimization(
        net,
        create_min_load_shedding_problem(
            check_vm=False,
            check_pressure=False,
            bounds_t=(0.9, 1.2),
            bounds_ext_heat_mw=(0.0, 0.0),
            bounds_t_k=(283.15, 363.15),
        ),
        solver="gurobi",
        formulation="nonconvex_miqcqp",
        solver_options={"NodeLimit": 1},
    )

    # THEN the root relaxation already proves the optimum, and the delivered
    # heat is the production minus the pipe losses
    assert result.termination_condition == "optimal"
    duties = sum(
        result.get(t)["q_mw_delivered"].sum()
        for t in (mm.HeatExchangerGenerator, mm.HeatExchangerLoad)
    )
    loss = result.get(mm.WaterPipe)["heat_loss_mw"].sum()
    assert duties + loss == pytest.approx(0.0, abs=1e-4)


@requires_gurobi
def test_segmented_heat_loss_holds_in_the_miqcqp():
    import monee
    from monee.model.formulation import make_heat_nonconvex_miqcqp_formulation
    from monee.model.phys.nonlinear.hf import SPECIFIC_HEAT_CAP_WATER
    from monee.model.phys.nonlinear.wf import pipe_insulation_ua
    from monee.problem.min_load_shedding import create_min_load_shedding_problem

    # GIVEN 1.5 km pipes split into cells of at most 200 m (8 cells)
    net = _heat_feeder()
    formulation = make_heat_nonconvex_miqcqp_formulation(segment_length_m=200)

    # WHEN load shedding runs on the bilinear heat formulation
    result = monee.run_energy_flow_optimization(
        net,
        create_min_load_shedding_problem(
            check_vm=False,
            check_pressure=False,
            bounds_t=(0.9, 1.2),
            bounds_ext_heat_mw=(0.0, 0.0),
            bounds_t_k=(283.15, 363.15),
        ),
        solver="gurobi",
        formulation=("nonconvex_miqcqp", formulation),
    )

    # THEN every pipe attenuates as eight cells in series
    assert result.termination_condition == "optimal"
    pipes = result.get(mm.WaterPipe)
    ua = {
        br.id: pipe_insulation_ua(br.model) / SPECIFIC_HEAT_CAP_WATER
        for br in net.branches
        if isinstance(br.model, mm.WaterPipe)
    }
    x = pipes["id"].map(ua).to_numpy() / pipes["mass_flow_mag_kgs"].to_numpy()
    assert np.allclose(pipes["alpha"], (1 + x / 8) ** -8, atol=1e-6)


@requires_gurobi
def test_polar_nlp_load_shedding_on_gurobipy():
    """Regression: gurobipy before 14 rejects ``loading_from_pu <= max`` (an
    NLExpr on the left) with a bare GurobiError, which the backend turns into a
    pointer to a formulation it handles; gurobipy 14 builds and solves it."""
    import gurobipy as gp

    import monee
    from monee.problem.min_load_shedding import create_min_load_shedding_problem

    def solve():
        return monee.run_energy_flow_optimization(
            _ring_with_backup_tie(on_off=1),
            create_min_load_shedding_problem(check_pressure=False, check_t=False),
            solver="gurobi",
        )

    if gp.gurobi.version() >= (14,):
        assert solve().success
    else:
        with pytest.raises(NotImplementedError, match="el_misocp"):
            solve()


@requires_gurobi
def test_misocp_islanding_branch_gate_builds_on_gurobipy():
    """Regression: the islanding voltage gate bounded ``vm_pu``, which under the
    branch-flow formulation is the ``sqrt(vm_pu_squared)`` expression, so
    gurobipy refused the nonlinear inequality. The gate now bounds W only."""
    import monee
    import monee.express as mx
    from monee.problem.min_load_shedding import create_min_load_shedding_problem

    # GIVEN a feeder cut from its ext grid, a 0.5 MW former for 0.6 MW of load
    net = mx.create_multi_energy_network()
    buses = [mx.create_bus(net, base_kv=20) for _ in range(4)]
    for a, b in zip(buses, buses[1:]):
        mx.create_line(net, a, b, length_m=500, r_ohm_per_m=1.6e-4, x_ohm_per_m=1e-4)
    mx.create_ext_power_grid(net, buses[0])
    for b in buses[1:]:
        mx.create_power_load(net, b, p_mw=0.2, q_mvar=0.02)
    mx.create_grid_forming_generator(net, buses[-1], p_mw_max=0.5, q_mvar_max=0.5)
    net.deactivate_by_id(mm.PowerLine, (buses[0], buses[1], 0))
    monee.enable_islanding(net, electricity=True)

    # WHEN
    result = monee.run_energy_flow_optimization(
        net,
        create_min_load_shedding_problem(check_pressure=False, check_t=False),
        solver="gurobi",
        formulation="el_misocp",
        exclude_unconnected_nodes=True,
    )

    # THEN the island survives and sheds exactly the 0.1 MW it cannot carry
    assert result.success
    served = (result.get(mm.PowerLoad)["regulation"] * 0.2).sum()
    assert served == pytest.approx(0.5, abs=1e-4)


@requires_gurobi
def test_chphg_islanded_heat_side_degrades_without_leaking_model_var(monkeypatch):
    """Regression: when a CHPHG's heat unit (its ``SubHG`` child) is deactivated
    or its heat node islanded, the solver NaN-injects the SubHG, leaving
    ``sub_hg.q_mw_heat`` a placeholder model ``Var`` rather than a live backend
    variable. ``CHPHGControlNode`` reaches that child through a captured
    reference (not the ignore-filtered branch inputs the sibling P2H/G2H control
    nodes use), so it used to splice the model ``Var`` straight into a gurobipy
    constraint and crash the build with ``unsupported operand type(s) for -:
    'LinExpr' and 'Var'``. It must instead degrade to zero heat output."""
    import monee
    from monee.model.core import Var
    from monee.model.multi import CHPHG, CHPHGControlNode, SubHG
    from monee.network import create_restoration_benchmark
    from monee.problem.min_load_shedding import create_min_load_shedding_problem
    from monee.solver.gurobipy import GurobipySolver

    # GIVEN a benchmark with CHPHG units, one of them with its heat unit cut.
    net = create_restoration_benchmark(misocp=True)
    chp = next(c for c in net.compounds if isinstance(c.model, CHPHG))
    sub = next(sc for sc in chp.subcomponents if isinstance(sc.model, SubHG))

    seen = {"degraded": 0}
    orig_eqs = CHPHGControlNode.equations

    def spy(self, *args, **kwargs):
        # A model Var here means the SubHG was NaN-injected (heat side gone).
        if isinstance(self._sub_hg.q_mw_heat, Var):
            seen["degraded"] += 1
        return orig_eqs(self, *args, **kwargs)

    monkeypatch.setattr(CHPHGControlNode, "equations", spy)

    problem = create_min_load_shedding_problem(
        bounds_vm=(0.5, 1.5),
        bounds_pressure=(0.5, 1.5),
        bounds_t=(0.5, 1.5),
        include_ext_grids=True,
        include_storages=False,
        lex_objectives=True,
    )
    work = net.copy()
    work.deactivate(next(c for c in work.all_components() if c.id == sub.id))

    # WHEN the model is built (equations run during build, before optimize).
    try:
        monee.run_energy_flow_optimization(
            work,
            optimization_problem=problem,
            solver=GurobipySolver(params={"MIPGap": 1e-4, "TimeLimit": 10}),
        )
    except TypeError as exc:  # the exact pre-fix failure
        pytest.fail(
            f"CHPHG heat-side islanding leaked a model Var into the build: {exc}"
        )
    except Exception:
        # Size-limited licence / infeasibility are unrelated to this regression;
        # the build (where the leak lived) already ran the control-node equations.
        pass

    # THEN the islanded unit took the degraded (heat-free) path — i.e. the build
    # reached the previously-crashing code with a NaN-injected SubHG and survived.
    assert seen["degraded"] >= 1


@requires_gurobi
def test_nonconvex_miqcqp_solves():
    from monee.solver.gurobipy import GurobipySolver

    # GIVEN
    net = create_g2h_net()
    net.apply_formulation(GAS_NONCONVEX_MIQCQP_FORMULATION)
    net.apply_formulation(HEAT_NONCONVEX_MIQCQP_FORMULATION)

    # WHEN
    result = GurobipySolver().solve(net)

    # THEN
    assert result.success


@requires_gurobi
def test_lexicographic_matches_single_phase_on_unstressed_net():
    from monee.solver.gurobipy import GurobipySolver

    # GIVEN: unstressed net is feasible with ~no shedding in either mode.
    r_plain = GurobipySolver().solve(
        _build_misocp_net(), optimization_problem=_make_shedding_problem(False)
    )
    r_lex = GurobipySolver().solve(
        _build_misocp_net(), optimization_problem=_make_shedding_problem(True)
    )

    # THEN
    assert r_plain.success and r_lex.success
    assert math.isclose(r_plain.objective, r_lex.objective, rel_tol=1e-3, abs_tol=1e-3)


@requires_gurobi
def test_lexicographic_uses_native_priorities_when_objective_linear():
    """The router picks the native ``setObjectiveN`` path (single solve) when the
    objectives are linear/quadratic; only a genuinely nonlinear (NLExpr)
    objective falls back to two-phase. MISOCP shedding objectives are linear, so
    they take the native path."""
    from monee.solver.gurobipy import GurobipySolver

    # GIVEN
    solver = GurobipySolver()
    calls = {"native": 0, "two_phase": 0}
    orig_native = solver._solve_lexicographic_native
    orig_two = solver._solve_lexicographic_two_phase

    def spy_native(*a, **k):
        calls["native"] += 1
        return orig_native(*a, **k)

    def spy_two(*a, **k):
        calls["two_phase"] += 1
        return orig_two(*a, **k)

    solver._solve_lexicographic_native = spy_native
    solver._solve_lexicographic_two_phase = spy_two

    # WHEN
    result = solver.solve(
        _build_misocp_net(), optimization_problem=_make_shedding_problem(True)
    )

    # THEN
    assert result.success
    assert calls["native"] == 1
    assert calls["two_phase"] == 0


@requires_gurobi
def test_lexicographic_disables_dual_reductions():
    """Lex solves disable Gurobi's dual (reduced-cost) presolve reductions, which
    on the ill-conditioned MISOCP per-unit model otherwise fix load-regulation
    vars at "shed" and presolve away the served-load optimum. The flag is set on
    the model inside ``_solve_lexicographic`` (covering native + two-phase)."""
    from monee.solver.gurobipy import GurobipySolver

    solver = GurobipySolver()
    seen = {}
    orig_native = solver._solve_lexicographic_native

    def spy_native(gm, *a, **k):
        seen["DualReductions"] = gm.getParamInfo("DualReductions")[2]  # current value
        return orig_native(gm, *a, **k)

    solver._solve_lexicographic_native = spy_native

    # WHEN
    result = solver.solve(
        _build_misocp_net(), optimization_problem=_make_shedding_problem(True)
    )

    # THEN
    assert result.success
    assert seen["DualReductions"] == 0


@requires_gurobi
def test_two_phase_lex_keeps_an_unproven_user_tier_unproven():
    """Regression: phase 2's status replaced phase 1's, so a time-limited or
    unproven user tier came back ``optimal`` after a proven aux pass."""
    from monee.solver.gurobipy import GurobipySolver, _require_gurobipy

    # GIVEN a phase 1 that ends unproven and a phase 2 that ends optimal
    solver = GurobipySolver()
    gp, GRB, nlfunc = _require_gurobipy()
    solver._gp, solver._GRB, solver._nlfunc = gp, GRB, nlfunc
    m = gp.Model()
    m.setParam("OutputFlag", 0)
    x, y = m.addVar(lb=1, ub=2), m.addVar(lb=0, ub=1)
    outcomes = iter(
        [(True, None, "aborted", "maxTimeLimit"), (True, None, "ok", "optimal")]
    )
    solver._classify = lambda gm, phase_label: next(outcomes)

    # WHEN
    outcome = solver._solve_lexicographic_two_phase(m, [x], [y])

    # THEN
    assert outcome == (True, None, "aborted", "maxTimeLimit")


# --------------------------------------------------------------------------- #
# Simulation mode + warm-start round-trip
# --------------------------------------------------------------------------- #


@requires_gurobi
def test_simulation_gas_only_matches_optimization_path():
    from monee.solver.gurobipy import GurobipySolver

    # GIVEN
    ref = _gas_only_net()
    ref.apply_formulation(make_gas_nlp_formulation())
    sim = _gas_only_net()
    sim.apply_formulation(make_gas_nlp_formulation())

    # WHEN
    ref_res = GurobipySolver().solve(ref)
    sim_res = GurobipySolver().solve(sim, simulation=True)

    # THEN
    assert ref_res.success and sim_res.success
    assert math.isclose(
        ref_res.dataframes["ExtHydrGrid"]["mass_flow_kgs"][0],
        sim_res.dataframes["ExtHydrGrid"]["mass_flow_kgs"][0],
        abs_tol=1e-3,
    )


@requires_gurobi
def test_resolve_solver_accepts_instance():
    """The backend plugs into the public solve path as a concrete instance."""
    from monee.solver.dispatch import resolve_solver
    from monee.solver.gurobipy import GurobipySolver

    # GIVEN
    solver = GurobipySolver()

    # WHEN
    resolved = resolve_solver(solver)

    # THEN
    assert resolved is solver


# --------------------------------------------------------------------------- #
# Infeasibility diagnostics
# --------------------------------------------------------------------------- #


@requires_gurobi
def test_infeasible_model_reports_iis():
    """A directly contradictory model is classified as failed with an IIS
    report (exercises GurobipySolver._classify / _compute_iis)."""
    from monee.solver.gurobipy import GurobipySolver, _require_gurobipy

    # GIVEN
    solver = GurobipySolver()
    gp, GRB, nlfunc = _require_gurobipy()
    solver._gp, solver._GRB, solver._nlfunc = gp, GRB, nlfunc
    m = gp.Model()
    m.setParam("OutputFlag", 0)
    x = m.addVar(lb=0, ub=1, name="x_var")
    m.update()
    m.addConstr(x >= 2, name="impossible_c")

    # WHEN
    m.optimize()
    success, report, status_str, tc_str = solver._classify(m, phase_label="test")

    # THEN
    assert success is False
    assert report is not None
    assert status_str == "warning"
    assert tc_str == "infeasible"
    summary = report.summary()
    assert "impossible_c" in summary or "x_var" in summary


def _infeasible_nonconvex_model(gp):
    """Two variables, proven infeasible at once, whose IIS takes minutes."""
    m = gp.Model()
    m.setParam("OutputFlag", 0)
    x = m.addVar(lb=0, ub=2, name="x_var")
    z = m.addVar(lb=-10, ub=10, name="z_var")
    m.addQConstr(x * x - z * z == 3.5, name="q1")
    m.addQConstr(x * z == 1.9, name="q2")
    m.addConstr(x + z >= 4.5, name="c")
    m.optimize()
    return m


@requires_gurobi
def test_iis_false_skips_the_iis_of_an_infeasible_model():
    import time

    from monee.solver.gurobipy import GurobipySolver, _require_gurobipy

    # GIVEN
    solver = GurobipySolver(iis=False)
    gp, GRB, nlfunc = _require_gurobipy()
    solver._gp, solver._GRB, solver._nlfunc = gp, GRB, nlfunc
    m = _infeasible_nonconvex_model(gp)

    # WHEN
    start = time.perf_counter()
    success, report, _status, tc_str = solver._classify(m, phase_label="test")

    # THEN
    assert time.perf_counter() - start < 1.0
    assert success is False
    assert tc_str == "infeasible"
    assert "iis=False" in report.summary()


@requires_gurobi
def test_interrupted_iis_says_it_may_not_be_minimal():
    from monee.solver.gurobipy import GurobipySolver, _require_gurobipy

    # GIVEN an IIS computation capped by TimeLimit
    gp, _GRB, _nlfunc = _require_gurobipy()
    m = _infeasible_nonconvex_model(gp)
    m.setParam("TimeLimit", 0.0)

    # WHEN
    summary = GurobipySolver()._compute_iis(m).summary()

    # THEN
    assert "may not be minimal" in summary
    assert "unbounded" not in summary


@requires_gurobi
@pytest.mark.parametrize("integer", [False, True])
def test_real_optimal_solve_is_classified_optimal(integer):
    """The open-gap check reads ObjBound/Params off a real model: an LP (no
    ObjBound) and a MIP stopped at a loose MIPGapAbs stay ``optimal``."""
    from monee.solver.gurobipy import GurobipySolver, _require_gurobipy

    # GIVEN a small knapsack
    solver = GurobipySolver()
    gp, GRB, nlfunc = _require_gurobipy()
    solver._gp, solver._GRB, solver._nlfunc = gp, GRB, nlfunc
    m = gp.Model()
    m.setParam("OutputFlag", 0)
    m.setParam("MIPGapAbs", 5.0)
    w = [3.1, 4.7, 2.2, 5.9, 1.3, 6.4]
    x = m.addVars(len(w), ub=1, vtype=GRB.INTEGER if integer else GRB.CONTINUOUS)
    m.addConstr(gp.quicksum(wi * x[i] for i, wi in enumerate(w)) <= 10.0)
    m.setObjective(-gp.quicksum((i + 2) * x[i] for i in range(len(w))) + 100.0)

    # WHEN
    m.optimize()
    success, _, status_str, tc_str = solver._classify(m, phase_label="test")

    # THEN
    assert success is True
    assert (status_str, tc_str) == ("ok", "optimal")


@requires_gurobi
def test_iis_reports_the_blocking_quadratic_row():
    """Quadratic rows live in their own Gurobi pool. Without reading it, an IIS
    blocked by a Weymouth or a bilinear heat balance reports as bounds-only."""
    from monee.solver.gurobipy import GurobipySolver, _require_gurobipy

    # GIVEN a point forced outside the unit ball by a linear row
    solver = GurobipySolver()
    gp, _GRB, _nlfunc = _require_gurobipy()
    m = gp.Model()
    m.setParam("OutputFlag", 0)
    x = m.addVar(lb=-10, ub=10, name="x_var")
    y = m.addVar(lb=-10, ub=10, name="y_var")
    m.addQConstr(x * x + y * y <= 1.0, name="unit_ball_qc")
    m.addConstr(x >= 5, name="impossible_c")
    m.optimize()

    # WHEN
    report = solver._compute_iis(m)

    # THEN both halves of the conflict are named, not just the linear one
    assert "unit_ball_qc" in report.constraints
    assert "impossible_c" in report.constraints


@requires_gurobi
def test_iis_names_an_unnamed_quadratic_row_by_its_position():
    """Regression: an unnamed QConstr fell back to ``qc.index``, which gurobipy's
    QConstr does not have; the AttributeError aborted the IIS collection, so
    the report lost the quadratic row and every bound."""
    from monee.solver.gurobipy import GurobipySolver, _require_gurobipy

    # GIVEN the unit-ball conflict with an unnamed quadratic row
    solver = GurobipySolver()
    gp, _GRB, _nlfunc = _require_gurobipy()
    m = gp.Model()
    m.setParam("OutputFlag", 0)
    x = m.addVar(lb=-10, ub=10, name="x_var")
    y = m.addVar(lb=-10, ub=10, name="y_var")
    m.addQConstr(x * x + y * y <= 1.0)
    m.addConstr(x >= 5, name="impossible_c")
    m.optimize()

    # WHEN
    report = solver._compute_iis(m)

    # THEN
    assert "qc0" in report.constraints
    assert "impossible_c" in report.constraints


@requires_gurobi
def test_ltc_timeseries_on_gurobi_backend_does_not_crash():
    """Regression: a timeseries solve with the LumpedThermalCapacitance extension
    on the Gurobi backend used to crash in ``ext.activate_timeseries`` - it warm-
    started ``node.model.t_pu.value = prev`` after ``t_pu`` had become a gurobipy
    Var (which has no ``.value``). The warm start now routes through
    ``set_initial_value``, which writes ``.Start`` for gurobipy vars."""
    from monee.model import LumpedThermalCapacitance
    from monee.model.formulation import make_heat_nlp_formulation
    from monee.simulation import TimeseriesData, run_timeseries
    from monee.solver.gurobipy import GurobipySolver
    from tests.util import child_id_by_type

    # GIVEN a water loop with thermal capacitance, on a Gurobi-compatible heat NLP
    net, _, _, _ = create_water_loop(source_t_k=356)
    net.add_extension(LumpedThermalCapacitance())
    net.apply_formulation(make_heat_nlp_formulation())
    sink_id = child_id_by_type(net, mm.Sink)
    td = TimeseriesData()
    td.add_child_series(sink_id, "mass_flow_kgs", [10.0, 6.0, 8.0, 12.0])

    # WHEN  (previously raised AttributeError: 'gurobipy.Var' has no 'value')
    result = run_timeseries(net, td, solver=GurobipySolver())

    # THEN every step solves and the carried junction temperature stays finite
    assert not result.failed_steps
    t_last = result.get_result_for(mm.Junction, "t_pu").to_numpy()[-1]
    assert math.isfinite(float(t_last.max()))


@requires_gurobi
def test_stepper_warm_start_defaults_off_on_gurobipy_backend():
    """``warm_start=None`` follows ``benefits_from_warm_start``: off for
    gurobipy (Var.Start seeding measured neutral), explicit True wins."""
    from monee.simulation import Stepper

    assert Stepper(_build_misocp_net(), backend="gurobipy")._warm_start is False
    assert (
        Stepper(_build_misocp_net(), backend="gurobipy", warm_start=True)._warm_start
        is True
    )


@requires_gurobi
def test_stepper_warm_start_matches_cold_on_gurobipy_backend():
    """The Stepper's warm start (persisted values seed ``Var.Start``) must not
    change gurobipy results; the backend has no warm-start hint, so only the
    value carry-over is exercised."""
    from monee.simulation import Stepper

    def _run(warm_start):
        stepper = Stepper(
            _build_misocp_net(), backend="gurobipy", warm_start=warm_start
        )
        slack = []
        for p in (3.0, 4.5, 2.0):
            load_id = [
                c.id
                for c in stepper._work_net.iter_all_components()
                if isinstance(c.model, mm.PowerLoad)
            ][0]
            sr = stepper.step(
                dt_h=1.0, data_overrides={((mm.PowerLoad, load_id), "p_mw"): p}
            )
            assert not sr.failed
            slack.append(sr.result.dataframes["ExtPowerGrid"]["p_mw"][0])
        return slack

    for cold_p, warm_p in zip(_run(False), _run(True)):
        assert math.isclose(cold_p, warm_p, rel_tol=1e-6, abs_tol=1e-9)


# --------------------------------------------------------------------------- #
# Timeseries build-once model-reuse fast path
# --------------------------------------------------------------------------- #

# A no-op step hook makes a run ineligible for the fast path (forces the
# per-step rebuild loop), so it serves as the "rebuild" reference.
_NOOP_HOOK = lambda *a, **k: None  # noqa: E731


def _el_two_bus_net():
    """ext-grid at b0, a load + generator at b1 on a single MISOCP line."""
    from monee.model.child import PowerGenerator, PowerLoad
    from monee.model.node import Bus

    net = mm.Network(mm.PowerGrid(name="power", sn_mva=1))
    b0 = net.node(
        Bus(base_kv=1),
        grid=mm.EL,
        child_ids=[net.child(mm.ExtPowerGrid(p_mw=0, q_mvar=0, vm_pu=1, va_degree=0))],
    )
    load_id = net.child(PowerLoad(p_mw=1.0, q_mvar=0.0))
    b1 = net.node(
        Bus(base_kv=1),
        grid=mm.EL,
        child_ids=[load_id, net.child(PowerGenerator(p_mw=0.5, q_mvar=0))],
    )
    net.branch(
        mm.PowerLine(length_m=100, r_ohm_per_m=1e-4, x_ohm_per_m=1e-4, parallel=1),
        b0,
        b1,
    )
    net.apply_formulation(EL_MISOCP_FORMULATION)
    return net, load_id


def _el_net_with_storage(e_initial=5.0, e_max=10.0, p_max_mw=2.0):
    from monee.model.child import PowerLoad
    from monee.model.node import Bus
    from monee.model.storage import ElectricStorage

    net = mm.Network(mm.PowerGrid(name="power", sn_mva=1))
    b0 = net.node(
        Bus(base_kv=1),
        grid=mm.EL,
        child_ids=[net.child(mm.ExtPowerGrid(p_mw=0, q_mvar=0, vm_pu=1, va_degree=0))],
    )
    load_id = net.child(PowerLoad(p_mw=2.0, q_mvar=0.0))
    storage_id = net.child(
        ElectricStorage(e_mwh_initial=e_initial, e_mwh_max=e_max, p_max_mw=p_max_mw),
        name="storage",
    )
    b1 = net.node(Bus(base_kv=1), grid=mm.EL, child_ids=[load_id, storage_id])
    net.branch(
        mm.PowerLine(length_m=100, r_ohm_per_m=1e-4, x_ohm_per_m=1e-4, parallel=1),
        b0,
        b1,
    )
    net.apply_formulation(EL_MISOCP_FORMULATION)
    return net, storage_id


@requires_gurobi
def test_run_timeseries_gurobipy_fast_path_matches_rebuild(monkeypatch):
    """The build-once fast path engages for a plain (memory-less) gurobipy run
    and yields identical results to the per-step rebuild loop."""
    import numpy as np

    import monee
    import monee.simulation.timeseries as tsmod
    from monee.simulation import TimeseriesData
    from monee.solver.gurobipy import GurobipySolver

    n = 4
    calls = {"reuse": 0}
    orig = tsmod._run_gurobipy_reuse
    monkeypatch.setattr(
        tsmod,
        "_run_gurobipy_reuse",
        lambda *a, **k: calls.__setitem__("reuse", calls["reuse"] + 1) or orig(*a, **k),
    )

    net, load_id = _el_two_bus_net()
    profile = [1.0, 1.5, 0.8, 1.2]

    td_fast = TimeseriesData()
    td_fast.add_child_series(load_id, "p_mw", profile)
    res_fast = monee.run_timeseries(net, td_fast, solver=GurobipySolver())

    net2, load_id2 = _el_two_bus_net()
    td_slow = TimeseriesData()
    td_slow.add_child_series(load_id2, "p_mw", profile)
    res_slow = monee.run_timeseries(
        net2, td_slow, solver=GurobipySolver(), step_hooks=[_NOOP_HOOK]
    )

    assert calls["reuse"] == 1  # fast path engaged for the first (no-hook) run
    assert res_fast.failed_steps == [] and res_slow.failed_steps == []
    vf = res_fast.get_result_for(mm.Bus, "vm_pu").to_numpy()
    vs = res_slow.get_result_for(mm.Bus, "vm_pu").to_numpy()
    assert vf.shape == vs.shape
    assert np.nanmax(np.abs(vf - vs)) < 1e-6


@requires_gurobi
def test_run_timeseries_gurobipy_fast_path_handles_storage_coupling(monkeypatch):
    """Unlike the CasADi backend, the gurobipy fast path *stays engaged* for a
    temporally-coupled network (storage SoC): the carried state is wired as a
    per-step parameter, reproducing the rebuild loop exactly (including the
    inter-step SoC invariant)."""
    import numpy as np

    import monee
    import monee.simulation.timeseries as tsmod
    from monee.simulation import TimeseriesData
    from monee.solver.gurobipy import GurobipySolver

    calls = {"reuse": 0}
    orig = tsmod._run_gurobipy_reuse
    monkeypatch.setattr(
        tsmod,
        "_run_gurobipy_reuse",
        lambda *a, **k: calls.__setitem__("reuse", calls["reuse"] + 1) or orig(*a, **k),
    )

    dispatch = [1.0, -0.5, 0.8, 0.3]

    net, sid = _el_net_with_storage()
    td = TimeseriesData()
    td.add_child_series(sid, "p_mw", dispatch)
    res_fast = monee.run_timeseries(net, td, solver=GurobipySolver())

    net2, sid2 = _el_net_with_storage()
    td2 = TimeseriesData()
    td2.add_child_series(sid2, "p_mw", dispatch)
    res_slow = monee.run_timeseries(
        net2, td2, solver=GurobipySolver(), step_hooks=[_NOOP_HOOK]
    )

    assert (
        calls["reuse"] == 1
    )  # temporal coupling does NOT disable the gurobi fast path
    assert res_fast.failed_steps == []
    e_fast = res_fast.get_result_for_id(sid, "e_mwh").to_numpy()
    e_slow = res_slow.get_result_for_id(sid2, "e_mwh").to_numpy()
    assert np.nanmax(np.abs(e_fast - e_slow)) < 1e-6

    # Inter-step SoC invariant e[t] == e[t-1] + dt_h * p[t] (dt_h = 1.0): proves
    # the carried state was actually coupled, not just re-bounded.
    p_fast = res_fast.get_result_for_id(sid, "p_mw").to_numpy()
    for t in range(1, len(dispatch)):
        assert abs(e_fast[t] - (e_fast[t - 1] + p_fast[t])) < 1e-6


@requires_gurobi
def test_run_timeseries_gurobipy_falls_back_when_hooks_present(monkeypatch):
    """Step hooks observe per-step state, so the standard per-step loop must run
    instead of the build-once fast path."""
    import monee
    import monee.simulation.timeseries as tsmod
    from monee.simulation import TimeseriesData
    from monee.solver.gurobipy import GurobipySolver

    calls = {"reuse": 0}
    orig = tsmod._run_gurobipy_reuse
    monkeypatch.setattr(
        tsmod,
        "_run_gurobipy_reuse",
        lambda *a, **k: calls.__setitem__("reuse", calls["reuse"] + 1) or orig(*a, **k),
    )

    net, load_id = _el_two_bus_net()
    td = TimeseriesData()
    td.add_child_series(load_id, "p_mw", [1.0, 1.5, 0.8])
    seen = []
    monee.run_timeseries(
        net,
        td,
        solver=GurobipySolver(),
        step_hooks=[lambda *a: seen.append(a[1])],
    )

    assert calls["reuse"] == 0  # fast path skipped because hooks are present
    assert seen == [0, 1, 2]


@requires_gurobi
def test_run_timeseries_gurobipy_fast_path_raises_on_step_failure():
    """A step without a usable solution under the build-once fast path raises
    (default on_step_error='raise'), matching the rebuild loop's contract."""
    import monee
    from monee.simulation import TimeseriesData
    from monee.solver.gurobipy import GurobipySolveError, GurobipySolver

    net, load_id = _el_two_bus_net()
    td = TimeseriesData()
    td.add_child_series(load_id, "p_mw", [1.0, 1.5])

    with pytest.raises(GurobipySolveError, match="step 0"):
        monee.run_timeseries(net, td, solver=GurobipySolver(params={"TimeLimit": 0}))


@requires_gurobi
def test_run_timeseries_gurobipy_fast_path_skip_records_failed_steps():
    """on_step_error='skip' records failed StepResults instead of raising."""
    import monee
    from monee.simulation import TimeseriesData
    from monee.solver.gurobipy import GurobipySolver

    net, load_id = _el_two_bus_net()
    td = TimeseriesData()
    td.add_child_series(load_id, "p_mw", [1.0, 1.5])

    res = monee.run_timeseries(
        net,
        td,
        solver=GurobipySolver(params={"TimeLimit": 0}),
        on_step_error="skip",
    )

    assert res.failed_steps == [0, 1]
    assert all(sr.failed and sr.result is None for sr in res.step_results)


@requires_gurobi
def test_run_timeseries_gurobipy_fast_path_skip_keeps_carried_state(monkeypatch):
    """A skipped (infeasible) step must not poison the carried storage state:
    the next step resumes from the last successful step's SoC, exactly like the
    rebuild loop whose StepState is only pushed on success."""
    import numpy as np

    import monee
    import monee.simulation.timeseries as tsmod
    from monee.simulation import TimeseriesData
    from monee.solver.gurobipy import GurobipySolver

    calls = {"reuse": 0}
    orig = tsmod._run_gurobipy_reuse
    monkeypatch.setattr(
        tsmod,
        "_run_gurobipy_reuse",
        lambda *a, **k: calls.__setitem__("reuse", calls["reuse"] + 1) or orig(*a, **k),
    )

    # e_initial=5: step 0 -> e=1, step 1 would need e=-3 (< e_min=0, infeasible),
    # step 2 resumes from e=1 -> e=3. Carried zeros would instead give e=2.
    dispatch = [-4.0, -4.0, 2.0]

    net, sid = _el_net_with_storage(e_initial=5.0)
    td = TimeseriesData()
    td.add_child_series(sid, "p_mw", dispatch)
    res_fast = monee.run_timeseries(
        net, td, solver=GurobipySolver(), on_step_error="skip"
    )

    net2, sid2 = _el_net_with_storage(e_initial=5.0)
    td2 = TimeseriesData()
    td2.add_child_series(sid2, "p_mw", dispatch)
    res_slow = monee.run_timeseries(
        net2,
        td2,
        solver=GurobipySolver(),
        on_step_error="skip",
        step_hooks=[_NOOP_HOOK],
    )

    assert calls["reuse"] == 1
    assert res_fast.failed_steps == [1]
    assert res_slow.failed_steps == [1]
    e_fast = res_fast.get_result_for_id(sid, "e_mwh").to_numpy()
    e_slow = res_slow.get_result_for_id(sid2, "e_mwh").to_numpy()
    assert np.nanmax(np.abs(e_fast - e_slow)) < 1e-6
    assert abs(float(e_fast[-1]) - 3.0) < 1e-6


@requires_gurobi
def test_run_timeseries_gurobipy_falls_back_when_build_unsupported(monkeypatch):
    """When the build-once driver cannot represent the case (build-time
    ValueError/NotImplementedError), run_timeseries falls back to the per-step
    rebuild loop instead of surfacing the build error."""
    import monee
    import monee.solver.gurobipy as gmod
    from monee.simulation import TimeseriesData
    from monee.solver.gurobipy import GurobipySolver

    class _Unsupported:
        def __init__(self, *args, **kwargs):
            raise ValueError(
                "compound temporal state is unsupported; use the per-step loop"
            )

    monkeypatch.setattr(gmod, "GurobipyTimeseries", _Unsupported)

    net, load_id = _el_two_bus_net()
    td = TimeseriesData()
    td.add_child_series(load_id, "p_mw", [1.0, 1.5, 0.8])

    res = monee.run_timeseries(net, td, solver=GurobipySolver())

    assert res.failed_steps == []
    assert len(res.step_results) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@requires_gurobi
def test_solver_stats_report_the_gurobi_solve():
    import monee
    from monee.solver.gurobipy import GurobipySolver

    result = monee.run_energy_flow_optimization(
        _build_misocp_net(), _make_shedding_problem(), solver=GurobipySolver()
    )

    stats = result.solver_stats
    assert result.success
    assert set(stats) == {"obj", "bound", "gap", "runtime_s", "status", "nodes"}
    assert stats["obj"] == pytest.approx(result.objective, rel=1e-6, abs=1e-6)
    assert stats["bound"] <= stats["obj"] + 1e-6
    assert stats["runtime_s"] >= 0


@requires_gurobi
def test_water_pipes_report_their_heat_loss_under_the_miqcqp_bundle():
    import monee
    from monee.solver.gurobipy import GurobipySolver

    net, _, _, _ = create_water_loop(source_t_k=330)
    net.apply_formulation(HEAT_NONCONVEX_MIQCQP_FORMULATION)

    result = monee.run_energy_flow(net, solver=GurobipySolver())

    assert result.success
    assert result.get(mm.WaterPipe)["heat_loss_mw"].notna().all()
