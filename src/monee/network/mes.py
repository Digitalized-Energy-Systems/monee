import math
import random
import warnings
from types import SimpleNamespace

import networkx as nx
from geopy import distance

import monee.express as mx
import monee.model as mm
import monee.model.phys.core.hydraulics as hyd
from monee.model.grid import DEFAULT_GAS_HHV_MJ_PER_KG
from monee.model.phys.nonlinear.gf import reference_gas_density

REF_PA = 1000000
REF_TEMP = 356
DEFAULT_LENGTH = 100
GAS_HHV_MJ_PER_KG = DEFAULT_GAS_HHV_MJ_PER_KG


def _node_power_load_mw(power_net: mm.Network, node):
    p_mw = 0.0
    for child in power_net.childs_by_ids(node.child_ids):
        if isinstance(child.model, mm.PowerLoad):
            p_mw += float(getattr(child.model, "p_mw", 0.0) or 0.0)
    return p_mw


def _node_power_gen_mw(power_net: mm.Network, node):
    """|generation| at *node* from PowerGenerator + GridFormingGenerator.
    Excludes ExtPowerGrid (its p_mw is a free slack Var pre-solve)."""
    p_mw = 0.0
    for child in power_net.childs_by_ids(node.child_ids):
        model = child.model
        if isinstance(model, mm.PowerGenerator):
            p_mw += abs(float(getattr(model, "p_mw", 0.0) or 0.0))
        elif isinstance(model, mm.GridFormingGenerator):
            p_mw += abs(float(model.p_mw.max or 0.0))
    return p_mw


# Bus couplers / transformer stubs have zero-length power branches (and
# co-located endpoints, so the geodesic fallback is ~0 too). A pipe derived
# from them would divide by zero in the Weymouth denominator (dp^2 ~ L*m^2/D^5);
# floor every builder-derived FINAL pipe length (after length_scale) to 1 m.
MIN_PIPE_LENGTH_M = 1.0

PIPE_ROUGHNESS_M = 0.001


def _floor_length(length_m: float) -> float:
    return max(MIN_PIPE_LENGTH_M, float(length_m))


def _fallback_length(branch, node1, node2, default_length=DEFAULT_LENGTH):
    """Branch length [m]: ``length_m`` if set, else geodesic distance between
    the endpoint positions, else the default length."""
    length = getattr(branch.model, "length_m", None)
    if length is not None:
        return float(length)
    if node1.position is not None and node2.position is not None:
        return distance.distance(node1.position, node2.position).m
    return float(default_length)


def get_length(
    net: mm.Network, branch, node1_id, node2_id, default_length=DEFAULT_LENGTH
):
    return _fallback_length(
        branch, net.node_by_id(node1_id), net.node_by_id(node2_id), default_length
    )


def _length_weight(branch, node_from, node_to):
    return _fallback_length(branch, node_from, node_to)


def _resolve_backbone_weight(weight):
    return _length_weight if weight == "length" else weight


def _bfs_parents_and_order(graph, root):
    """BFS parent map of ``graph`` rooted at ``root`` plus the node order for
    leaf-to-root subtree accumulation (reversed topological order)."""
    undirected = nx.Graph(graph)
    parent = {root: None}
    for p, c in nx.bfs_edges(undirected, source=root):
        parent[c] = p
    order = list(reversed(list(nx.topological_sort(nx.bfs_tree(undirected, root)))))
    return parent, order


def _downstream_node(parent, branch):
    """The branch endpoint whose tree-parent is the other endpoint."""
    if parent.get(branch.to_node_id) == branch.from_node_id:
        return branch.to_node_id
    return branch.from_node_id


def _capacity_diameter(mass_flow_kgs, headroom, density_kg_per_m3, v_mps, floor_m):
    """Smallest pipe diameter [m] carrying ``mass_flow_kgs`` (with headroom)
    at the design velocity, floored at ``floor_m``."""
    d = hyd.calc_min_diameter_for_mass_flow(
        mass_flow_kgs * headroom, density_kg_per_m3, v_mps
    )
    return max(d, floor_m)


def pressure_budget_diameter(
    mass_flow_kgs, length_m, dp_pa, density_kg_per_m3, roughness_m, floor_m
):
    """Smallest pipe diameter [m] whose Darcy drop over ``length_m`` at
    ``mass_flow_kgs`` stays inside ``dp_pa``, floored at ``floor_m``; the
    pressure criterion of the automatic diameter sizing
    (``auto_diameter_pressure_budget_pu``).

    The fully rough friction factor
    (:func:`~monee.model.phys.core.hydraulics.friction_at_high_re`) is a lower
    bound on the Colebrook factor, so in smooth or transitional flow the
    actual drop is larger than ``dp_pa``.

    Inverts :math:`\\Delta p = 8 f L m^2 / (\\rho \\pi^2 D^5)`. The friction
    factor depends on the diameter it is being solved for, so the fixed point is
    iterated; it converges in two to three passes because ``f`` moves by a few
    percent per decade of ``D``."""
    if mass_flow_kgs <= 0 or length_m <= 0 or dp_pa <= 0 or density_kg_per_m3 <= 0:
        return floor_m
    d = floor_m
    for _ in range(6):
        f = hyd.friction_at_high_re(d, roughness_m) or 0.02
        d_next = max(
            floor_m,
            (
                8.0
                * f
                * length_m
                * mass_flow_kgs**2
                / (density_kg_per_m3 * math.pi**2 * dp_pa)
            )
            ** 0.2,
        )
        if abs(d_next - d) <= 1e-6:
            return d_next
        d = d_next
    return d


def _warn_if_trunk_undersized(trunk_kgs, diameter_m, heat_grid, v_mps):
    """Warn when the flat pipe diameter cannot carry the whole design flow at
    the grid's design velocity, which makes the DHS overlay infeasible.

    Only reachable with ``auto_diameter=False``: demand-based sizing is the
    default, and it never leaves a pipe below its own capacity diameter."""
    if trunk_kgs <= 0:
        return
    required_m = hyd.calc_min_diameter_for_mass_flow(
        trunk_kgs, heat_grid.fluid_density_kg_per_m3, v_mps
    )
    if required_m <= diameter_m:
        return
    warnings.warn(
        f"The heat overlay carries {trunk_kgs:.1f} kg/s through flat "
        f"{diameter_m} m pipes, which needs {required_m:.2f} m to stay at the "
        f"{v_mps} m/s design velocity. The Darcy pressure drop will push the "
        "junctions outside their bounds and the solve is likely infeasible. "
        "Pass auto_diameter=True, a larger default_diameter_m, or lower "
        "heat_load_share. The how-to/generate_mes docs page explains the "
        "sizing criteria.",
        stacklevel=2,
    )


def _demand_supply_terminals(power_net, slack_node_id):
    """Buses a Steiner backbone must connect: the slack plus every bus that
    carries electrical load or generation."""
    terminals = {slack_node_id}
    for node in power_net.nodes:
        if (
            _node_power_load_mw(power_net, node) > 0
            or _node_power_gen_mw(power_net, node) > 0
        ):
            terminals.add(node.id)
    return terminals


def _make_backbone(power_net, slack_node_id, method, weight):
    """Spanning-tree (default) or Steiner backbone of ``power_net`` used as the
    shared gas/heat layout skeleton."""
    weight_fn = _resolve_backbone_weight(weight)
    if method == "steiner":
        return mm.to_backbone(
            power_net,
            method="steiner",
            weight=weight_fn,
            terminals=_demand_supply_terminals(power_net, slack_node_id),
        )
    return mm.to_backbone(power_net, method="span", weight=weight_fn)


def create_heat_net_for_power(
    power_net,
    target_net,
    heat_deployment_rate,
    mass_flow_rate_kgs=0.075,
    default_diameter_m=0.12,
    length_scale=1,
    default_length=DEFAULT_LENGTH,
    power_scale=1,
    design_flow_headroom=1.5,
    seed=None,
):
    """Legacy randomized heat layer; prefer
    :func:`create_heat_supply_return_net_for_power` for new networks."""
    rng = random.Random(seed)
    heat_grid = mm.create_water_grid("water", t_ref_k=REF_TEMP, pressure_ref_pa=REF_PA)
    target_net.set_default_grid("water", heat_grid)

    power_net_as_st = mm.to_spanning_tree(power_net)
    bus_index_to_junction_index = {}
    bus_index_to_end_junction_index = {}
    node_demand_kgs = {}

    def _create_random_sink(node_id, junc_id):
        sink_mass_flow = (
            mass_flow_rate_kgs + rng.random() * mass_flow_rate_kgs / 10  # NOSONAR
        )
        node_demand_kgs[node_id] += sink_mass_flow
        mx.create_sink(
            target_net,
            junc_id,
            mass_flow_kgs=sink_mass_flow,
        )

    for node in power_net_as_st.nodes:
        junc_id = mx.create_junction(target_net, position=node.position, grid=heat_grid)
        node_demand_kgs[node.id] = 0.0
        _create_random_sink(node.id, junc_id)
        bus_index_to_junction_index[node.id] = junc_id
        bus_index_to_end_junction_index[node.id] = junc_id
        deployment_c_value = rng.random()  # NOSONAR
        if deployment_c_value < heat_deployment_rate:
            bus_index_to_end_junction_index[node.id] = mx.create_junction(
                target_net, position=node.position, grid=heat_grid
            )
            # Passive: an in-line device on the distribution run - the tree
            # flow is already fixed by the downstream sinks, so a design-flow
            # prescribing HeatExchanger would over-determine the hydraulics.
            # ~80 % of deployed heat components are loads (q_mw > 0), 20 %
            # generators - matching the heat_deployment_rate intent.
            mx.create_passive_heat_exchanger(
                target_net,
                from_node_id=bus_index_to_junction_index[node.id],
                to_node_id=bus_index_to_end_junction_index[node.id],
                q_mw=(-1 if rng.random() > 0.8 else 1)  # NOSONAR
                * 0.1
                * rng.random()  # NOSONAR
                * power_scale,
                diameter_m=default_diameter_m,
            )
            _create_random_sink(node.id, bus_index_to_end_junction_index[node.id])

    # Capacity-based trunk sizing (same design as the auto_diameter mode of
    # create_heat_supply_return_net_for_power): every tree pipe must carry the
    # cumulative downstream sink demand, so size its diameter for that flow at
    # the grid's design velocity_mps - floored at default_diameter_m so leaf pipes
    # are never thinned. Without this, a flat default diameter (or the grid
    # max_mass_flow_kgs) caps the slack trunk below total demand and the net is infeasible
    # by construction.
    root = power_net_as_st.first_node()
    parent, order = _bfs_parents_and_order(power_net_as_st.graph, root)
    subtree_kgs = dict(node_demand_kgs)
    for c in order:
        if parent.get(c) is not None:
            subtree_kgs[parent[c]] += subtree_kgs[c]

    for branch in power_net_as_st.branches:
        downstream = subtree_kgs[_downstream_node(parent, branch)]
        from_node_id = bus_index_to_end_junction_index[branch.from_node_id]
        to_node_id = bus_index_to_junction_index[branch.to_node_id]
        mx.create_water_pipe(
            target_net,
            from_node_id=from_node_id,
            to_node_id=to_node_id,
            diameter_m=_capacity_diameter(
                downstream,
                design_flow_headroom,
                heat_grid.fluid_density_kg_per_m3,
                heat_grid.v_max_mps,
                default_diameter_m,
            ),
            length_m=_floor_length(
                get_length(
                    target_net,
                    branch,
                    from_node_id,
                    to_node_id,
                    default_length=default_length,
                )
                * length_scale
            ),
            temperature_ext_k=296.15,
            roughness_m=0.001,
            grid=heat_grid,
        )
    mx.create_ext_hydr_grid(
        target_net,
        node_id=bus_index_to_junction_index[root],
        t_k=REF_TEMP,
        name="Grid Connection Heat",
    )
    # max_mass_flow_kgs is the grid-level per-branch cap: it must at least admit the slack
    # trunk's design flow or the sized diameters are moot. Leaf pipes stay
    # tightly capped through their velocity_mps-based per-pipe bound.
    heat_grid.max_mass_flow_kgs = max(
        heat_grid.max_mass_flow_kgs, design_flow_headroom * subtree_kgs[root]
    )
    return (bus_index_to_junction_index, bus_index_to_end_junction_index)


def create_gas_net_for_power(
    power_net,
    target_net: mm.Network,
    gas_deployment_rate,
    scaling=1,
    source_scaling=1,
    default_diameter_m=0.3,
    length_scale=1,
    default_length=DEFAULT_LENGTH,
    seed=None,
    gas_type="lgas",
):
    """Legacy randomized gas layer; prefer :func:`create_gas_tree_net_for_power`
    for new networks."""
    rng = random.Random(seed)
    gas_grid = mm.create_gas_grid(
        "gas", type=gas_type, t_ref_k=REF_TEMP, pressure_ref_pa=REF_PA
    )

    target_net.set_default_grid("gas", gas_grid)

    power_net_as_st = mm.to_spanning_tree(power_net)
    bus_index_to_junction_index = {}
    for node in power_net_as_st.nodes:
        junc_id = mx.create_junction(target_net, position=node.position, grid=gas_grid)
        bus_index_to_junction_index[node.id] = junc_id
    for branch in power_net_as_st.branches:
        from_node_id = bus_index_to_junction_index[branch.from_node_id]
        to_node_id = bus_index_to_junction_index[branch.to_node_id]
        mx.create_gas_pipe(
            target_net,
            from_node_id=from_node_id,
            to_node_id=to_node_id,
            diameter_m=default_diameter_m * scaling,
            length_m=_floor_length(
                get_length(
                    target_net,
                    branch,
                    from_node_id,
                    to_node_id,
                    default_length=default_length,
                )
                * length_scale
            ),
            grid=gas_grid,
        )
    for node in power_net_as_st.nodes:
        deployment_c_value = rng.random()  # NOSONAR
        if deployment_c_value <= gas_deployment_rate:
            mx.create_sink(
                target_net,
                bus_index_to_junction_index[node.id],
                mass_flow_kgs=round((0.1 + 0.5 * rng.random()) * scaling, 2),  # NOSONAR
            )
    mx.create_source(
        target_net,
        node_id=bus_index_to_junction_index[power_net_as_st.first_node()],
        mass_flow_kgs=10 * scaling * source_scaling,
    )
    mx.create_ext_hydr_grid(
        target_net,
        node_id=bus_index_to_junction_index[power_net_as_st.first_node()],
        t_k=REF_TEMP,
        name="Grid Connection Gas",
    )
    return bus_index_to_junction_index


def create_monee_benchmark_net():
    seed = 9002
    pn = mm.Network(el_model=mm.PowerGrid(name="power", sn_mva=100))

    child_models = [
        mm.PowerGenerator(p_mw=10, q_mvar=0, regulation=0.5),
        mm.ExtPowerGrid(p_mw=10, q_mvar=0, vm_pu=1, va_degree=0),
        mm.PowerLoad(p_mw=10, q_mvar=0),
        mm.PowerLoad(p_mw=20, q_mvar=0),
        mm.PowerLoad(p_mw=20, q_mvar=0),
        mm.PowerGenerator(p_mw=30, q_mvar=0, regulation=0.5),
        mm.GridFormingGenerator(p_mw_max=50, q_mvar_max=50),
    ]
    nodes = [
        pn.node(mm.Bus(base_kv=120), mm.EL, child_ids=[pn.child(model)])
        for model in child_models
    ]
    # 0.319 kA \approx pandapower's NA2XS2Y 1x240 cable rating.
    max_i_ka = 0.319
    for a, b in [(0, 1), (1, 2), (1, 5), (2, 3), (3, 4), (3, 6)]:
        pn.branch(
            mm.PowerLine(
                length_m=100,
                r_ohm_per_m=0.00007,
                x_ohm_per_m=0.00007,
                max_i_ka=max_i_ka,
                parallel=1,
            ),
            nodes[a],
            nodes[b],
        )

    new_mes = pn.copy()

    # gas
    bus_to_gas_junc = create_gas_net_for_power(pn, new_mes, 1, scaling=1, seed=seed)

    # # # heat
    bus_index_to_junction_index, _ = create_heat_net_for_power(
        pn, new_mes, 1, mass_flow_rate_kgs=1, default_diameter_m=0.16, seed=seed + 1
    )
    water_juncs = []
    for sink_kgs in (0.05, 0.05, 0.06):
        junc = mx.create_water_junction(new_mes)
        mx.create_sink(
            new_mes,
            junc,
            mass_flow_kgs=sink_kgs,
        )
        if water_juncs:
            mx.create_passive_heat_exchanger(
                new_mes,
                from_node_id=water_juncs[-1],
                to_node_id=junc,
                q_mw=0.03,
                diameter_m=0.16,
            )
        water_juncs.append(junc)
    mx.create_p2g(
        new_mes,
        from_node_id=nodes[4],
        to_node_id=bus_to_gas_junc[nodes[4]],
        efficiency=0.7,
        mass_flow_setpoint_kgs=1,
        regulation=0,
    )
    # CHP compounds discharge the heated water at heat_return_node_id. Here the
    # sink-only side chain (water_juncs) has no water source of its own,
    # so it must sit on the discharge side: the CHP draws from the main heat
    # net and feeds the chain's sinks/exchangers.
    mx.create_chp(
        new_mes,
        power_node_id=nodes[1],
        heat_node_id=bus_index_to_junction_index[nodes[0]],
        heat_return_node_id=water_juncs[0],
        gas_node_id=bus_to_gas_junc[nodes[3]],
        mass_flow_setpoint_kgs=0.005,
        diameter_m=0.1,
        efficiency_power=0.5,
        efficiency_heat=0.5,
        regulation=1,
    )
    mx.create_g2p(
        new_mes,
        from_node_id=bus_to_gas_junc[nodes[1]],
        to_node_id=nodes[1],
        efficiency=0.9,
        p_mw_setpoint=2,
        regulation=0,
    )
    mx.create_g2p(
        new_mes,
        from_node_id=bus_to_gas_junc[nodes[6]],
        to_node_id=nodes[6],
        efficiency=0.9,
        p_mw_setpoint=1,
        regulation=0,
    )
    for a, b in [(4, 0), (5, 2)]:
        new_mes.branch(
            mm.PowerLine(
                length_m=100,
                r_ohm_per_m=0.00007,
                x_ohm_per_m=0.00007,
                parallel=1,
                backup=True,
                on_off=0,
                max_i_ka=max_i_ka,
            ),
            nodes[a],
            nodes[b],
        )
    return new_mes


def create_mv_multi_cigre():
    import pandapower.networks as pn

    from monee.io.from_pandapower import from_pandapower_net

    seed = 9004
    pnet = pn.create_cigre_network_mv(with_der="pv_wind")

    monee_net = from_pandapower_net(pnet)
    new_mes = monee_net.copy()
    create_gas_net_for_power(
        monee_net,
        new_mes,
        1,
        source_scaling=1,
        default_diameter_m=0.64,
        length_scale=0.001,
        default_length=100000,
        # This reference grid was tuned for the pre-2026 methane-like gas; keep
        # it on that gas so the bench net stays feasible under realistic lgas.
        gas_type="methane",
        seed=seed,
    )
    create_heat_net_for_power(
        monee_net,
        new_mes,
        0.5,
        mass_flow_rate_kgs=25,
        default_diameter_m=0.68,
        power_scale=100,
        length_scale=0.001,
        default_length=100000,
        seed=seed + 1,
    )

    mx.create_power_generator(new_mes, 5, 2, 1)
    mx.create_power_generator(new_mes, 6, 3, 1)

    mx.create_p2g(
        new_mes,
        from_node_id=4,
        to_node_id=21,
        efficiency=0.7,
        mass_flow_setpoint_kgs=0.5,
        regulation=0.1,
    )
    mx.create_chp(
        new_mes,
        power_node_id=2,
        heat_node_id=43,
        heat_return_node_id=44,
        gas_node_id=25,
        mass_flow_setpoint_kgs=0.5,
        diameter_m=0.3,
        efficiency_power=0.58,
        efficiency_heat=0.4,
        regulation=1,
        remove_existing_branch=True,
    )

    new_mes.branch(
        mm.PowerLine(
            length_m=100,
            r_ohm_per_m=0.007,
            x_ohm_per_m=0.007,
            parallel=1,
            backup=True,
            on_off=0,
            max_i_ka=0.319,
        ),
        5,
        2,
    )
    _bound_el_branch_powers(new_mes, s_bound_mva=100.0)
    return new_mes


def _bound_el_branch_powers(net: mm.Network, s_bound_mva: float):
    """Give every unbounded electrical branch power Var finite, system-scale
    bounds. The branch p/q Vars default to (-inf, inf); SCIP then runs spatial
    branch-and-bound on unbounded variables ("cannot guarantee finite
    termination") and may never find an incumbent on the nonconvex AC/coupling
    core - the CIGRE bench net went from a 300 s timeout without any feasible
    solution to solving in seconds once these domains are finite. The bound just
    needs to dominate any physical flow (~2x the total system demand)."""
    for branch in net.branches:
        model = branch.model
        for attr in ("p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar"):
            var = getattr(model, attr, None)
            if var is not None and hasattr(var, "min"):
                if var.min is None:
                    var.min = -s_bound_mva
                if var.max is None:
                    var.max = s_bound_mva


def _add_gas_mesh_pipes(
    target_net,
    bus_index_to_junction_index,
    gas_grid,
    extra_mesh_pipes,
    mesh_diameter_factor,
    mesh_length_factor,
    default_diameter_m,
    default_length,
    length_scale,
    mesh_seed,
):
    # Add resilience tie pipes: pick non-adjacent junction pairs uniformly
    # at random and connect them with a smaller-diameter / longer pipe.
    # The point is to give every junction more than one path to the
    # slack so single pipe failures don't isolate large subtrees - the
    # main reason additive CPs underperform on a tree layout.
    rng = random.Random(mesh_seed)
    junctions = list(bus_index_to_junction_index.values())
    existing_pairs = set()
    for branch in target_net.branches:
        if isinstance(branch.model, mm.GasPipe):
            a, b = branch.from_node_id, branch.to_node_id
            existing_pairs.add(frozenset((a, b)))
    candidates = [
        (j1, j2)
        for i, j1 in enumerate(junctions)
        for j2 in junctions[i + 1 :]
        if frozenset((j1, j2)) not in existing_pairs
    ]
    rng.shuffle(candidates)  # NOSONAR
    for j1, j2 in candidates[:extra_mesh_pipes]:
        mx.create_gas_pipe(
            target_net,
            from_node_id=j1,
            to_node_id=j2,
            diameter_m=default_diameter_m * mesh_diameter_factor,
            length_m=_floor_length(default_length * mesh_length_factor * length_scale),
            grid=gas_grid,
        )


def _gas_sink_kgs(power_net, tree, gas_load_share, min_load_kgs, gas_hhv_mj) -> dict:
    """Per-bus gas sink demand [kg/s]. Computed up front (not inline at sink
    creation) so capacity-based pipe sizing can sum it over each subtree."""
    bus_sink_kgs = {}
    for node in tree.nodes:
        p_load_mw = _node_power_load_mw(power_net, node)
        if p_load_mw > 0 and gas_load_share > 0:
            bus_sink_kgs[node.id] = round(
                max(min_load_kgs, p_load_mw * gas_load_share / gas_hhv_mj), 4
            )
    return bus_sink_kgs


def _subtree_totals(graph, root, bus_sink_kgs):
    """``(parent, subtree_kgs, subtree_consumers)``: each bus's tree parent, and
    the sink flow and number of demand junctions in the subtree it roots."""
    parent, order = _bfs_parents_and_order(graph, root)
    subtree_kgs = {nid: bus_sink_kgs.get(nid, 0.0) for nid in parent}
    subtree_consumers = {nid: (1 if nid in bus_sink_kgs else 0) for nid in parent}
    for c in order:
        if parent.get(c) is not None:
            subtree_kgs[parent[c]] += subtree_kgs[c]
            subtree_consumers[parent[c]] += subtree_consumers[c]
    return parent, subtree_kgs, subtree_consumers


def _gas_diameter_rule(
    gas_grid,
    diameter_tiers,
    auto_diameter,
    design_v_mps,
    headroom,
    min_diameter_m,
    default_diameter_m,
):
    """``diameter(n_consumers, kgs)`` of a tree pipe feeding a subtree with that
    many demand junctions and that sink flow."""
    if diameter_tiers:
        # Descending threshold order so the first match is the widest tier.
        tiers = sorted(diameter_tiers, key=lambda t: t[0], reverse=True)
        return lambda n_consumers, _kgs: _tier_diameter(tiers, n_consumers)
    if auto_diameter:
        design_v = (
            design_v_mps
            if design_v_mps is not None
            else getattr(gas_grid, "v_max_mps", 20.0)
        )
        gas_density = reference_gas_density(gas_grid)
        return lambda _n, kgs: _capacity_diameter(
            kgs, headroom, gas_density, design_v, min_diameter_m
        )
    return lambda _n, _kgs: default_diameter_m


def _tier_diameter(tiers, n_consumers):
    for thresh, dia in tiers:
        if n_consumers >= thresh:
            return dia
    return tiers[-1][1]


def _add_gas_sinks_and_sources(
    target_net,
    power_net,
    tree,
    junction_of,
    bus_sink_kgs,
    gas_gen_share,
    min_source_kgs,
    gas_hhv_mj,
):
    for node in tree.nodes:
        if node.id in bus_sink_kgs:
            mx.create_sink(
                target_net,
                junction_of[node.id],
                mass_flow_kgs=bus_sink_kgs[node.id],
            )

        p_gen_mw = _node_power_gen_mw(power_net, node)
        if p_gen_mw > 0 and gas_gen_share > 0:
            mass_flow_kgs = max(min_source_kgs, p_gen_mw * gas_gen_share / gas_hhv_mj)
            mx.create_source(
                target_net,
                node_id=junction_of[node.id],
                mass_flow_kgs=round(mass_flow_kgs, 4),
            )


def create_gas_tree_net_for_power(
    power_net: mm.Network,  # NOSONAR
    target_net: mm.Network,
    gas_load_share=3.0,
    gas_gen_share=1.0,
    default_diameter_m=0.3,
    length_scale=1,
    default_length=DEFAULT_LENGTH,
    min_load_kgs=1.8e-4,
    min_source_kgs=1.8e-4,
    slack_node_id=None,
    extra_mesh_pipes=0,
    mesh_diameter_factor=0.5,
    mesh_length_factor=2.0,
    mesh_seed=None,
    auto_diameter=False,
    auto_diameter_v_mps=None,
    auto_diameter_headroom=1.5,
    auto_min_diameter_m=0.02,
    pressure_ref_pa=REF_PA,
    pressure_ambient_pa=0.0,
    diameter_tiers=None,
    backbone_method="span",
    backbone_weight=None,
):
    """Build a gas grid on the spanning tree of ``power_net``.

    ``pressure_ref_pa`` / ``pressure_ambient_pa`` set the gas grid's reference
    (nominal) pressure and the absolute/gauge convention (see
    :func:`monee.model.grid.create_gas_grid`); the defaults reproduce the
    historical 10 bar absolute grid.

    ``diameter_tiers`` (default ``None``) selects a realistic trunk->branch->
    service diameter taper instead of flow-based ``auto_diameter`` or the flat
    ``default_diameter_m``. It is a list of ``(min_downstream_consumers,
    diameter_m)`` pairs, sorted by descending threshold; each tree pipe is sized
    by the number of demand-bearing junctions in the subtree it feeds, so mains
    near the slack come out wide (many consumers) and leaf service pipes narrow.
    At LV gas demands (grams/s) flow never sets the pipe size, so a structural
    tier schedule is the realistic sizing rule rather than hydraulics.

    Loads/generators are sized from electrical magnitudes via ``gas_load_share`` /
    ``gas_gen_share`` and the HHV; ``extra_mesh_pipes`` add tie-lines so a single
    failure doesn't isolate a subtree. ``min_load_kgs`` / ``min_source_kgs``
    floor per-bus values at ~10 kW thermal.

    ``auto_diameter`` (default off) sizes each tree pipe to the cumulative
    downstream sink demand it must carry, instead of the flat
    ``default_diameter_m``.  The required diameter is the smallest keeping the
    gas design velocity at ``auto_diameter_v_mps`` (defaults to the grid's
    ``v_max_mps``, i.e. the same 20 m/s cap the gas formulation enforces) after a
    ``auto_diameter_headroom`` margin on the flow, floored at
    ``auto_min_diameter_m`` (default 0.02 m, a DN20 service pipe, so leaf pipes
    stay realistic rather than collapsing to zero).  Without it, the flat 0.3 m
    default over LV-scale demands (~0.03 kg/s) makes the Weymouth pressure drop
    (dp^2 ~ L*f*m^2/D^5) vanish - the gas hydraulics never move regardless of load.
    Mirrors the ``auto_diameter`` mode of
    :func:`create_heat_supply_return_net_for_power`.

    Returns ``{power_node_id -> gas_junction_id}``.
    """
    gas_grid = mm.create_gas_grid(
        "gas",
        type="lgas",
        t_ref_k=REF_TEMP,
        pressure_ref_pa=pressure_ref_pa,
        pressure_ambient_pa=pressure_ambient_pa,
    )
    target_net.set_default_grid("gas", gas_grid)
    # HHV [MJ/kg] of this grid's gas fluid (sizing matches the gas physics).
    gas_hhv_mj = gas_grid.higher_heating_value_kwh_per_kg * 3.6

    slack_node = slack_node_id if slack_node_id is not None else power_net.first_node()
    power_net_as_st = _make_backbone(
        power_net, slack_node, backbone_method, backbone_weight
    )

    bus_index_to_junction_index = {}
    for node in power_net_as_st.nodes:
        bus_index_to_junction_index[node.id] = mx.create_junction(
            target_net, position=node.position, grid=gas_grid
        )

    bus_sink_kgs = _gas_sink_kgs(
        power_net, power_net_as_st, gas_load_share, min_load_kgs, gas_hhv_mj
    )

    # Capacity-based diameter: size every tree pipe for its cumulative downstream
    # sink demand at the gas design velocity, so the Weymouth drop (~ L*f*m^2/D^5)
    # stays physical instead of vanishing under a flat oversized diameter. The
    # subtree totals mirror the heat net's auto_diameter accumulation.
    parent: dict = {}
    subtree_kgs: dict = {}
    subtree_consumers: dict = {}
    if auto_diameter or diameter_tiers:
        parent, subtree_kgs, subtree_consumers = _subtree_totals(
            power_net_as_st.graph, slack_node, bus_sink_kgs
        )
    pipe_diameter = _gas_diameter_rule(
        gas_grid,
        diameter_tiers,
        auto_diameter,
        auto_diameter_v_mps,
        auto_diameter_headroom,
        auto_min_diameter_m,
        default_diameter_m,
    )

    for branch in power_net_as_st.branches:
        from_id = bus_index_to_junction_index[branch.from_node_id]
        to_id = bus_index_to_junction_index[branch.to_node_id]
        downstream_node = _downstream_node(parent, branch)
        diameter_m = pipe_diameter(
            subtree_consumers.get(downstream_node), subtree_kgs.get(downstream_node)
        )
        mx.create_gas_pipe(
            target_net,
            from_node_id=from_id,
            to_node_id=to_id,
            diameter_m=diameter_m,
            length_m=_floor_length(
                get_length(
                    target_net,
                    branch,
                    from_id,
                    to_id,
                    default_length=default_length,
                )
                * length_scale
            ),
            grid=gas_grid,
        )

    _add_gas_sinks_and_sources(
        target_net,
        power_net,
        power_net_as_st,
        bus_index_to_junction_index,
        bus_sink_kgs,
        gas_gen_share,
        min_source_kgs,
        gas_hhv_mj,
    )

    if extra_mesh_pipes > 0:
        _add_gas_mesh_pipes(
            target_net,
            bus_index_to_junction_index,
            gas_grid,
            extra_mesh_pipes=extra_mesh_pipes,
            mesh_diameter_factor=mesh_diameter_factor,
            mesh_length_factor=mesh_length_factor,
            default_diameter_m=default_diameter_m,
            default_length=default_length,
            length_scale=length_scale,
            mesh_seed=mesh_seed,
        )

    mx.create_ext_hydr_grid(
        target_net,
        node_id=bus_index_to_junction_index[slack_node],
        t_k=REF_TEMP,
        name="Grid Connection Gas",
    )
    return bus_index_to_junction_index


def _scaled_heat_mw(power_mw, share, min_mw):
    """The heat capacity a bus of *power_mw* gets, or ``None`` for none."""
    if power_mw > 0 and share > 0:
        return max(min_mw, power_mw * share)
    return None


class _HeatNetBuilder:
    """The phases of :func:`create_heat_supply_return_net_for_power`, whose
    parameters are the attributes of ``o``. ``build`` runs them in a fixed
    order, which fixes the component ids."""

    def __init__(self, o):
        self.o = o
        self.power_net = o.power_net
        self.target_net = o.target_net

    def build(self):
        o = self.o
        self._create_grid()
        self._layout()
        self._create_supply_tree()
        self._create_consumers()
        self.subtree: dict = {}
        self.subtree_injection: dict = {}
        # The per-pipe cumulative downstream demand feeds both the McCormick-DHS
        # envelopes (node-based mode) and capacity-based pipe sizing
        # (auto_diameter), so compute it whenever either is requested.
        if o.node_based_heat_loads or o.auto_diameter:
            self._design_flows()
        if o.node_based_heat_loads and o.node_heat_gen_share > 0:
            self._create_node_heat_generators()
        self._size()
        self._create_plant()
        if o.node_based_heat_loads:
            self._set_design_flows()
        if o.auto_diameter:
            self._size_supply_pipes()
        else:
            _warn_if_trunk_undersized(
                self.total_load_q * 1e6 / (4180.0 * 30.0),
                o.default_diameter_m,
                self.heat_grid,
                self.auto_v,
            )
        return self.junction_of, self.return_junction

    def _create_grid(self):
        o = self.o
        heat_grid = mm.create_water_grid(
            "water", t_ref_k=REF_TEMP, pressure_ref_pa=REF_PA
        )
        if o.node_based_heat_loads:
            # Tighten McCormick-DHS envelopes
            heat_grid.t_pu_min_env = 0.75
            heat_grid.t_pu_max_env = 1.15
            heat_grid.v_max_mps = 2.0
        self.target_net.set_default_grid("water", heat_grid)
        self.heat_grid = heat_grid
        self.auto_v = (
            o.auto_diameter_v_mps
            if o.auto_diameter_v_mps is not None
            else heat_grid.v_max_mps
        )
        self.auto_floor_m = (
            o.auto_min_diameter_m
            if o.auto_min_diameter_m is not None
            else o.default_diameter_m
        )

    def _layout(self):
        o = self.o
        # Orient supply pipes outward from the slack via BFS so every supply
        # junction has an incoming pipe (McCormick-DHS pins direction).
        self.slack_root = (
            o.slack_node_id
            if o.slack_node_id is not None
            else self.power_net.first_node()
        )
        self.tree = _make_backbone(
            self.power_net, self.slack_root, o.backbone_method, o.backbone_weight
        )
        self.bfs_edges = list(
            nx.bfs_edges(nx.Graph(self.tree.graph), source=self.slack_root)
        )
        if o.node_based_heat_loads:
            self.keep_nodes = self._consumer_paths()
        else:
            self.keep_nodes = {n.id for n in self.tree.nodes}

    def _consumer_paths(self):
        """The buses on the supply paths from the slack to every consumer."""
        consumer_buses = {
            node.id
            for node in self.tree.nodes
            if _node_power_load_mw(self.power_net, node) > 0
            and self.o.heat_load_share > 0
        }
        parent = {self.slack_root: None}
        for p, c in self.bfs_edges:
            parent[c] = p
        keep_nodes = {self.slack_root}
        for cb in consumer_buses:
            n = cb
            while n is not None and n not in keep_nodes:
                keep_nodes.add(n)
                n = parent.get(n)
        return keep_nodes

    def _create_supply_tree(self):
        o, net = self.o, self.target_net
        self.junction_of = {}
        for node in self.tree.nodes:
            if node.id in self.keep_nodes:
                self.junction_of[node.id] = mx.create_junction(
                    net, position=node.position, grid=self.heat_grid
                )
        self.return_junction = mx.create_junction(
            net, position=None, grid=self.heat_grid, name="dhs_return"
        )
        branch_lookup = {}
        for branch in self.tree.branches:
            branch_lookup[(branch.from_node_id, branch.to_node_id)] = branch
            branch_lookup[(branch.to_node_id, branch.from_node_id)] = branch
        # Cache the (from, to) supply-tree edges and the resulting WaterPipe ids
        # so each pipe can be decorated with a tighter ``m_U_design`` once
        # consumer demands are known.
        self.supply_pipe_for_edge = {}
        for p, c in self.bfs_edges:
            if p not in self.keep_nodes or c not in self.keep_nodes:
                continue
            from_id = self.junction_of[p]
            to_id = self.junction_of[c]
            self.supply_pipe_for_edge[(p, c)] = mx.create_water_pipe(
                net,
                from_node_id=from_id,
                to_node_id=to_id,
                diameter_m=o.default_diameter_m,
                length_m=_floor_length(
                    get_length(
                        net,
                        branch_lookup[(p, c)],
                        from_id,
                        to_id,
                        default_length=o.default_length,
                    )
                    * o.length_scale
                ),
                temperature_ext_k=296.15,
                roughness_m=0.001,
                grid=self.heat_grid,
            )

    def _heat_specs(self):
        """``(load_specs, gen_specs)``: ``(supply junction, heat MW)`` of each
        consumer bus and, without node-based loads, each generator bus."""
        o = self.o
        load_specs, gen_specs = [], []
        for node in self.tree.nodes:
            if node.id not in self.junction_of:
                continue
            supply_id = self.junction_of[node.id]
            load_mw = _scaled_heat_mw(
                _node_power_load_mw(self.power_net, node),
                o.heat_load_share,
                o.min_load_mw,
            )
            if load_mw is not None:
                load_specs.append((supply_id, load_mw))
            if not o.node_based_heat_loads:
                gen_mw = _scaled_heat_mw(
                    _node_power_gen_mw(self.power_net, node),
                    o.heat_gen_share,
                    o.min_gen_mw,
                )
                if gen_mw is not None:
                    gen_specs.append((supply_id, gen_mw))
        return load_specs, gen_specs

    def _create_consumers(self):
        o, net = self.o, self.target_net
        self.load_specs, self.gen_specs = self._heat_specs()
        self.total_load_q = sum(q for _, q in self.load_specs)
        total_gen_q_raw = sum(q for _, q in self.gen_specs)
        self.gen_scale = 1.0
        if (
            o.balance_gen_to_load
            and total_gen_q_raw > 0
            and self.total_load_q > total_gen_q_raw
        ):
            self.gen_scale = self.total_load_q / total_gen_q_raw

        # Create the HX-Loads (or node-based HeatLoad children).
        for supply_id, heat_mw in self.load_specs:
            if o.node_based_heat_loads:
                mx.create_heat_load(net, supply_id, q_mw=heat_mw)
                # Design flow same as the LinearHX would compute internally:
                # m = q / (c * dT) with c = 4180 J/(kg*K), dT = 30 K default.
                m_design = heat_mw * 1e6 / (4180.0 * 30.0)
                mx.create_water_sink(net, supply_id, mass_flow_kgs=round(m_design, 6))
            else:
                mx.create_heat_exchanger(
                    net,
                    from_node_id=supply_id,
                    to_node_id=self.return_junction,
                    q_mw=heat_mw,
                )
        # Empty in node-based mode.
        for supply_id, heat_mw_raw in self.gen_specs:
            heat_mw = heat_mw_raw * self.gen_scale
            mx.create_heat_exchanger(
                net,
                from_node_id=self.return_junction,
                to_node_id=supply_id,
                q_mw=-heat_mw,
            )

    def _design_flows(self):
        # HX-Gen branches push their own design flow back up the tree, so pipe
        # sizing takes the larger of the two.
        bus_demand_kgs: dict = {}
        bus_injection_kgs: dict = {}
        for supply_id, heat_mw in self.load_specs:
            m_design = heat_mw * 1e6 / (4180.0 * 30.0)
            bus_demand_kgs[supply_id] = bus_demand_kgs.get(supply_id, 0.0) + m_design
        for supply_id, heat_mw_raw in self.gen_specs:
            m_design = heat_mw_raw * self.gen_scale * 1e6 / (4180.0 * 30.0)
            bus_injection_kgs[supply_id] = (
                bus_injection_kgs.get(supply_id, 0.0) + m_design
            )
        children_of: dict = {}
        for p, c in self.bfs_edges:
            if p in self.keep_nodes and c in self.keep_nodes:
                children_of.setdefault(p, []).append(c)
        self.subtree = self._accumulate(children_of, bus_demand_kgs)
        self.subtree_injection = self._accumulate(children_of, bus_injection_kgs)

    def _accumulate(self, children_of, own_kgs):
        """Per bus: *own_kgs* at its supply junction plus that of every bus
        below it."""
        totals = {}
        stack = [(self.slack_root, False)]
        while stack:
            bus, visited = stack.pop()
            if visited:
                total = own_kgs.get(self.junction_of[bus], 0.0)
                for child_bus in children_of.get(bus, []):
                    total += totals[child_bus]
                totals[bus] = total
            else:
                stack.append((bus, True))
                stack.extend(
                    (child_bus, False) for child_bus in children_of.get(bus, [])
                )
        return totals

    def _create_node_heat_generators(self):
        o = self.o
        for node in self.tree.nodes:
            if node.id not in self.junction_of:
                continue
            p_gen_mw = _node_power_gen_mw(self.power_net, node)
            if p_gen_mw <= 0:
                continue
            heat_mw = max(o.min_gen_mw, p_gen_mw * o.node_heat_gen_share)
            m_downstream = self.subtree.get(node.id, 0.0)
            q_cap_mw = 4180.0 * m_downstream * 30.0 / 1e6
            if q_cap_mw <= 0:
                # No downstream consumers - no heat can be transported.
                continue
            mx.create_heat_generator(
                self.target_net,
                node_id=self.junction_of[node.id],
                q_mw=round(min(heat_mw, q_cap_mw), 6),
            )

    def _design_kgs(self, bus):
        return max(self.subtree.get(bus, 0.0), self.subtree_injection.get(bus, 0.0))

    def _size(self):
        o = self.o
        self.dp_gradient_pa_per_m = 0.0
        if o.auto_diameter and o.auto_diameter_pressure_budget_pu:
            self.dp_gradient_pa_per_m = self._dp_gradient_pa_per_m()
        # The grid-level per-branch cap must at least admit the slack trunk's design
        # flow, or the sized diameters are moot: the bound is min(cap, velocity cap).
        trunk_design_kgs = (
            self._design_kgs(self.slack_root)
            if self.subtree
            else self.total_load_q * 1e6 / (4180.0 * 30.0)
        )
        self.heat_grid.max_mass_flow_kgs = max(
            self.heat_grid.max_mass_flow_kgs,
            o.auto_diameter_headroom * trunk_design_kgs,
        )

    def _dp_gradient_pa_per_m(self):
        # Spreading the pressure budget over the worst slack-to-leaf path by length
        # makes every path stay inside the budget: the per-pipe allowances along any
        # path sum to at most gradient * worst_path_m.
        parent_bus = {self.slack_root: None}
        for p, c in self.bfs_edges:
            parent_bus[c] = p
        worst_path_m = max(
            (self._supply_path_length_m(parent_bus, bus) for bus in self.junction_of),
            default=0.0,
        )
        if worst_path_m <= 0:
            return 0.0
        return (
            self.o.auto_diameter_pressure_budget_pu
            * self.heat_grid.pressure_ref_pa
            / worst_path_m
        )

    def _supply_path_length_m(self, parent_bus, bus):
        total = 0.0
        node_id = bus
        while parent_bus.get(node_id) is not None:
            pipe_id = self.supply_pipe_for_edge.get((parent_bus[node_id], node_id))
            if pipe_id is None:
                break
            total += float(self.target_net.branch_by_id(pipe_id).model.length_m)
            node_id = parent_bus[node_id]
        return total

    def _sized_diameter(self, mass_flow_kgs, length_m):
        o = self.o
        d = _capacity_diameter(
            mass_flow_kgs,
            o.auto_diameter_headroom,
            self.heat_grid.fluid_density_kg_per_m3,
            self.auto_v,
            self.auto_floor_m,
        )
        if self.dp_gradient_pa_per_m <= 0:
            return d
        return max(
            d,
            pressure_budget_diameter(
                mass_flow_kgs * o.auto_diameter_headroom,
                length_m,
                self.dp_gradient_pa_per_m * length_m,
                self.heat_grid.fluid_density_kg_per_m3,
                PIPE_ROUGHNESS_M,
                self.auto_floor_m,
            ),
        )

    def _create_plant(self):
        o, net = self.o, self.target_net
        slack_supply_junction = self.junction_of[self.slack_root]
        if o.heat_plant_mode not in ("two_port", "closing_pipe", "screening"):
            raise ValueError(
                f"Unknown heat_plant_mode {o.heat_plant_mode!r}; expected one of "
                f"'two_port', 'closing_pipe', 'screening'."
            )
        # Hot port (supply slack): pins T = supply_slack_t_k, p = 1.0 at the
        # slack junction.  Always present.
        mx.create_ext_hydr_grid(
            net,
            node_id=slack_supply_junction,
            t_k=o.supply_slack_t_k,
            grid_key=mm.WATER_KEY,
            name="Grid Connection Heat Supply",
        )
        if o.heat_plant_mode == "two_port":
            mx.create_ext_hydr_grid(
                net,
                node_id=self.return_junction,
                t_k=o.return_t_k,
                pressure_pu=o.return_pressure_pu,
                pin_temperature=o.return_pin_temperature,
                grid_key=mm.WATER_KEY,
                name="Grid Connection Heat Return",
            )
        else:
            self._create_closing_pipe(slack_supply_junction)

    def _create_closing_pipe(self, slack_supply_junction):
        o, net = self.o, self.target_net
        closing_length_m = _floor_length(
            o.return_length_m
            if o.return_length_m is not None
            else o.default_length * o.length_scale
        )
        if o.return_diameter_m is not None:
            closing_diameter_m = o.return_diameter_m
        elif o.auto_diameter:
            # The closing pipe returns the whole network's flow to the slack.
            closing_diameter_m = self._sized_diameter(
                self._design_kgs(self.slack_root), closing_length_m
            )
        else:
            closing_diameter_m = o.default_diameter_m * 1.5
        mx.create_water_pipe(
            net,
            from_node_id=self.return_junction,
            to_node_id=slack_supply_junction,
            diameter_m=closing_diameter_m,
            length_m=closing_length_m,
            temperature_ext_k=296.15,
            roughness_m=0.001,
            grid=self.heat_grid,
        )
        if (
            not o.node_based_heat_loads
            and o.heat_plant_mode == "screening"
            and self.load_specs
        ):
            sink_capacity = self.total_load_q * 1e6 / (4180.0 * 30.0) * 5.0
            mx.create_water_sink(
                net,
                node_id=self.return_junction,
                mass_flow_kgs=round(sink_capacity, 6),
                name="Grid Connection Heat Return Sink",
            )

    def _set_design_flows(self):
        safety = 5.0
        for (_, c), pipe_id in self.supply_pipe_for_edge.items():
            m_design = self.subtree.get(c, 0.0)
            if m_design > 0:
                pipe = self.target_net.branch_by_id(pipe_id)
                pipe.model.m_U_design = m_design * safety
                pipe.model.mass_flow_nominal_kgs = m_design

    def _size_supply_pipes(self):
        # Widen each supply pipe to carry its cumulative downstream demand at
        # the design velocity_mps and inside its share of the pressure budget;
        # trunk pipes near the slack end up widest.
        for (_, c), pipe_id in self.supply_pipe_for_edge.items():
            pipe = self.target_net.branch_by_id(pipe_id)
            pipe.model.diameter_m = self._sized_diameter(
                self._design_kgs(c), float(pipe.model.length_m)
            )


def create_heat_supply_return_net_for_power(
    power_net: mm.Network,  # NOSONAR
    target_net: mm.Network,
    heat_load_share=1.0,
    heat_gen_share=0.5,
    default_diameter_m=0.12,
    return_diameter_m=None,
    length_scale=1,
    default_length=DEFAULT_LENGTH,
    return_length_m=None,
    min_load_mw=0.005,
    min_gen_mw=0.005,
    slack_node_id=None,
    node_based_heat_loads=False,
    balance_gen_to_load=True,
    heat_plant_mode="closing_pipe",
    return_t_k=REF_TEMP - 30,
    return_pressure_pu=0.95,
    return_pin_temperature=False,
    node_heat_gen_share=1.0,
    supply_slack_t_k=REF_TEMP,
    auto_diameter=True,
    auto_diameter_v_mps=None,
    auto_diameter_headroom=1.5,
    auto_min_diameter_m=None,
    auto_diameter_pressure_budget_pu=0.25,
    backbone_method="span",
    backbone_weight=None,
):
    """Build a supply/return DHS grid on the spanning tree of ``power_net``.

    Supply junctions mirror the buses; one shared return junction collects all
    consumer returns and feeds the generators. HX-Load and HX-Gen branches
    bridge supply and return.

    ``heat_plant_mode``:
      * ``"closing_pipe"`` (default) - single supply slack + return-to-supply
        closing pipe. Robust under the LinearHeatExchanger formulation but the
        slack t-pin collapses some supply/return dT.
      * ``"two_port"`` - second slack at the return junction. Cleaner physics
        but needs McCormick-DHS (``node_based_heat_loads=True``).
      * ``"screening"`` - closing pipe plus an oversized return Sink; faster
        but mass flow is no longer physical.

    Capacities scale from electrical magnitudes via ``heat_load_share`` /
    ``heat_gen_share``; ``balance_gen_to_load`` rescales generators to match.
    In node-based mode ``node_heat_gen_share`` distributes :class:`HeatGenerator`
    children at every PowerGenerator bus (set to 0.0 for slack-only).

    ``auto_diameter`` (default on) sizes each supply pipe - and the return /
    closing pipe - to the mass flow it must carry instead of the flat
    ``default_diameter_m``.  The required flow is the cumulative downstream
    consumer demand (the same per-pipe ``subtree`` total used for the
    McCormick-DHS envelopes), so trunk pipes near the slack come out wider than
    leaf pipes.  Two criteria are applied and the wider diameter wins:

    * velocity: the smallest diameter that keeps the design velocity at
      ``auto_diameter_v_mps`` (defaults to the grid's ``v_max_mps``) after an
      ``auto_diameter_headroom`` margin on the flow;
    * pressure: the smallest diameter whose Darcy drop keeps the whole worst
      slack-to-leaf path inside ``auto_diameter_pressure_budget_pu`` of the
      grid's reference pressure.  The budget is spread over the path by length,
      so every path stays inside it by construction.

    Both are floored at ``auto_min_diameter_m`` (defaults to
    ``default_diameter_m`` so leaf pipes are never thinned below the flat
    default).  The velocity criterion alone is not enough on grids with long
    branches: the CIGRE MV overlay sized at 5 m/s drops far below the Junction
    ``pressure_pu`` floor of 0.5 and comes back infeasible.  Set
    ``auto_diameter_pressure_budget_pu=None`` to size on velocity only, or
    ``auto_diameter=False`` for the flat ``default_diameter_m`` everywhere.

    Returns ``({power_node_id -> supply_junction_id}, return_junction_id)``.
    """
    return _HeatNetBuilder(SimpleNamespace(**locals())).build()


def _drain_proportionally(items, get_mag, set_mag, remove, total) -> float:
    """Drain ``total`` from *items* by scaling every item with one common
    factor ``(pool - absorbed) / pool``.

    Proportional draining preserves the spatial distribution of the
    remaining capacity - which generators carry the replaced output is then
    independent of child insertion order, so CP-replacement variants differ
    from their no-CP baseline only by the CP routing, not by an arbitrary
    set of deleted generators. Items scaled to ~0 are removed entirely.

    Returns the unabsorbed remainder (> 0 iff ``total`` exceeds the pool).
    """
    remaining = float(total)
    if remaining <= 0:
        return 0.0
    items = [i for i in items if get_mag(i) > 0]
    pool = sum(get_mag(i) for i in items)
    if pool <= 0:
        return remaining
    absorb = min(pool, remaining)
    factor = (pool - absorb) / pool
    for item in items:
        new_mag = get_mag(item) * factor
        if new_mag <= 1e-12:
            remove(item)
        else:
            set_mag(item, new_mag)
    return remaining - absorb


def _drain_power_gen_capacity(net: mm.Network, total_mw: float) -> float:
    """Drain ``total_mw`` proportionally from PowerGenerator children
    (skips ExtPowerGrid - slack). Returns the unabsorbed remainder."""
    return _drain_proportionally(
        [c for c in net.childs if isinstance(c.model, mm.PowerGenerator)],
        get_mag=lambda c: abs(float(c.model.p_mw)),
        set_mag=lambda c, v: setattr(c.model, "p_mw", -v),
        remove=lambda c: net.remove_child(c.id),
        total=total_mw,
    )


def _drain_gas_source_capacity(net: mm.Network, total_kgs: float) -> float:
    """Drain ``total_kgs`` proportionally from gas-side Sources only.
    Returns the unabsorbed remainder."""
    return _drain_proportionally(
        [
            c
            for c in net.childs
            if isinstance(c.model, mm.Source) and isinstance(c.grid, mm.GasGrid)
        ],
        get_mag=lambda c: abs(float(c.model.mass_flow_kgs)),
        set_mag=lambda c, v: setattr(c.model, "mass_flow_kgs", -v),
        remove=lambda c: net.remove_child(c.id),
        total=total_kgs,
    )


def _drain_heat_gen_capacity(net: mm.Network, total_mw: float) -> float:
    """Drain ``total_mw`` proportionally from HeatGenerator children, then
    (only if their pool is exhausted) proportionally from HX-Gen branches.
    Returns the unabsorbed remainder; no slack fallback by design."""
    remaining = _drain_proportionally(
        [c for c in net.childs if isinstance(c.model, mm.HeatGenerator)],
        get_mag=lambda c: abs(float(c.model.q_mw_heat)),
        set_mag=lambda c, v: setattr(c.model, "q_mw_heat", -v),
        remove=lambda c: net.remove_child(c.id),
        total=total_mw,
    )
    if remaining <= 1e-12:
        return remaining

    # HX generators carry q_mw_set < 0 (loads are > 0); drain their magnitude.
    return _drain_proportionally(
        [b for b in net.branches if mm.hx_is_generating(b.model)],
        get_mag=lambda b: abs(float(getattr(b.model, "q_mw_set", 0.0) or 0.0)),
        set_mag=lambda b, v: setattr(b.model, "q_mw_set", -v),
        remove=lambda b: net.remove_branch_between(
            b.from_node_id, b.to_node_id, b.id[2]
        ),
        total=remaining,
    )


_MIRROR_CREATORS = {
    "el": lambda net, node_id, rated, name: mx.create_power_generator(
        net, node_id, p_mw=rated, q_mvar=0.0, name=name
    ),
    "gas": lambda net, node_id, rated, name: mx.create_source(
        net, node_id, mass_flow_kgs=rated, name=name
    ),
    "heat": lambda net, node_id, rated, name: mx.create_heat_generator(
        net, node_id, q_mw=rated, name=name
    ),
}


def _check_coupling_args(o) -> set:
    """The lower-cased coupling types of ``o.couplings`` after checking the
    numeric arguments of :func:`create_coupling_points_for_mes`."""
    if not 0 <= o.regulation <= 1:
        raise ValueError("regulation must be in [0, 1]")
    if not 0 <= o.density <= 1:
        raise ValueError("density must be in [0, 1]")
    if o.cp_size_multiplier <= 0:
        raise ValueError("cp_size_multiplier must be > 0")
    for share_name in ("chp_p_share", "p2g_p_share", "p2h_p_share"):
        if getattr(o, share_name) < 0:
            raise ValueError(f"{share_name} must be >= 0")
    coupling_set = {c.lower() for c in o.couplings}
    unknown = coupling_set - {"chp", "p2g", "p2h"}
    if unknown:
        raise ValueError(f"unknown coupling types: {sorted(unknown)}")
    if not coupling_set:
        raise ValueError("couplings must contain at least one coupling type")
    return coupling_set


def _coupling_units(o, coupling_set, candidate_node_ids) -> list:
    """``[(power node id, unit type)]`` of the units to build."""
    rng = random.Random(o.seed)
    # Selection uniform AND unit type are drawn for every candidate in one
    # fixed pass, so both are per-node properties of (seed, base grid, node).
    # Drawing the type only for *selected* nodes would shift the stream
    # whenever a new node enters at a higher density and re-roll the existing
    # fleet.
    type_choices = sorted(coupling_set)
    node_draws = [
        (nid, rng.random(), rng.choice(type_choices))  # NOSONAR
        for nid in candidate_node_ids
    ]
    if not o.centralized:
        return [(nid, t) for nid, u, t in node_draws if u < o.density]
    hub = (
        o.central_node_id if o.central_node_id is not None else min(candidate_node_ids)
    )
    if hub not in candidate_node_ids:
        raise ValueError(f"central_node_id={hub} is not in the gas/heat coupled set")
    n_units = int(round(o.density * len(candidate_node_ids)))
    return [(hub, t) for _, _, t in node_draws[:n_units]]


class _CouplingFleet:
    """Creates the units of :func:`create_coupling_points_for_mes`, whose
    parameters are the attributes of ``o``, and sums their rated output per
    carrier. With ``decoupled_generation`` a unit is recorded as its mirror
    instead, created by ``create_mirrors`` after the primary drain."""

    def __init__(self, o):
        self.o = o
        self.net = o.mes_net
        # HHV [MJ/kg] of the gas fluid actually registered on the net, so coupling-
        # point sizing uses the same heating value as the gas physics regardless of
        # which gas type the grid was built with.
        self.gas_hhv_mj = (
            self.net.node_by_id(
                next(iter(o.bus_to_gas_junc.values()))
            ).grid.higher_heating_value_kwh_per_kg
            * 3.6
        )
        self.power_out_mw = 0.0
        self.gas_out_kgs = 0.0
        self.heat_out_mw = 0.0
        # (unit_type, power_node_id, {carrier: (attach_node_id, rated_output)}).
        self.mirror_specs = []
        self.created = []

    def add(self, power_node_id, unit_type):
        node = self.net.node_by_id(power_node_id)
        p_ref_mw = _node_power_gen_mw(self.net, node) or _node_power_load_mw(
            self.net, node
        )
        if p_ref_mw <= 0:
            return
        add_unit = {"chp": self._add_chp, "p2g": self._add_p2g, "p2h": self._add_p2h}
        add_unit[unit_type](power_node_id, p_ref_mw)

    def _add_chp(self, power_node_id, p_ref_mw):
        o = self.o
        gas_junc = o.bus_to_gas_junc[power_node_id]
        heat_supply_junc = o.bus_to_heat_supply_junc[power_node_id]
        chp_p_target_mw = o.chp_p_share * o.cp_size_multiplier * p_ref_mw
        mass_flow_kgs = round(
            chp_p_target_mw / max(o.chp_efficiency_power, 1e-3) / self.gas_hhv_mj,
            6,
        )
        self.power_out_mw += mass_flow_kgs * self.gas_hhv_mj * o.chp_efficiency_power
        self.heat_out_mw += mass_flow_kgs * self.gas_hhv_mj * o.chp_efficiency_heat
        if o.decoupled_generation:
            self.mirror_specs.append(
                (
                    "chp",
                    power_node_id,
                    {
                        "el": (
                            power_node_id,
                            mass_flow_kgs * self.gas_hhv_mj * o.chp_efficiency_power,
                        ),
                        "heat": (
                            heat_supply_junc,
                            mass_flow_kgs * self.gas_hhv_mj * o.chp_efficiency_heat,
                        ),
                    },
                )
            )
            return
        if o.use_hg_variants:
            uid = mx.create_chp_hg(
                self.net,
                power_node_id=power_node_id,
                heat_node_id=heat_supply_junc,
                gas_node_id=gas_junc,
                mass_flow_setpoint_kgs=mass_flow_kgs,
                efficiency_power=o.chp_efficiency_power,
                efficiency_heat=o.chp_efficiency_heat,
                regulation=o.regulation,
            )
        else:
            # Compounds discharge the heated water at heat_return_node_id
            # (see res.py), so the supply junction goes there and the
            # shared return junction feeds the intake - the same side the
            # HG variants inject at (heat_node_id = supply).
            uid = mx.create_chp(
                self.net,
                power_node_id=power_node_id,
                heat_node_id=o.heat_return_junc,
                heat_return_node_id=heat_supply_junc,
                gas_node_id=gas_junc,
                mass_flow_setpoint_kgs=mass_flow_kgs,
                diameter_m=o.chp_diameter_m,
                efficiency_power=o.chp_efficiency_power,
                efficiency_heat=o.chp_efficiency_heat,
                regulation=o.regulation,
            )
        self.created.append({"type": "chp", "node": power_node_id, "id": uid})

    def _add_p2g(self, power_node_id, p_ref_mw):
        o = self.o
        gas_junc = o.bus_to_gas_junc[power_node_id]
        p2g_p_in_mw = o.p2g_p_share * o.cp_size_multiplier * p_ref_mw
        mass_flow_kgs = round(o.p2g_efficiency * p2g_p_in_mw / self.gas_hhv_mj, 6)
        self.gas_out_kgs += mass_flow_kgs
        if o.decoupled_generation:
            self.mirror_specs.append(
                ("p2g", power_node_id, {"gas": (gas_junc, mass_flow_kgs)})
            )
            return
        bid = mx.create_p2g(
            self.net,
            from_node_id=power_node_id,
            to_node_id=gas_junc,
            efficiency=o.p2g_efficiency,
            mass_flow_setpoint_kgs=mass_flow_kgs,
            regulation=o.regulation,
        )
        self.created.append({"type": "p2g", "node": power_node_id, "id": bid})

    def _add_p2h(self, power_node_id, p_ref_mw):
        o = self.o
        heat_supply_junc = o.bus_to_heat_supply_junc[power_node_id]
        p2h_p_in_mw = o.p2h_p_share * o.cp_size_multiplier * p_ref_mw
        heat_mw = round(p2h_p_in_mw * o.p2h_efficiency, 6)
        self.heat_out_mw += heat_mw
        if o.decoupled_generation:
            self.mirror_specs.append(
                ("p2h", power_node_id, {"heat": (heat_supply_junc, heat_mw)})
            )
            return
        if o.use_hg_variants:
            uid = mx.create_p2h_hg(
                self.net,
                power_node_id=power_node_id,
                heat_node_id=heat_supply_junc,
                heat_energy_mw=heat_mw,
                efficiency=o.p2h_efficiency,
                regulation=o.regulation,
            )
        else:
            # Same orientation as the CHP compound: heated water is
            # discharged at heat_return_node_id = supply junction.
            uid = mx.create_p2h(
                self.net,
                power_node_id=power_node_id,
                heat_node_id=o.heat_return_junc,
                heat_return_node_id=heat_supply_junc,
                heat_energy_mw=heat_mw,
                diameter_m=o.p2h_diameter_m,
                efficiency=o.p2h_efficiency,
                regulation=o.regulation,
            )
        self.created.append({"type": "p2h", "node": power_node_id, "id": uid})

    def replace_primary_generation(self):
        """Drain primary generation so total rated capacity per carrier stays
        invariant."""
        net = self.net
        # Measure the gas primary pool BEFORE draining: a gas distribution grid may
        # carry no distributed primary gas generation (gas_gen_share=0), in which
        # case there is nothing for P2G to displace and its gas output is additive
        # green gas, not a replacement - so an empty pool is NOT an invariance
        # violation and the gas check is skipped (electricity/heat still enforced).
        gas_primary_pool_kgs = sum(
            abs(float(getattr(c.model, "mass_flow_kgs", 0.0) or 0.0))
            for c in net.childs
            if isinstance(c.model, mm.Source) and isinstance(c.grid, mm.GasGrid)
        )
        unabsorbed_p = _drain_power_gen_capacity(net, self.power_out_mw)
        unabsorbed_g = _drain_gas_source_capacity(net, self.gas_out_kgs)
        unabsorbed_h = _drain_heat_gen_capacity(net, self.heat_out_mw)
        checks = [
            ("PowerGenerator", self.power_out_mw, unabsorbed_p),
            ("heat (HeatGenerator + HX-Gen)", self.heat_out_mw, unabsorbed_h),
        ]
        if gas_primary_pool_kgs > 1e-12:
            checks.append(("gas Source", self.gas_out_kgs, unabsorbed_g))
        for label, asked, left in checks:
            if left > 1e-9 and asked > 0:
                # Hard error by design: an unabsorbed remainder means the CP
                # output exceeds the primary pool, so total rated capacity is
                # NOT invariant any more and every density-sweep comparison
                # built on that invariance is silently biased.
                raise ValueError(
                    f"replace_primary_generation: {label} pool absorbed "
                    f"{asked - left:g} of {asked:g} requested; {left:g} "
                    f"unabsorbed. CP output exceeds the primary pool - "
                    f"capacity invariance would break. Reduce CP density / "
                    f"size (or raise the primary generation share)."
                )

    def create_mirrors(self):
        for unit_type, power_node_id, outputs in self.mirror_specs:
            for carrier in ("el", "gas", "heat"):
                if carrier not in outputs:
                    continue
                node_id, rated = outputs[carrier]
                cid = _MIRROR_CREATORS[carrier](
                    self.net, node_id, rated, f"mirror_cp_{unit_type}_{carrier}"
                )
                self.created.append(
                    {
                        "type": f"{unit_type}_mirror_{carrier}",
                        "node": power_node_id,
                        "id": cid,
                    }
                )


def create_coupling_points_for_mes(
    mes_net: mm.Network,  # NOSONAR
    bus_to_gas_junc,
    bus_to_heat_supply_junc,
    heat_return_junc,
    density=0.2,
    centralized=False,
    central_node_id=None,
    couplings=("chp", "p2g", "p2h"),
    chp_efficiency_power=0.4,
    chp_efficiency_heat=0.45,
    chp_diameter_m=0.05,
    chp_p_share=0.5,
    p2g_efficiency=0.7,
    p2g_p_share=1.0,
    p2h_efficiency=0.95,
    p2h_p_share=1.0,
    p2h_diameter_m=0.01,
    cp_size_multiplier=1.0,
    regulation=1.0,
    use_hg_variants=False,
    seed=None,
    replace_primary_generation=False,
    decoupled_generation=False,
):
    """Add CHP / P2G / P2H coupling points to an MES network.

    ``density`` in [0,1] is per-node Bernoulli in decentralised mode and
    ``round(density*N)`` units on one hub in centralised mode. Capacities scale
    from each bus's local p_ref via the per-type ``*_p_share`` and a global
    ``cp_size_multiplier``.

    For a fixed ``seed`` and base grid the fleets are strictly nested along a
    density sweep: the selection uniform and the unit type are drawn per
    *candidate* node in one fixed pass, so both are properties of
    (seed, base grid, node) - raising ``density`` only adds units and never
    re-rolls the type (or the node-local size) of a unit that already existed
    at a lower density.

    ``replace_primary_generation=True`` (default False is additive) drains the
    matching primary fleet to keep total rated production per carrier invariant.
    In node-based heat mode, heat-side replacement drains :class:`HeatGenerator`
    children (no slack fallback).

    ``decoupled_generation=True`` builds the decoupled mirror of the fleet:
    the same seeded selection pass picks the same (node, type, size) units,
    but each unit is realised as plain single-carrier generation children on
    its OUTPUT carrier(s) - CHP -> :class:`PowerGenerator` + heat generation,
    P2G -> gas :class:`Source`, P2H -> heat generation - with the CP's rated
    output and no input-carrier draw. Children are named ``mirror_cp_*`` so
    callers can identify them. Combined with
    ``replace_primary_generation=True`` this isolates the cross-carrier
    dependency at fleet level: siting and rated outputs match the coupled
    fleet unit for unit. System-level *input*-carrier balances intentionally
    differ - the mirrors draw nothing, so the input carriers carry less
    demand than under the coupled fleet; that is part of removing the
    coupling, not an accident. Mirrors are built at full rated output
    (``regulation`` < 1 is not mirrored), and a CHP mirror is two separate
    children (el + heat) where the coupled CHP is one compound - failure
    granularity differs for consumers that fail components. The mirrors are
    created *after* the primary drain so the drain cannot absorb them
    (coupled CPs escape the drain by not being generator children; the
    mirrors must too).

    Returns ``list[{"type", "node", "id"}]``.
    """
    o = SimpleNamespace(**locals())
    coupling_set = _check_coupling_args(o)
    candidate_node_ids = [
        nid for nid in bus_to_gas_junc.keys() if nid in bus_to_heat_supply_junc
    ]
    if not candidate_node_ids:
        raise ValueError("no nodes are coupled to both gas and heat supply")

    fleet = _CouplingFleet(o)
    for power_node_id, unit_type in _coupling_units(
        o, coupling_set, candidate_node_ids
    ):
        fleet.add(power_node_id, unit_type)
    if replace_primary_generation:
        fleet.replace_primary_generation()
    # The mirrors are created after the drain so it cannot absorb them.
    fleet.create_mirrors()
    return fleet.created


def generate_supply_return_mes_based_on_power_net(
    net_power: mm.Network,
    *,
    coupling_density=0.2,
    centralized=False,
    central_node_id=None,
    couplings=("chp", "p2g", "p2h"),
    backbone_method="span",
    backbone_weight=None,
    seed=0,
    heat_kwargs=None,
    gas_kwargs=None,
    coupling_kwargs=None,
):
    """Wrap :func:`create_gas_tree_net_for_power` + :func:`create_heat_supply_return_net_for_power`
    + :func:`create_coupling_points_for_mes` into one call. ``gas_kwargs`` /
    ``heat_kwargs`` / ``coupling_kwargs`` forward to those builders.

    ``backbone_method`` (``"span"`` default, or ``"steiner"``) and
    ``backbone_weight`` (``None`` for unit weights, ``"length"``, or a callable)
    set the shared gas/heat layout skeleton; both are forwarded to the layer
    builders unless already overridden in ``gas_kwargs`` / ``heat_kwargs``.

    ``seed`` (default 0) seeds every randomized step, the coupling-point
    placement and any ``extra_mesh_pipes`` tie-line selection, so two calls
    with the same arguments build the same network; global ``random`` state is
    never touched. Pass a different integer for another realization, or
    ``seed=None`` for an unseeded draw. An explicit ``seed`` inside
    ``coupling_kwargs`` / a ``mesh_seed`` inside ``gas_kwargs`` wins over this
    parameter."""
    gas_kwargs = dict(gas_kwargs or {})
    heat_kwargs = dict(heat_kwargs or {})
    for kw in (gas_kwargs, heat_kwargs):
        kw.setdefault("backbone_method", backbone_method)
        kw.setdefault("backbone_weight", backbone_weight)
    gas_kwargs.setdefault("mesh_seed", seed)
    new_mes_net = net_power.copy()
    bus_to_gas_junc = create_gas_tree_net_for_power(
        net_power, new_mes_net, **gas_kwargs
    )
    bus_to_heat_supply, heat_return = create_heat_supply_return_net_for_power(
        net_power, new_mes_net, **heat_kwargs
    )
    coupling_kwargs = dict(coupling_kwargs or {})
    coupling_kwargs.setdefault("seed", seed)
    created = create_coupling_points_for_mes(
        new_mes_net,
        bus_to_gas_junc=bus_to_gas_junc,
        bus_to_heat_supply_junc=bus_to_heat_supply,
        heat_return_junc=heat_return,
        density=coupling_density,
        centralized=centralized,
        central_node_id=central_node_id,
        couplings=couplings,
        **coupling_kwargs,
    )
    if coupling_density > 0 and not created:
        warnings.warn(
            f"coupling_density={coupling_density} produced no coupling points "
            "on this grid, so the generated network has no coupling compounds. "
            "Raise coupling_density, or draw another realization with a "
            "different seed. See the how-to/generate_mes docs page.",
            stacklevel=2,
        )
    return new_mes_net


create_supply_return_mes_based_on_power_net = (
    generate_supply_return_mes_based_on_power_net
)
