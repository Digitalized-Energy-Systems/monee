"""The pandapower/monee twin networks below must give the same slack power under
pandapower AC, monee AC (NLP) and monee QC."""

import pytest

import monee.model as mm
from monee import mx, run_energy_flow, run_energy_flow_optimization
from monee.model.formulation import EL_NLP_FORMULATION, EL_QC_FORMULATION
from monee.solver import PyomoSolver

pp = pytest.importorskip("pandapower")

pytestmark = pytest.mark.pptest


def PP_create_two_nodes_power_example(source_flow=0.1):
    net = pp.create_empty_network()
    bus0 = pp.create_bus(net, vn_kv=1)
    bus1 = pp.create_bus(net, vn_kv=1)
    # pp.create_sgen(net, bus=bus0, p_mw=4)
    pp.create_ext_grid(net, bus=bus0)
    pp.create_load(net, bus=bus1, p_mw=0.5, q_mvar=0)

    pp.create_line_from_parameters(
        net,
        from_bus=bus0,
        to_bus=bus1,
        length_km=0.1,
        r_ohm_per_km=0.07,
        x_ohm_per_km=0.07,
        c_nf_per_km=0,
        max_i_ka=3.19,
    )
    return net


def monee_create_two_nodes_power_example():
    net = mx.create_multi_energy_network()
    bus_0 = mx.create_bus(net)
    bus_1 = mx.create_bus(net)
    mx.create_line(net, bus_0, bus_1, length_m=100, r_ohm_per_m=7e-5, x_ohm_per_m=7e-5)
    mx.create_ext_power_grid(net, bus_0)
    mx.create_power_load(net, bus_1, p_mw=0.5, q_mvar=0.0)
    # mx.create_power_generator(net, bus_0, p_mw = 4.0)
    return net


def PP_create_three_string_network():

    net = pp.create_empty_network()
    buses = [pp.create_bus(net, vn_kv=1) for _ in range(20)]
    pp.create_ext_grid(net, bus=buses[0], vm_pu=1.0)
    line_args = dict(
        length_km=0.1,
        r_ohm_per_km=0.07,
        x_ohm_per_km=0.07,
        c_nf_per_km=0,
        max_i_ka=3.19,
    )

    pp.create_line_from_parameters(net, buses[0], buses[1], **line_args)
    pp.create_line_from_parameters(net, buses[1], buses[2], **line_args)
    pp.create_line_from_parameters(net, buses[2], buses[3], **line_args)
    pp.create_line_from_parameters(net, buses[3], buses[4], **line_args)
    pp.create_line_from_parameters(net, buses[4], buses[5], **line_args)
    pp.create_line_from_parameters(net, buses[5], buses[6], **line_args)

    pp.create_line_from_parameters(net, buses[0], buses[7], **line_args)
    pp.create_line_from_parameters(net, buses[7], buses[8], **line_args)
    pp.create_line_from_parameters(net, buses[8], buses[9], **line_args)
    pp.create_line_from_parameters(net, buses[9], buses[10], **line_args)
    pp.create_line_from_parameters(net, buses[10], buses[11], **line_args)
    pp.create_line_from_parameters(net, buses[11], buses[12], **line_args)

    pp.create_line_from_parameters(net, buses[0], buses[13], **line_args)
    pp.create_line_from_parameters(net, buses[13], buses[14], **line_args)
    pp.create_line_from_parameters(net, buses[14], buses[15], **line_args)
    pp.create_line_from_parameters(net, buses[15], buses[16], **line_args)
    pp.create_line_from_parameters(net, buses[16], buses[17], **line_args)
    pp.create_line_from_parameters(net, buses[17], buses[18], **line_args)
    pp.create_line_from_parameters(net, buses[18], buses[19], **line_args)

    load_buses = [2, 3, 5, 6, 8, 10, 11, 12, 14, 16, 18, 19]

    for b in load_buses:
        pp.create_load(net, bus=buses[b], p_mw=0.5, q_mvar=0)

    sgen_buses = [4, 9, 13, 15, 17]

    for b in sgen_buses:
        pp.create_sgen(
            net, bus=buses[b], p_mw=1.0, vm_pu=1.0, max_q_mvar=0.0, min_q_mvar=0.0
        )
    return net


def monee_create_three_string_network():
    net = mx.create_multi_energy_network()

    buses = [mx.create_bus(net) for _ in range(20)]

    mx.create_ext_power_grid(net, buses[0])

    line_args = dict(length_m=100, r_ohm_per_m=7e-5, x_ohm_per_m=7e-5)

    mx.create_line(net, buses[0], buses[1], **line_args)
    mx.create_line(net, buses[1], buses[2], **line_args)
    mx.create_line(net, buses[2], buses[3], **line_args)
    mx.create_line(net, buses[3], buses[4], **line_args)
    mx.create_line(net, buses[4], buses[5], **line_args)
    mx.create_line(net, buses[5], buses[6], **line_args)

    mx.create_line(net, buses[0], buses[7], **line_args)
    mx.create_line(net, buses[7], buses[8], **line_args)
    mx.create_line(net, buses[8], buses[9], **line_args)
    mx.create_line(net, buses[9], buses[10], **line_args)
    mx.create_line(net, buses[10], buses[11], **line_args)
    mx.create_line(net, buses[11], buses[12], **line_args)

    mx.create_line(net, buses[0], buses[13], **line_args)
    mx.create_line(net, buses[13], buses[14], **line_args)
    mx.create_line(net, buses[14], buses[15], **line_args)
    mx.create_line(net, buses[15], buses[16], **line_args)
    mx.create_line(net, buses[16], buses[17], **line_args)
    mx.create_line(net, buses[17], buses[18], **line_args)
    mx.create_line(net, buses[18], buses[19], **line_args)

    load_buses = [2, 3, 5, 6, 8, 10, 11, 12, 14, 16, 18, 19]

    for b in load_buses:
        mx.create_power_load(net, buses[b], p_mw=0.5, q_mvar=0.0)

    gen_buses = [4, 9, 13, 15, 17]

    for b in gen_buses:
        mx.create_power_generator(net, buses[b], p_mw=1.0, q_mvar=0.0)
    return net


def pp_create_11bus_low_meshed():
    net = pp.create_empty_network()
    buses = [pp.create_bus(net, vn_kv=1) for _ in range(11)]

    pp.create_ext_grid(net, bus=buses[0], vm_pu=1.0)

    line_args = dict(
        length_km=0.1,
        r_ohm_per_km=0.07,
        x_ohm_per_km=0.07,
        c_nf_per_km=0,
        max_i_ka=3.19,
    )

    # three strings
    pp.create_line_from_parameters(net, buses[0], buses[1], **line_args)
    pp.create_line_from_parameters(net, buses[1], buses[2], **line_args)
    pp.create_line_from_parameters(net, buses[2], buses[3], **line_args)

    pp.create_line_from_parameters(net, buses[0], buses[4], **line_args)
    pp.create_line_from_parameters(net, buses[4], buses[5], **line_args)
    pp.create_line_from_parameters(net, buses[5], buses[6], **line_args)

    pp.create_line_from_parameters(net, buses[0], buses[7], **line_args)
    pp.create_line_from_parameters(net, buses[7], buses[8], **line_args)
    pp.create_line_from_parameters(net, buses[8], buses[9], **line_args)
    pp.create_line_from_parameters(net, buses[9], buses[10], **line_args)

    # low meshing (only ends connected)
    pp.create_line_from_parameters(net, buses[3], buses[6], **line_args)
    pp.create_line_from_parameters(net, buses[6], buses[10], **line_args)

    # loads &generators
    for b in [2, 3, 5, 6, 8, 9, 10]:
        pp.create_load(net, bus=buses[b], p_mw=0.5, q_mvar=0)
    for b in [4, 7]:
        pp.create_sgen(
            net, bus=buses[b], p_mw=1.0, vm_pu=1.0, max_q_mvar=0.0, min_q_mvar=0.0
        )
    return net


def monee_create_11bus_low_meshed():
    net = mx.create_multi_energy_network()
    buses = [mx.create_bus(net) for _ in range(11)]

    mx.create_ext_power_grid(net, buses[0])

    line_args = dict(length_m=100, r_ohm_per_m=7e-5, x_ohm_per_m=7e-5)

    # strings
    mx.create_line(net, buses[0], buses[1], **line_args)
    mx.create_line(net, buses[1], buses[2], **line_args)
    mx.create_line(net, buses[2], buses[3], **line_args)

    mx.create_line(net, buses[0], buses[4], **line_args)
    mx.create_line(net, buses[4], buses[5], **line_args)
    mx.create_line(net, buses[5], buses[6], **line_args)

    mx.create_line(net, buses[0], buses[7], **line_args)
    mx.create_line(net, buses[7], buses[8], **line_args)
    mx.create_line(net, buses[8], buses[9], **line_args)
    mx.create_line(net, buses[9], buses[10], **line_args)

    # low meshing
    mx.create_line(net, buses[3], buses[6], **line_args)
    mx.create_line(net, buses[6], buses[10], **line_args)

    for b in [2, 3, 5, 6, 8, 9, 10]:
        mx.create_power_load(net, buses[b], p_mw=0.5, q_mvar=0.0)
    for b in [4, 7]:
        mx.create_power_generator(net, buses[b], p_mw=1.0, q_mvar=0.0)
    return net


def pp_create_11bus_high_meshed():
    net = pp.create_empty_network()
    buses = [pp.create_bus(net, vn_kv=1) for _ in range(11)]

    pp.create_ext_grid(net, bus=buses[0], vm_pu=1.0)

    line_args = dict(
        length_km=0.1,
        r_ohm_per_km=0.07,
        x_ohm_per_km=0.07,
        c_nf_per_km=0,
        max_i_ka=3.19,
    )

    # three strings
    pp.create_line_from_parameters(net, buses[0], buses[1], **line_args)
    pp.create_line_from_parameters(net, buses[1], buses[2], **line_args)
    pp.create_line_from_parameters(net, buses[2], buses[3], **line_args)

    pp.create_line_from_parameters(net, buses[0], buses[4], **line_args)
    pp.create_line_from_parameters(net, buses[4], buses[5], **line_args)
    pp.create_line_from_parameters(net, buses[5], buses[6], **line_args)

    pp.create_line_from_parameters(net, buses[0], buses[7], **line_args)
    pp.create_line_from_parameters(net, buses[7], buses[8], **line_args)
    pp.create_line_from_parameters(net, buses[8], buses[9], **line_args)
    pp.create_line_from_parameters(net, buses[9], buses[10], **line_args)

    # high meshing
    pp.create_line_from_parameters(net, buses[3], buses[6], **line_args)
    pp.create_line_from_parameters(net, buses[6], buses[10], **line_args)
    pp.create_line_from_parameters(net, buses[7], buses[2], **line_args)
    pp.create_line_from_parameters(net, buses[8], buses[5], **line_args)
    pp.create_line_from_parameters(net, buses[4], buses[1], **line_args)
    # loads &generators
    for b in [2, 3, 5, 6, 8, 9, 10]:
        pp.create_load(net, bus=buses[b], p_mw=0.5, q_mvar=0)
    for b in [4, 7]:
        pp.create_sgen(
            net, bus=buses[b], p_mw=1.0, vm_pu=1.0, max_q_mvar=0.0, min_q_mvar=0.0
        )
    return net


def monee_create_11bus_high_meshed():
    net = mx.create_multi_energy_network()
    buses = [mx.create_bus(net) for _ in range(11)]

    mx.create_ext_power_grid(net, buses[0])

    line_args = dict(length_m=100, r_ohm_per_m=7e-5, x_ohm_per_m=7e-5)

    # strings
    mx.create_line(net, buses[0], buses[1], **line_args)
    mx.create_line(net, buses[1], buses[2], **line_args)
    mx.create_line(net, buses[2], buses[3], **line_args)

    mx.create_line(net, buses[0], buses[4], **line_args)
    mx.create_line(net, buses[4], buses[5], **line_args)
    mx.create_line(net, buses[5], buses[6], **line_args)

    mx.create_line(net, buses[0], buses[7], **line_args)
    mx.create_line(net, buses[7], buses[8], **line_args)
    mx.create_line(net, buses[8], buses[9], **line_args)
    mx.create_line(net, buses[9], buses[10], **line_args)

    # low meshing
    mx.create_line(net, buses[3], buses[6], **line_args)
    mx.create_line(net, buses[6], buses[10], **line_args)
    mx.create_line(net, buses[7], buses[2], **line_args)
    mx.create_line(net, buses[8], buses[5], **line_args)
    mx.create_line(net, buses[4], buses[1], **line_args)

    for b in [2, 3, 5, 6, 8, 9, 10]:
        mx.create_power_load(net, buses[b], p_mw=0.5, q_mvar=0.0)
    for b in [4, 7]:
        mx.create_power_generator(net, buses[b], p_mw=1.0, q_mvar=0.0)
    return net


def pp_create_66bus_high_meshed():
    net = pp.create_empty_network()
    buses = [pp.create_bus(net, vn_kv=1) for _ in range(66)]
    pp.create_ext_grid(net, bus=buses[0], vm_pu=1.0)
    line_args = dict(
        length_km=0.1,
        r_ohm_per_km=0.07,
        x_ohm_per_km=0.07,
        c_nf_per_km=0,
        max_i_ka=3.19,
    )

    feeders = []
    idx = 1
    for f in range(6):
        chain = []
        prev = 0
        for _ in range(10):  # remaining nodes attached later
            if idx >= 66:
                break
            pp.create_line_from_parameters(net, buses[prev], buses[idx], **line_args)
            chain.append(idx)
            prev = idx
            idx += 1
        feeders.append(chain)

    while idx < 66:
        pp.create_line_from_parameters(
            net, buses[feeders[-1][-1]], buses[idx], **line_args
        )
        feeders[-1].append(idx)
        idx += 1

    for chain in feeders:
        for i in range(len(chain) - 2):
            pp.create_line_from_parameters(
                net, buses[chain[i]], buses[chain[i + 2]], **line_args
            )

    for i in range(len(feeders)):
        for j in range(i + 1, len(feeders)):
            for k in range(min(len(feeders[i]), len(feeders[j]))):
                if k % 2 == 0:
                    pp.create_line_from_parameters(
                        net, buses[feeders[i][k]], buses[feeders[j][k]], **line_args
                    )

    for i in range(1, 66, 3):
        j = (i + 7) % 66
        if j != 0:
            pp.create_line_from_parameters(net, buses[i], buses[j], **line_args)

    for i in range(1, 66):
        if i % 2 == 0:
            pp.create_load(net, bus=buses[i], p_mw=0.5, q_mvar=0)

    for i in range(1, 66):
        if i % 10 == 0:
            pp.create_sgen(
                net, bus=buses[i], p_mw=1.0, vm_pu=1.0, max_q_mvar=0.0, min_q_mvar=0.0
            )
    return net


def monee_create_66bus_high_meshed():

    net = mx.create_multi_energy_network()
    buses = [mx.create_bus(net) for _ in range(66)]
    mx.create_ext_power_grid(net, buses[0])
    line_args = dict(length_m=100, r_ohm_per_m=7e-5, x_ohm_per_m=7e-5)

    feeders = []
    idx = 1
    for f in range(6):
        chain = []
        prev = 0
        for _ in range(10):
            if idx >= 66:
                break
            mx.create_line(net, buses[prev], buses[idx], **line_args)
            chain.append(idx)
            prev = idx
            idx += 1
        feeders.append(chain)
    while idx < 66:
        mx.create_line(net, buses[feeders[-1][-1]], buses[idx], **line_args)
        feeders[-1].append(idx)
        idx += 1

    for chain in feeders:
        for i in range(len(chain) - 2):
            mx.create_line(net, buses[chain[i]], buses[chain[i + 2]], **line_args)

    for i in range(len(feeders)):
        for j in range(i + 1, len(feeders)):
            for k in range(min(len(feeders[i]), len(feeders[j]))):
                if k % 2 == 0:
                    mx.create_line(
                        net, buses[feeders[i][k]], buses[feeders[j][k]], **line_args
                    )
    for i in range(1, 66, 3):
        j = (i + 7) % 66
        if j != 0:
            mx.create_line(net, buses[i], buses[j], **line_args)
    for i in range(1, 66):
        if i % 2 == 0:
            mx.create_power_load(net, buses[i], p_mw=0.5, q_mvar=0.0)
    for i in range(1, 66):
        if i % 10 == 0:
            mx.create_power_generator(net, buses[i], p_mw=1.0, q_mvar=0.0)
    return net


@pytest.mark.parametrize(
    "pp_builder,monee_builder",
    [
        (PP_create_two_nodes_power_example, monee_create_two_nodes_power_example),
        (PP_create_three_string_network, monee_create_three_string_network),
        (pp_create_11bus_low_meshed, monee_create_11bus_low_meshed),
        (pp_create_11bus_high_meshed, monee_create_11bus_high_meshed),
        (pp_create_66bus_high_meshed, monee_create_66bus_high_meshed),
    ],
    ids=["two_nodes", "three_string", "11bus_low", "11bus_high", "66bus_high"],
)
def test_pp_ac_monee_ac_and_qc_agree(pp_builder, monee_builder):
    pp_net = pp_builder()
    pp.runpp(pp_net)
    expected = pp_net.res_ext_grid["p_mw"].sum()

    ac_net = monee_builder()
    ac_net.apply_formulation(EL_NLP_FORMULATION)
    ac = run_energy_flow(ac_net)

    qc_net = monee_builder()
    qc_net.apply_formulation(EL_QC_FORMULATION)
    qc = run_energy_flow_optimization(qc_net, None, solver=PyomoSolver())

    for result in (ac, qc):
        assert -result.get(mm.Bus)["p_mw"].iloc[0] == pytest.approx(expected, abs=1e-4)
