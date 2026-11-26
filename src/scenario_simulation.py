import pandapower as pp


def simulate_load_scenario(load_percentage, disturbance_percentage=0):
    """
    Simulate IEEE 118-bus grid at a specified percentage
    of its nominal active and reactive load.

    Returns Bus 53 voltage, phase angle, and grid status.
    """

    if not 80 <= load_percentage <= 123:
        raise ValueError("Load percentage must be between 80 and 123.")

    # Create a fresh IEEE 118-bus network
    net = pp.networks.case118()

    # Preserve nominal load values
    base_p = net.load.p_mw.copy()
    base_q = net.load.q_mvar.copy()

    # Apply selected load multiplier
    factor = load_percentage / 100.0

    net.load.loc[:, "p_mw"] = base_p * factor
    net.load.loc[:, "q_mvar"] = base_q * factor
        # Apply an additional disturbance to total grid demand
    disturbance_factor = 1.0 + disturbance_percentage / 100.0

    net.load.loc[:, "p_mw"] *= disturbance_factor
    net.load.loc[:, "q_mvar"] *= disturbance_factor

    try:
        # Run AC power-flow simulation
        pp.runpp(net, algorithm="nr", numba=True)

        if not net.converged:
            return {
                "converged": False,
                "load_percentage": load_percentage
            }

        # Pandapower index 52 corresponds to Bus 53

        bus_voltages = {
            f"Bus {index + 1}": float(value)
            for index, value in enumerate(net.res_bus.vm_pu)
        }
        voltage = float(net.res_bus.vm_pu.loc[52])
        angle = float(net.res_bus.va_degree.loc[52])

        return {
            "converged": True,
            "load_percentage": load_percentage,
            "voltage_pu": voltage,
            "angle_degree": angle,
            "bus_voltages": bus_voltages,
            "warning": voltage < 0.95,
            "violation": voltage < 0.94
        }

    except Exception as error:
        return {
            "converged": False,
            "load_percentage": load_percentage,
            "error": str(error)
        }
