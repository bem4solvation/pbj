import os
import numpy as np
import pbj
from pbj import PBJ_PATH

# run with: python -m pytest -qq test_polarizable.py -s


def richardson_extrapolation(e_coarse: float, e_fine: float, ratio: float, order: float = 1.0) -> float:
    """Extrapolate energy to h -> 0 from coarse and fine mesh values."""
    return e_fine + (e_fine - e_coarse) / ((ratio ** order) - 1.0)


def estimate_convergence_order(e0: float, e1: float, e2: float, ratio: float) -> float:
    """Estimate observed order p from three uniformly refined meshes (h0 > h1 > h2)."""
    denom = abs(e1 - e2)
    if denom == 0.0:
        return np.nan
    return np.log(abs(e0 - e1) / denom) / np.log(ratio)


def test_single():
    def solutes():
        simulation_all = []
        print("Creating solute meshes")
        pqrpath = os.path.join(PBJ_PATH, "tests", "1pgb", "1pgb.xyz")
        mesh_densities = [2.0, 2.0 * np.sqrt(2.0), 4.0]

        for mesh_dens in mesh_densities:
            simulation = pbj.implicit_solvent.Simulation(
                simulation_type="lpbe", force_field="amoeba"
            )
            simulation.add_solute(
                pqrpath,
                mesh_density=mesh_dens,
                radius_keyword="vdw",
                solute_radius_type="PB",
                ep_in=1.0,
            )
            simulation_all.append(simulation)
        return simulation_all

    simulations = solutes()
    energy_vals = []
    mesh_densities = []

    ratio = np.sqrt(2)
    order = 1.0  
    solvation_value = -809.94  # reference value cooper2019 jcc paper

    with open("test_results_single_polarizable.txt", "w") as file:
        for simulation in simulations:
            simulation.calculate_solvation_energy()
            energy_val = simulation.solutes[0].results["electrostatic_solvation_energy"]
            mesh_dens = simulation.solutes[0].mesh_density
            energy_vals.append(energy_val)
            mesh_densities.append(mesh_dens)
            print(f"Mesh density: {mesh_dens:.4f}, Solvation energy: {energy_val:.4f}")
            file.write(
                f"Mesh density: {mesh_dens:.4f}, Solvation energy: {energy_val:.4f}\n"
            )

        observed_order = estimate_convergence_order(
            energy_vals[0], energy_vals[1], energy_vals[2], ratio
        )

        energy_val_extrapolated = richardson_extrapolation(
            e_coarse=energy_vals[-2],
            e_fine=energy_vals[-1],
            ratio=ratio,
            order=order,
        )

        rel_error_energy = (
            abs(energy_val_extrapolated - solvation_value) / abs(solvation_value)
        )

        file.write(f"\nReference solvation energy (kcal/mol): {solvation_value:.4f}\n")
        file.write(f"Observed convergence order p: {observed_order:.4f}\n")
        file.write(
            f"Extrapolated solvation energy (r={ratio:.4f}, p={order:.1f}): "
            f"{energy_val_extrapolated:.4f} kcal/mol\n"
        )
        file.write(f"Relative error (extrapolated): {rel_error_energy:.4e}\n")

    np.testing.assert_allclose(energy_val_extrapolated, solvation_value, rtol=1e-2)
