# import sys
# import os
# sys.path.insert(0, os.path.abspath("../.."))
import pbj

# from inspect import getmembers, ismodule, isfunction
import numpy as np
from pbj import PBJ_PATH
import os

# run with: python -m pytest -qq test_polarizable.py -s


def test_single():

    def solutes():
        """Generate a list of standard sphere solute meshes at powers-of-two densities.

        Loads the ion_born pqr file (sphere radius 1, charge 1) file and generates
        four distinct sphere meshes with exponentially increasing mesh densities (2, 4, 8, and 16) using
        the MSMS generator.

        Returns:
            list of pbj.implicit_solvent.Solute: A list containing four initialized Solute
                                                 mesh objects corresponding to the
                                                 specified mesh densities.
        """
        simulation_all = []
        print("Creating solute meshes")
        pqrpath = os.path.join(PBJ_PATH, "tests", "1pgb", "1pgb.xyz")
        for mesh_dens in [2, 4]:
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

    solutes = solutes()
    energy_vals = []
    file = open("test_results_single_polarizable.txt", "w")
    for simulation in solutes:
        simulation.calculate_solvation_energy()
        energy_val = simulation.solutes[0].results["electrostatic_solvation_energy"]
        energy_vals.append(energy_val)
        file.write(
            f"Mesh density: {simulation.solutes[0].mesh_density}, Solvation energy: {energy_val:.4f} \n"
        )

    solvation_value = -809.94  # reference value cooper2019 jcc paper
    file.write(f"Reference solvation energy (kcal/mol): {float(solvation_value):.4f}\n")
    # Calculate and print relative errors
    energy_val_extrapolated = energy_vals[-1] + (energy_vals[-1] - energy_vals[-2]) / (
        (2) ** 2 - 1
    )
    rel_error_energy = abs(energy_val_extrapolated - solvation_value) / abs(
        solvation_value
    )

    file.write(
        f"\nExtrapolated solvation energy at r=2: {energy_val_extrapolated:.4f} kcal/mol\n"
    )
    file.write(
        f"\nRelative error for solvation energy (extrapolated r=2): {rel_error_energy:.4e}\n"
    )

    np.testing.assert_allclose(energy_val_extrapolated, solvation_value, rtol=1e-2)

    file.close()
