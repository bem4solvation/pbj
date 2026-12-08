# import sys
# import os
# sys.path.insert(0, os.path.abspath("../.."))
import pbj

# from inspect import getmembers, ismodule, isfunction
import numpy as np
from pbj import PBJ_PATH
import os

# run with: python -m pytest -qq test_npbe.py -s


def test_single():

    def spheres():
        """Generate a list of standard sphere solute meshes at powers-of-two densities.

        Loads the ion_born pqr file (sphere radius 1, charge 1) file and generates
        four distinct sphere meshes with exponentially increasing mesh densities (2, 4, 8, and 16) using
        the MSMS generator.

        Returns:
            list of pbj.implicit_solvent.Solute: A list containing four initialized Solute
                                                 mesh objects corresponding to the
                                                 specified mesh densities.
        """
        spheres = []
        print("Creating sphere meshes")
        pqrpath = os.path.join(PBJ_PATH, "tests", "spheres", "test_npbe.pqr")
        for mesh_dens in [1, 1.9, 3.8, 7.5]:
            sphere = pbj.implicit_solvent.Simulation(simulation_type="npbe")
            sphere.add_solute(
                pqrpath,
                mesh_density=mesh_dens,
                max_volume_size=1 / (mesh_dens**3),
                mesh_generator="msms",
                ep_in=4.0,
            )
            spheres.append(sphere)
        return spheres

    spheres = spheres()
    energy_vals = []
    file = open("test_results_single_npbe.txt", "w")
    for simulation in spheres:
        simulation.calculate_solvation_energy()
        energy_val = simulation.solutes[0].results["electrostatic_solvation_energy"]
        energy_vals.append(energy_val)
        file.write(
            f"Mesh density: {simulation.solutes[0].mesh_density}, Solvation energy: {energy_val:.4f} \n"
        )

    solvation_value = -180.98
    file.write(f"Reference solvation energy (kcal/mol): {float(solvation_value):.4f}\n")
    # Calculate and print relative errors
    energy_val_extrapolated = energy_vals[-1] + (energy_vals[-1] - energy_vals[-2]) / (
        (2) ** 1 - 1
    )
    rel_error_energy = abs(energy_val_extrapolated - solvation_value) / abs(
        solvation_value
    )

    print(
        f"\nRelative error for solvation energy (extrapolated r=1): {rel_error_energy:.4e}"
    )

    file.write(
        f"\nExtrapolated solvation energy at r=1: {energy_val_extrapolated:.4f} kcal/mol\n"
    )
    file.write(
        f"\nRelative error for solvation energy (extrapolated r=1): {rel_error_energy:.4e}\n"
    )

    np.testing.assert_allclose(energy_val_extrapolated, solvation_value, rtol=1e-2)

    file.close()
