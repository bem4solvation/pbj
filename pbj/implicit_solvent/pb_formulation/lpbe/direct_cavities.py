import numpy as np
import bempp_cl as bempp
import bempp_cl.api
import os

"""Direct single-surface Poisson-Boltzmann formulation.

This module assembles the standard two-field boundary-integral system for a single
solvent-solute interface using Laplace and modified Helmholtz operators.
"""

from bempp_cl.api.operators.boundary import sparse, laplace, modified_helmholtz
from pbj.implicit_solvent.pb_formulation.common import calculate_potential_one_surface

invert_potential = False


def verify_parameters(self):
    return True


def lhs(self):

    n_cav = len(self.cavities["mesh"])
    total_blocks = 2 + 2 * n_cav
    A = bempp.api.BlockedOperator(total_blocks, total_blocks)

    ep_in = self.ep_in
    ep_out = self.ep_ex
    kappa = self.kappa
    operator_assembler = self.operator_assembler

    dirichl_sol = self.dirichl_space
    neumann_sol = self.neumann_space

    # 1. Bloque diagonal de la superficie externa del soluto (índices 0, 1)
    id_sol = sparse.identity(dirichl_sol, dirichl_sol, dirichl_sol)
    slp_in_sol = laplace.single_layer(
        neumann_sol, dirichl_sol, dirichl_sol, assembler=operator_assembler
    )
    dlp_in_sol = laplace.double_layer(
        dirichl_sol, dirichl_sol, dirichl_sol, assembler=operator_assembler
    )
    slp_out_sol = modified_helmholtz.single_layer(
        neumann_sol, dirichl_sol, dirichl_sol, kappa, assembler=operator_assembler
    )
    dlp_out_sol = modified_helmholtz.double_layer(
        dirichl_sol, dirichl_sol, dirichl_sol, kappa, assembler=operator_assembler
    )

    A[0, 0] = 0.5 * id_sol + dlp_in_sol
    A[0, 1] = -slp_in_sol
    A[1, 0] = 0.5 * id_sol - dlp_out_sol
    A[1, 1] = (ep_in / ep_out) * slp_out_sol

    # 2. Bloques asociados a cada cavidad y sus acoplamientos
    for i in range(n_cav):
        row_i = 2 + 2 * i
        col_i = 2 + 2 * i

        dirichl_cav_i = self.cavities["dirichl_space"][i]
        neumann_cav_i = self.cavities["neumann_space"][i]
        # Asumimos ep_cav = ep_ex si no se especifica explícitamente por cavidad
        ep_cav_i = self.cavities["ep"][i] if "ep" in self.cavities else ep_out

        # --- Bloque diagonal propio de la cavidad i ---
        id_cav_i = sparse.identity(dirichl_cav_i, dirichl_cav_i, dirichl_cav_i)
        # Operadores dentro de la cavidad (Ecuación interior de c_i, Ec. 32)
        slp_cav_i = laplace.single_layer(
            neumann_cav_i, dirichl_cav_i, dirichl_cav_i, assembler=operator_assembler
        )
        dlp_cav_i = laplace.double_layer(
            dirichl_cav_i, dirichl_cav_i, dirichl_cav_i, assembler=operator_assembler
        )
        # Operadores en el medio del soluto (Ecuación exterior de c_i, Ec. 33)
        slp_in_cav_i = laplace.single_layer(
            neumann_cav_i, dirichl_cav_i, dirichl_cav_i, assembler=operator_assembler
        )
        dlp_in_cav_i = laplace.double_layer(
            dirichl_cav_i, dirichl_cav_i, dirichl_cav_i, assembler=operator_assembler
        )

        A[row_i, col_i] = 0.5 * id_cav_i + dlp_cav_i
        A[row_i, col_i + 1] = -slp_cav_i
        A[row_i + 1, col_i] = 0.5 * id_cav_i - dlp_in_cav_i
        A[row_i + 1, col_i + 1] = (ep_cav_i / ep_in) * slp_in_cav_i

        # --- Acoplamiento Cavidad i (fuente) -> Soluto exterior (destino) (Ec. 34) ---
        # Suma a la ecuación interior del nodo padre (fila 0)
        dlp_cav_to_sol = laplace.double_layer(
            dirichl_cav_i, dirichl_sol, dirichl_sol, assembler=operator_assembler
        )
        slp_cav_to_sol = laplace.single_layer(
            neumann_cav_i, dirichl_sol, dirichl_sol, assembler=operator_assembler
        )
        A[0, col_i] = -dlp_cav_to_sol
        A[0, col_i + 1] = (ep_cav_i / ep_in) * slp_cav_to_sol

        # --- Acoplamiento Soluto exterior (fuente) -> Cavidad i (destino) (Ec. 36) ---
        # Suma a la ecuación exterior del nodo hijo (fila row_i + 1)
        dlp_sol_to_cav = laplace.double_layer(
            dirichl_sol, dirichl_cav_i, dirichl_cav_i, assembler=operator_assembler
        )
        slp_sol_to_cav = laplace.single_layer(
            neumann_sol, dirichl_cav_i, dirichl_cav_i, assembler=operator_assembler
        )
        A[row_i + 1, 0] = dlp_sol_to_cav
        A[row_i + 1, 1] = -slp_sol_to_cav

        # --- Acoplamiento Cavidad j (fuente) -> Cavidad i (destino) para j != i (Ec. 35) ---
        # Suma a la ecuación exterior de la cavidad hermana (fila row_i + 1)
        for j in range(n_cav):
            if i == j:
                continue
            col_j = 2 + 2 * j
            dirichl_cav_j = self.cavities["dirichl_space"][j]
            neumann_cav_j = self.cavities["neumann_space"][j]
            ep_cav_j = self.cavities["ep"][j] if "ep" in self.cavities else ep_out

            dlp_cavj_to_cavi = laplace.double_layer(
                dirichl_cav_j,
                dirichl_cav_i,
                dirichl_cav_i,
                assembler=operator_assembler,
            )
            slp_cavj_to_cavi = laplace.single_layer(
                neumann_cav_j,
                dirichl_cav_i,
                dirichl_cav_i,
                assembler=operator_assembler,
            )
            A[row_i + 1, col_j] = -dlp_cavj_to_cavi
            A[row_i + 1, col_j + 1] = (ep_cav_j / ep_in) * slp_cavj_to_cavi

    self.matrices["A"] = A


def rhs(self):

    dirichl_sol = self.dirichl_space
    neumann_sol = self.neumann_space
    q = self.q
    x_q = self.x_q
    ep_in = self.ep_in
    rhs_constructor = self.rhs_constructor
    n_cav = (
        len(self.cavities["mesh"])
        if hasattr(self, "cavities") and "mesh" in self.cavities
        else 0
    )

    def _build_fmm_func():
        @bempp.api.callable(vectorized=True)
        def fmm_green_func(x, n, domain_index, result):
            import exafmm.laplace as _laplace

            sources = _laplace.init_sources(x_q, q)
            targets = _laplace.init_targets(x.T)
            fmm = _laplace.LaplaceFmm(p=10, ncrit=500, filename=".rhs.tmp")
            tree = _laplace.setup(sources, targets, fmm)
            values = _laplace.evaluate(tree, fmm)
            os.remove(".rhs.tmp")
            result[:] = values[:, 0] / ep_in

        return fmm_green_func

    def _build_charges_func():
        @bempp.api.real_callable
        def charges_fun(x, n, domain_index, result):
            nrm = np.sqrt(
                (x[0] - x_q[:, 0]) ** 2
                + (x[1] - x_q[:, 1]) ** 2
                + (x[2] - x_q[:, 2]) ** 2
            )
            aux = np.sum(q / nrm)
            result[0] = aux / (4 * np.pi * ep_in)

        return charges_fun

    if rhs_constructor == "fmm":
        pot_func = _build_fmm_func()
        rhs_sol_pot = bempp.api.GridFunction(dirichl_sol, fun=pot_func)
    else:
        pot_func = _build_charges_func()
        rhs_sol_pot = bempp.api.GridFunction(dirichl_sol, fun=pot_func)

    rhs_sol_zero = bempp.api.GridFunction(
        neumann_sol, coefficients=np.zeros(neumann_sol.global_dof_count)
    )

    rhs_list = [rhs_sol_pot, rhs_sol_zero]
    self.rhs["rhs_1"], self.rhs["rhs_2"] = rhs_sol_pot, rhs_sol_zero

    for i in range(n_cav):
        dirichl_cav_i = self.cavities["dirichl_space"][i]
        neumann_cav_i = self.cavities["neumann_space"][i]

        # Ecuación interior de la cavidad i: sin cargas internas -> 0
        rhs_cav_interior = bempp.api.GridFunction(
            dirichl_cav_i,
            coefficients=np.zeros(dirichl_cav_i.global_dof_count),
        )
        # Ecuación exterior de la cavidad i: potencial de las cargas en el soluto
        rhs_cav_exterior = bempp.api.GridFunction(neumann_cav_i, fun=pot_func)

        rhs_list.extend([rhs_cav_interior, rhs_cav_exterior])
        self.rhs[f"rhs_cav_{i}_1"] = rhs_cav_interior
        self.rhs[f"rhs_cav_{i}_2"] = rhs_cav_exterior

    self.rhs["rhs_final"] = rhs_list
    self.rhs["rhs_permanent_multipole_1"] = rhs_sol_pot
    self.rhs["rhs_permanent_multipole_2"] = rhs_sol_zero
    self.rhs["rhs_permanent_multipole_final"] = rhs_list


def block_diagonal_preconditioner(solute):

    import pbj.implicit_solvent.utils as utils

    solute.matrices["A_final"] = solute.matrices["A"]
    solute.matrices["A_discrete"] = utils.matrix_to_discrete_form(
        solute.matrices["A_final"], "strong"
    )

    solute.rhs["rhs_discrete"] = utils.rhs_to_discrete_form(
        solute.rhs["rhs_final"], "strong", solute.matrices["A"]
    )


def mass_matrix_preconditioner(solute):
    import pbj.implicit_solvent.utils as utils

    # Option A:
    """
    from bempp.api.utils.helpers import get_inverse_mass_matrix
    from bempp.api.assembly.blocked_operator import BlockedDiscreteOperator

    matrix = solute.matrices["A"]
    nrows = len(matrix.range_spaces)
    range_ops = np.empty((nrows, nrows), dtype="O")

    for index in range(nrows):
        range_ops[index, index] = get_inverse_mass_matrix(matrix.range_spaces[index],
                                                          matrix.dual_to_range_spaces[index])

    preconditioner = BlockedDiscreteOperator(range_ops)
    solute.matrices['preconditioning_matrix_gmres'] = preconditioner
    solute.matrices["A_final"] = solute.matrices["A"]
    solute.rhs["rhs_final"] = [solute.rhs["rhs_1"], solute.rhs["rhs_2"]]
    solute.matrices["A_discrete"] = utils.matrix_to_discrete_form(solute.matrices["A_final"], "weak")
    solute.rhs["rhs_discrete"] = utils.rhs_to_discrete_form(solute.rhs["rhs_final"], "weak", solute.matrices["A"])

    """

    solute.matrices["A_final"] = solute.matrices["A"]
    solute.matrices["A_discrete"] = utils.matrix_to_discrete_form(
        solute.matrices["A_final"], "strong"
    )

    solute.rhs["rhs_discrete"] = utils.rhs_to_discrete_form(
        solute.rhs["rhs_final"], "strong", solute.matrices["A"]
    )


def mass_matrix_preconditioner_rhs(solute):
    import pbj.implicit_solvent.utils as utils

    solute.rhs["rhs_discrete"] = utils.rhs_to_discrete_form(
        solute.rhs["rhs_final"], "strong", solute.matrices["A"]
    )


def calculate_potential(self, rerun_all, rerun_rhs):
    calculate_potential_one_surface(self, rerun_all, rerun_rhs)


def lhs_inter_solute_interactions(self, solute_target, solute_source):

    return

    # return A_inter.weak_form()  # should always be weak_form, as preconditioner doesn't touch it
