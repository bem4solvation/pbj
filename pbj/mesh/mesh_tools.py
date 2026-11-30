import trimesh
import numpy as np
import subprocess
import os
import bempp_cl as bempp
import bempp_cl.api
import platform
import shutil
import gmsh
import pyvista as pv
import tetgen
import meshio
import dolfinx
from scipy.spatial import KDTree
from numba import prange
from mpi4py import MPI
from dolfinx.io import XDMFFile


def check_cavity(mesh, fill_cavities=True, volume_cutoff=11.4):
    r"""Detects, filters, and removes internal or isolated cavities within a mesh.

    Splits a disconnected mesh into its separate connected components, treating the
    largest component as the main body. The remaining components (cavities) are
    evaluated and removed if they reside outside the main body or fall below a
    specified volume threshold.

    Args:
        mesh (object): The input mesh object containing `.vertices.T` and
            `.elements.T` attributes compatible with trimesh initialization.
        fill_cavities (bool, optional): If True, proceeds with cavity detection
            and filtering. If False, skips processing and returns the original mesh.
            Defaults to True.
        volume_cutoff (float, optional): The volume threshold below which smaller
            internal cavities will be flagged for removal. Defaults to 11.4.

    Returns:
        bempp_cl.api.Grid or object: A new BEMPP Grid object generated from the
            cleaned largest mesh component, or the original input mesh if no
            cavities were processed.
    """
    mesh_raw = trimesh.Trimesh(vertices=mesh.vertices.T, faces=mesh.elements.T)
    mesh_split = mesh_raw.split()
    if len(mesh_split) == 1 or not fill_cavities:
        print("No cavities detected in the mesh")
        return mesh

    mesh_split = sorted(mesh_split, key=lambda m: abs(m.volume), reverse=True)
    volumes = [abs(m.volume) for m in mesh_split]
    print(["Mesh volumes detected: {:.2f}".format(v) for v in volumes])
    largest_mesh = mesh_split[0]

    idx_remove = set()
    grids = []
    for i, comp in enumerate(mesh_split):
        if i == 0:
            grids.append(bempp_cl.api.Grid(comp.vertices.T, comp.faces.T))
            continue
        centroid = comp.centroid.reshape(1, 3)
        try:
            inside = largest_mesh.contains(centroid)[0]
        except Exception:
            inside = False

        if not inside:
            idx_remove.add(i)
            print(
                "Cavity index {:d} far off the largest mesh detected and removed with volume {:.2f}.".format(
                    i, abs(comp.volume)
                )
            )

        elif abs(comp.volume) < volume_cutoff and fill_cavities:
            idx_remove.add(i)
            print(
                "Small inner cavity index {:d} detected and removed with volume {:.2f}.".format(
                    i, abs(comp.volume)
                )
            )

        else:
            grids.append(bempp_cl.api.Grid(comp.vertices.T, comp.faces.T))

    print("{} cavities detected and removed.".format(len(idx_remove)))
    print("{} mesh surfaces retained.".format(len(grids)))

    return grids[0] if len(grids) == 1 else grids


def fix_mesh(mesh):
    r"""Loads a mesh from text files and iteratively attempts to repair it into a watertight surface.

    This function reads face indices and vertex coordinates from separate text files,
    initializes a `trimesh` object, and applies initial healing operations. If the mesh
    is not watertight, it runs an iterative loop to identify broken faces and snap/merge
    vertices that lie within a small distance tolerance.

    Args:
        mesh_face_path (str): File path to the text file containing the face indices.
        mesh_vert_path (str): File path to the text file containing the vertex
            coordinates (X, Y, Z).

    Returns:
        trimesh.Trimesh: The repaired and processed mesh object.

    Notes:
        Prints a warning to the console if the mesh cannot be made completely
        watertight within the maximum iteration limit (20).
    """
    mesh = trimesh.Trimesh(vertices=mesh.vertices.T, faces=mesh.elements.T)
    mesh.fill_holes()
    mesh.process()
    iter_limit = 20
    iteration = 0
    while not mesh.is_watertight and iteration < iter_limit:
        merge_tolerance = 0.05
        needy_faces = trimesh.repair.broken_faces(mesh)
        for vert_nf in mesh.faces[needy_faces]:
            for nf in vert_nf:
                for c, check in enumerate(
                    np.linalg.norm(mesh.vertices[vert_nf] - mesh.vertices[nf], axis=1)
                ):
                    if (check < merge_tolerance) & (0 < check):
                        mesh.vertices[nf] = mesh.vertices[vert_nf[c]]
        iteration += 1
    if iteration > iter_limit - 1:
        print("Warning: Mesh is not watertight")
    mesh.fill_holes()
    mesh.process()
    return bempp_cl.api.Grid(mesh.vertices.T, mesh.faces.T)


# Revisar función, elegir paquete correcto o buscar opción de ejecutable:
def convert_pdb2pqr(mesh_pdb_path, mesh_pqr_path, force_field, str_flag=""):
    r"""Invokes the PDB2PQR tool via subprocess to parameterize a PDB structure into a PQR file.

    Assigns atomic charges and radii based on the specified force field, generating
    the topology configuration required for downstream continuum electrostatics.

    Args:
        mesh_pdb_path (str): Absolute file path to the source `.pdb` file.
        mesh_pqr_path (str): Absolute target path for the output parameterized `.pqr` file.
        force_field (str): The capitalization-agnostic force field identifier
            (e.g., 'AMBER', 'CHARMM', 'PARSE', 'TYL06').
        str_flag (str, optional): Additional command-line flags to pass directly to the
            `pdb2pqr30` executable. Defaults to an empty string.

    Returns:
        None
    """
    force_field = force_field.upper()
    if str_flag:
        subprocess.call(
            ["pdb2pqr30", str_flag, "--ff=" + force_field, mesh_pdb_path, mesh_pqr_path]
        )
    else:
        subprocess.call(
            ["pdb2pqr30", "--ff=" + force_field, mesh_pdb_path, mesh_pqr_path]
        )


# Funciona bien:
def convert_pqr2xyzr(mesh_pqr_path, mesh_xyzr_path):
    """Parses a PQR file and extracts coordinates and radii into a simplified XYZR format.

    Filters for 'ATOM' records and writes out rows containing only the Cartesian
    coordinates ($x, y, z$) and the atomic radius ($r$) for each atom.

    Args:
        mesh_pqr_path (str): Absolute file path to the input `.pqr` file.
        mesh_xyzr_path (str): Absolute target path for the output `.xyzr` file.

    Returns:
        None
    """
    pqr_file = open(mesh_pqr_path, "r")
    pqr_data = pqr_file.read().split("\n")
    xyzr_file = open(mesh_xyzr_path, "w")
    for line in pqr_data:
        line = line.split()
        if len(line) == 0 or line[0] != "ATOM":
            continue
        xyzr_file.write(
            line[5] + "\t" + line[6] + "\t" + line[7] + "\t" + line[9] + "\n"
        )
    pqr_file.close()
    xyzr_file.close()


def create_thickness_xyzr(mesh_xyzr_path, mesh_xyzr_thickness_path, thickness):

    xyzr_file = open(mesh_xyzr_path, "r")
    thickness_file = open(mesh_xyzr_thickness_path, "w")
    for line in xyzr_file:
        line = line.split()
        if len(line) > 0:
            radii = float(line[-1])
            if radii > 0:
                thickness_radii = radii + thickness
            else:
                thickness_radii = radii
            line[-1] = str(thickness_radii)
            thickness_line = "\t".join(line) + "\n"
            thickness_file.write(thickness_line)
    xyzr_file.close()
    thickness_file.close()


# Probar en Linux:
def generate_msms_mesh(mesh_xyzr_path, output_dir, output_name, density, probe_radius):
    """Generates a Solvent-Excluded Surface (SES) mesh using the external MSMS executable.

    Produces paired `.face` and `.vert` files without headers in the specified target directory.

    Args:
        mesh_xyzr_path (str): Absolute file path to the input `.xyzr` structural file.
        output_dir (str): Absolute path to the directory where the output mesh files will be stored.
        output_name (str): Base filename string for the generated `.face` and `.vert` files.
        density (float): Triangle density on the molecular surface (typically $1.0$ for large structures,
            $3.0$ for smaller systems).
        probe_radius (float): Radius of the rolling solvent probe (typically $1.4\text{ Å}$ for water).

    Returns:
        None
    """
    from pbj import PBJ_PATH

    path = os.path.join(output_dir, output_name)
    msms_dir = os.path.join(PBJ_PATH, "mesh", "ExternalSoftware", "MSMS", "")
    if platform.system() == "Linux":
        external_file = "msms"
        os.system("chmod +x " + msms_dir + external_file)
    elif platform.system() == "Windows":
        external_file = "msms.exe"
    command = (
        msms_dir
        + external_file
        + " -if "
        + mesh_xyzr_path
        + " -of "
        + path
        + " -p "
        + str(probe_radius)
        + " -d "
        + str(density)
        + " -no_header"
    )
    print(command)
    os.system(command)


# Averiguar por qué terminamos en dos directorios más arriba
def generate_nanoshaper_mesh(
    mesh_xyzr_path,
    output_dir,
    output_name,
    density,
    probe_radius,
    save_mesh_build_files,
    cavity_cutoff=11.4,
    fill_cavities=True,
):
    """Generates a molecular surface mesh using NanoShaper via a temporary workspace.

    Dynamically populates a `surfaceConfiguration.prm` parameter template, switches
    working directories to execute the correct architecture-dependent binary, and
    cleans up intermediate files depending on the persistence configuration.

    Args:
        mesh_xyzr_path (str): Absolute file path to the source `.xyzr` file.
        output_dir (str): Absolute path to the destination directory for the final mesh.
        output_name (str): Base filename prefix for the generated `.face` and `.vert` files.
        density (float): Grid scale resolution value passed directly to NanoShaper.
        probe_radius (float): Rolling probe sphere radius used to construct the analytical interface.
        save_mesh_build_files (bool): If True, retains the raw NanoShaper working directory
            (`/nanotemp`) instead of deleting it.
        cavity_cutoff (float): Cutoff value for cavity detection.
        fill_cavities (bool): If True, fills detected cavities.

    Returns:
        None
    """
    from pbj import PBJ_PATH

    nanoshaper_dir = os.path.join(
        PBJ_PATH, "mesh", "ExternalSoftware", "NanoShaper", ""
    )
    nanoshaper_temp_dir = os.path.join(output_dir, "nanotemp", "")

    if not os.path.exists(nanoshaper_temp_dir):
        os.makedirs(nanoshaper_temp_dir)

    # Execute NanoShaper
    config_template_file = open(nanoshaper_dir + "config", "r")
    config_file = open(nanoshaper_temp_dir + "surfaceConfiguration.prm", "w")
    for line in config_template_file:
        if "XYZR_FileName" in line:
            line = "XYZR_FileName = " + mesh_xyzr_path + " \n"
        elif "Grid_scale" in line:
            line = "Grid_scale = {:04.1f} \n".format(density)
        elif "Probe_Radius" in line:
            line = "Probe_Radius = {:03.1f} \n".format(probe_radius)
        elif "Conditional_Volume_Filling_Value" in line:
            line = "Conditional_Volume_Filling_Value = {:03.1f} \n".format(
                cavity_cutoff
            )
        elif "Cavity_Detection_Filling" in line:
            line = "Cavity_Detection_Filling = {:s} \n".format(
                str(fill_cavities).lower()
            )
        config_file.write(line)

    config_file.close()
    config_template_file.close()

    original_dir = os.getcwd()
    os.chdir(nanoshaper_temp_dir)
    if platform.system() == "Linux":
        os.system("chmod +x " + nanoshaper_dir + "NanoShaper")
        os.system(nanoshaper_dir + "NanoShaper")
    elif platform.system() == "Windows":
        if platform.architecture()[0] == "32bit":
            os.system(
                nanoshaper_dir
                + "NanoShaper32.exe"
                + " "
                + nanoshaper_temp_dir
                + "surfaceConfiguration.prm"
            )
        elif platform.architecture()[0] == "64bit":
            os.system(
                nanoshaper_dir
                + "NanoShaper64.exe"
                + " "
                + nanoshaper_temp_dir
                + "surfaceConfiguration.prm"
            )
    os.chdir(original_dir)

    try:
        vert_file = open(nanoshaper_temp_dir + "triangulatedSurf.vert", "r")
        vert = vert_file.readlines()
        vert_file.close()
        face_file = open(nanoshaper_temp_dir + "triangulatedSurf.face", "r")
        face = face_file.readlines()
        face_file.close()

        target_dir = os.path.dirname(os.path.abspath(nanoshaper_temp_dir))
        target_output = os.path.join(target_dir, output_name)
        vert_file = open(target_output + ".vert", "w")
        vert_file.write("".join(vert[3:]))
        vert_file.close()
        face_file = open(target_output + ".face", "w")
        face_file.write("".join(face[3:]))
        face_file.close()

        if not save_mesh_build_files:
            shutil.rmtree(nanoshaper_temp_dir)

    except (OSError, FileNotFoundError) as e:
        print("The file doesn't exist or it wasn't created by NanoShaper")
        print(f"Error: {e}")

    finally:
        os.chdir(original_dir)


def convert_msms2off(mesh_face_path, mesh_vert_path, mesh_off_path):
    """Converts a raw MSMS `.face` and `.vert` file pairing into a unified Geomview OFF mesh file.

    Applies a 1-based to 0-based index shift to the surface triangulation matrix during
    the reformatting.

    Args:
        mesh_face_path (str): Absolute file path to the input MSMS `.face` file.
        mesh_vert_path (str): Absolute file path to the input MSMS `.vert` file.
        mesh_off_path (str): Absolute target file path for the output `.off` file.

    Returns:
        None
    """
    face = open(mesh_face_path, "r").read()
    vert = open(mesh_vert_path, "r").read()

    faces = np.vstack(np.char.split(face.split("\n")[0:-1]))[:, :3].astype(int) - 1
    verts = np.vstack(np.char.split(vert.split("\n")[0:-1]))[:, :3].astype(float)

    data = open(mesh_off_path, "w")
    data.write("OFF" + "\n")
    data.write(str(verts.shape[0]) + " " + str(faces.shape[0]) + " " + str(0) + "\n")
    for vert in verts:
        data.write(str(vert[0]) + " " + str(vert[1]) + " " + str(vert[2]) + "\n")
    for face in faces:
        data.write(
            "3" + " " + str(face[0]) + " " + str(face[1]) + " " + str(face[2]) + "\n"
        )


def import_trimesh_mesh(mesh_face_path, mesh_vert_path):

    face = open(mesh_face_path, "r").read()
    vert = open(mesh_vert_path, "r").read()

    faces = np.vstack(np.char.split(face.split("\n")[0:-1]))[:, :3].astype(int) - 1
    verts = np.vstack(np.char.split(vert.split("\n")[0:-1]))[:, :3].astype(float)

    grid = trimesh.Trimesh(vertices=verts, faces=faces)
    return grid


def import_msms_mesh(mesh_face_path, mesh_vert_path):
    """Loads MSMS surface outputs directly into a Bempp Grid.

    Parses vertices and faces into independent NumPy arrays, transforms them into the
    required column-vector orientation, and instantiates the discrete Bempp mesh.

    Args:
        mesh_face_path (str): Absolute path to the source `.face` file.
        mesh_vert_path (str): Absolute path to the source `.vert` file.

    Returns:
        bempp_cl.api.Grid: The discrete boundary element surface grid object.
    """
    face = open(mesh_face_path, "r").read()
    vert = open(mesh_vert_path, "r").read()

    faces = np.vstack(np.char.split(face.split("\n")[0:-1]))[:, :3].astype(int) - 1
    verts = np.vstack(np.char.split(vert.split("\n")[0:-1]))[:, :3].astype(float)

    grid = bempp.api.Grid(verts.transpose(), faces.transpose())
    return grid


def import_off_mesh(mesh_off_path):
    """Loads a unified Geomview OFF file using Bempp's native I/O utilities.

    Args:
        mesh_off_path (str): Absolute path to the source `.off` file.

    Returns:
        bempp_cl.api.Grid: The instantiated discrete boundary element mesh.
    """
    grid = bempp.api.import_grid(mesh_off_path)
    return grid


def import_msh_mesh(mesh_msh_path):

    mesh_data = dolfinx.io.gmsh.read_from_msh(
        mesh_msh_path,
        MPI.COMM_WORLD,
        rank=0,
        gdim=3,
    )

    return mesh_data.mesh


def import_xmdf_mesh(mesh_xmdf_path):
    print(f"{mesh_xmdf_path}")
    with XDMFFile(MPI.COMM_WORLD, mesh_xmdf_path, "r") as xdmf:
        mesh_v = xdmf.read_mesh(name="Grid")

    return mesh_v


def density_to_nanoshaper_grid_scale_conversion(mesh_density):
    r"""Converts a standard face triangle density value into NanoShaper's internal spatial grid scale.

    Applies the empirically fitted power-law relationship:
    $$s = \text{round}\left(0.797 \cdot d^{0.507}, 2\right)$$
    where $d$ is the targeted surface triangle density and $s$ is the grid scale.

    Args:
        mesh_density (float): Targeted triangle surface density.

    Returns:
        float: The rounded grid scale parameter for the NanoShaper initialization file.
    """
    grid_scale = round(
        0.797 * (mesh_density**0.507), 2
    )  # Emperical relation found by creating meshes using nanoshaper and calculating their density
    return grid_scale


def generate_tetgen_mesh(
    faces_mesh_in,
    vertices_mesh_in,
    faces_mesh_out,
    vertices_mesh_out,
    mesh_dir,
    output_name,
    vol=0.1,
):

    combined_verts = np.vstack([vertices_mesh_in.T, vertices_mesh_out.T])
    faces_out_offset = faces_mesh_out.T + len(vertices_mesh_in.T)
    combined_faces_triplets = np.vstack([faces_mesh_in.T, faces_out_offset])
    pv_faces = np.column_stack(
        [np.full(len(combined_faces_triplets), 3), combined_faces_triplets]
    ).ravel()

    surface_mesh = pv.PolyData(combined_verts, pv_faces)
    tgen = tetgen.TetGen(surface_mesh)
    switches = "-pq2a" + str(vol) + "YAO2/3"
    tgen.tetrahedralize(switches=switches)
    target_output = os.path.join(mesh_dir, output_name)
    tgen.grid.save(target_output + "_temp.vtu")
    # pasar tetgen a dolfinx directo (ToDo)
    meshio.write(target_output + ".xdmf", meshio.read(target_output + "_temp.vtu"))

    return


def generate_gmsh_mesh(
    ses_stl_path,
    thickness_stl_path,
    mesh_dir,
    output_name,
    grid_scale,
    algorithm,
    gradation,
):

    if not gmsh.isInitialized():
        gmsh.initialize()

    gmsh.clear()
    gmsh.model.add("molecular_volume_coupled")

    # 1. Cargar las mallas STL
    gmsh.merge(ses_stl_path)
    surf_ses_tag = gmsh.model.getEntities(2)[-1][1]

    gmsh.merge(thickness_stl_path)
    surf_thickness_tag = gmsh.model.getEntities(2)[-1][1]

    # 2. Definición de Volúmenes y orientaciones (Ojo con las normales del hueco)
    sl_ses = gmsh.model.geo.addSurfaceLoop([surf_ses_tag])
    vol_solute = gmsh.model.geo.addVolume([sl_ses])

    sl_thickness_ext = gmsh.model.geo.addSurfaceLoop([surf_thickness_tag])
    vol_thickness = gmsh.model.geo.addVolume([sl_thickness_ext, sl_ses])

    gmsh.model.geo.synchronize()

    # 3. Asignación de Physical Groups (SIEMPRE antes de generate)
    gmsh.model.addPhysicalGroup(3, [vol_solute], tag=1, name="Solute")
    gmsh.model.addPhysicalGroup(3, [vol_thickness], tag=2, name="thickness")
    gmsh.model.addPhysicalGroup(2, [surf_ses_tag], tag=1, name="SES")
    gmsh.model.addPhysicalGroup(
        2, [surf_thickness_tag], tag=2, name="thickness Surface"
    )

    # 4. Configuración de algoritmos y campos de refinamiento
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.Algorithm3D", algorithm)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)

    gmsh.model.mesh.field.add("Distance", 1)
    gmsh.model.mesh.field.setNumbers(1, "SurfacesList", [surf_ses_tag])

    surface_size = 1.0 / grid_scale

    gmsh.model.mesh.field.add("MathEval", 2)
    gmsh.model.mesh.field.setString(2, "F", f"{surface_size} + {gradation}*F1")

    gmsh.model.mesh.field.add("Restrict", 3)
    gmsh.model.mesh.field.setNumber(3, "InField", 2)
    gmsh.model.mesh.field.setNumbers(3, "VolumesList", [vol_solute])
    gmsh.model.mesh.field.setAsBackgroundMesh(3)

    gmsh.model.mesh.field.add("Min", 4)
    gmsh.model.mesh.field.setNumbers(4, "FieldsList", [2, 3])

    gmsh.model.mesh.field.setAsBackgroundMesh(4)
    gmsh.model.mesh.generate(3)

    target_output = os.path.join(mesh_dir, output_name)
    gmsh.write(target_output + ".msh")
    gmsh.finalize()

    return


def eval_inside_fem(function, function_space, points):

    mesh = function_space.mesh
    u = dolfinx.fem.Function(function_space)
    u.x.array[:] = np.ascontiguousarray(function.ufl_operands[0].x.array[:])
    C1 = function.ufl_operands[1].value()
    points = np.asarray(points, dtype=mesh.geometry.x.dtype)
    points = points.T

    tdim = mesh.topology.dim
    bb_tree = dolfinx.geometry.bb_tree(mesh, tdim)
    cell_candidates = dolfinx.geometry.compute_collisions_points(bb_tree, points)
    colliding_cells = dolfinx.geometry.compute_colliding_cells(
        mesh, cell_candidates, points
    )

    results = []

    for i, pt in enumerate(points):
        cell_index = colliding_cells.links(i)
        if len(cell_index) > 0:
            target_cell = cell_index[0]
            val = u.eval(pt, target_cell) / C1
            results.append(val)
        else:
            results.append(np.nan)

    return np.array(results)


def contains_kdtree(mesh, points, element_diameter, k=4):
    """
    Alternative to method 'contains' of Trimesh.
    Uses a KDTree to identify the nearest neighbors and their distances.
    Points that are very close to the mesh are compared with all vertices
    of the surface mesh and checked with a signed distance approach.

    Args:
        mesh (trimesh.base.Trimesh): Surface mesh. Shape: (m, d), where 'm' is the number of vertices of the mesh and 'd' the dimension.
        points (numpy.ndarray): Voxelized mesh. Shape: (n, d), where 'm' is the number of points of the voxelized mesh and 'd' the dimension.
        element_diameter (float): Element diameter of the surface mesh.
        k (int, optional): Number of nearest neighbors to check. Defaults to 4.

    Returns:
        numpy.ndarray: Mask of shape (n, ). True if the corresponding point is inside the surface mesh.
    """
    k = 4  # Number of nearest neighbors to check
    m, d = mesh.vertices.shape  # vertices shape: m x 3
    n, _ = points.shape  # points shape: n x 3
    # print(f"m: {m}, n: {n}, d: {d}, k: {k}")

    # Run KDTree to find k-nearest neighbors with their distances:
    tree = KDTree(mesh.vertices)
    distances, indices = tree.query(points, k=k)  # get nearest k points

    # Calculate dot products with the normal of each vertex of the surface
    dot_products = np.einsum(
        "knd,nkd->nk",
        points - mesh.vertices[indices.T],
        mesh.vertex_normals[indices],
    )  # Dot products with vertex normals (inside or outside the mesh?)

    # Classify points based on their dot products (all neighbors must agree):
    classification = np.zeros(n, dtype=np.int8) + 2  # Array initiated with 2
    classification[(dot_products > 0).all(axis=1)] = 0  # Outside the surface mesh
    classification[(dot_products < 0).all(axis=1)] = 1  # Inside the surface mesh

    # Identify points that could be problematic:
    tol = 1e-15
    mask_tocheck = (distances <= element_diameter + tol).any(
        axis=1
    )  # Points that are very close to the surface mesh
    mask_tocheck[classification == 2] = True  # Points on which the neighbors disagreed
    # print("Problematic points:", mask_tocheck.sum())

    # Check problematic points: (This part can still be memory heavy with very big examples)

    if mask_tocheck.sum() > 0:
        GB_estimate, GB_limit = (
            3.5 * (mask_tocheck.sum()) * m * (10**-8),
            15,
        )  # Subdivide the list by memory size.
        subdiv = 1 + int(GB_estimate / GB_limit)
        # print("Calculating signed_distances...")

        q = trimesh.proximity.ProximityQuery(mesh)
        sub_point_mask_tocheck = np.array_split(points[mask_tocheck, :], subdiv)
        signed_distances = q.signed_distance(sub_point_mask_tocheck[0])
        for j in range(len(sub_point_mask_tocheck) - 1):  # Subsection subdiv>1
            sub_j_signed_distances = q.signed_distance(sub_point_mask_tocheck[j + 1])
            signed_distances = np.concatenate(
                (signed_distances, sub_j_signed_distances)
            )

        # https://trimesh.org/trimesh.proximity.html#trimesh.proximity.ProximityQuery.signed_distance
        # print("Signed_distances calculated")
        # 0: outside, 1: inside, 2: signed_distance = 0
        classification[mask_tocheck] = numba_classify(signed_distances)

    # Verify there are no problems and return:
    # assert (classification != 2).all(), "Some classification values are still 2"
    return classification.astype(bool)


def numba_classify(signed_distances):
    """This function simply iterates through a list of distances in parallel and labels them. Saves a little bit of memory."""
    label = np.zeros_like(signed_distances, dtype=np.uint8)
    for i in prange(label.shape[0]):
        if signed_distances[i] > 0:
            label[i] = 1
        elif signed_distances[i] < 0:
            label[i] = 0
        else:
            label[i] = 2
    return label
