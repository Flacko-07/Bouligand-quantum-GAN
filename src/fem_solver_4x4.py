import numpy as np
from scipy.sparse import coo_matrix, linalg

def hex_stiffness(xcoords, ycoords, zcoords, E=1.0, nu=0.3):
    """8-node hexahedron element stiffness (full integration)."""
    lam = E * nu / ((1+nu)*(1-2*nu))
    mu = E / (2*(1+nu))
    D = np.array([
        [lam+2*mu, lam, lam, 0, 0, 0],
        [lam, lam+2*mu, lam, 0, 0, 0],
        [lam, lam, lam+2*mu, 0, 0, 0],
        [0, 0, 0, mu, 0, 0],
        [0, 0, 0, 0, mu, 0],
        [0, 0, 0, 0, 0, mu]
    ])
    gp = [-1/np.sqrt(3), 1/np.sqrt(3)]
    K = np.zeros((24,24))
    for xi in gp:
        for eta in gp:
            for zeta in gp:
                dN = np.array([
                    [-(1-eta)*(1-zeta), (1-eta)*(1-zeta), (1+eta)*(1-zeta), -(1+eta)*(1-zeta),
                     -(1-eta)*(1+zeta), (1-eta)*(1+zeta), (1+eta)*(1+zeta), -(1+eta)*(1+zeta)],
                    [-(1-xi)*(1-zeta), -(1+xi)*(1-zeta), (1+xi)*(1-zeta), (1-xi)*(1-zeta),
                     -(1-xi)*(1+zeta), -(1+xi)*(1+zeta), (1+xi)*(1+zeta), (1-xi)*(1+zeta)],
                    [-(1-xi)*(1-eta), -(1+xi)*(1-eta), -(1+xi)*(1+eta), -(1-xi)*(1+eta),
                     (1-xi)*(1-eta), (1+xi)*(1-eta), (1+xi)*(1+eta), (1-xi)*(1+eta)]
                ]) / 8.0
                J = np.zeros((3,3))
                for i in range(8):
                    J += np.outer(dN[:,i], [xcoords[i], ycoords[i], zcoords[i]])
                detJ = np.linalg.det(J)
                invJ = np.linalg.inv(J)
                B = np.zeros((6,24))
                for i in range(8):
                    dN_dx, dN_dy, dN_dz = invJ @ dN[:,i]
                    idx = i*3
                    B[0, idx] = dN_dx
                    B[1, idx+1] = dN_dy
                    B[2, idx+2] = dN_dz
                    B[3, idx] = dN_dy; B[3, idx+1] = dN_dx
                    B[4, idx+1] = dN_dz; B[4, idx+2] = dN_dy
                    B[5, idx] = dN_dz; B[5, idx+2] = dN_dx
                K += (B.T @ D @ B) * detJ
    return K

def _assemble_and_solve(bits, grid_size, n_layers, young_mod, poisson, prescribed):
    """Generic assembly for any displacement BCs. Returns strain energy."""
    n_planes = n_layers + 1
    nodes_per_plane = (grid_size+1)**2
    n_nodes = nodes_per_plane * n_planes
    n_dof = n_nodes * 3

    rows, cols, data = [], [], []
    active = []
    for l in range(n_layers):
        for j in range(grid_size):
            for i in range(grid_size):
                idx = l*grid_size*grid_size + j*grid_size + i
                if bits[idx] == 1:
                    active.append((l, i, j))
    if not active:
        return 0.0

    for (l, i, j) in active:
        n0 = l*nodes_per_plane + j*(grid_size+1) + i
        n1 = n0 + 1
        n2 = l*nodes_per_plane + (j+1)*(grid_size+1) + i
        n3 = n2 + 1
        n4 = (l+1)*nodes_per_plane + j*(grid_size+1) + i
        n5 = n4 + 1
        n6 = (l+1)*nodes_per_plane + (j+1)*(grid_size+1) + i
        n7 = n6 + 1
        elem_nodes = np.array([n0, n1, n3, n2, n4, n5, n7, n6])
        x = [i, i+1, i+1, i, i, i+1, i+1, i]
        y = [j, j, j+1, j+1, j, j, j+1, j+1]
        z = [l, l, l, l, l+1, l+1, l+1, l+1]
        K_elem = hex_stiffness(x, y, z, young_mod, poisson)
        for a in range(8):
            for b in range(8):
                for dof_a in range(3):
                    for dof_b in range(3):
                        global_a = elem_nodes[a]*3 + dof_a
                        global_b = elem_nodes[b]*3 + dof_b
                        val = K_elem[a*3+dof_a, b*3+dof_b]
                        rows.append(global_a)
                        cols.append(global_b)
                        data.append(val)

    K_global = coo_matrix((data, (rows, cols)), shape=(n_dof, n_dof)).tocsr()

    fixed_dofs = []
    for node in range(nodes_per_plane):   # bottom plane fixed
        fixed_dofs.extend([node*3, node*3+1, node*3+2])

    all_dofs = np.arange(n_dof)
    free = np.setdiff1d(all_dofs, fixed_dofs)
    free = np.setdiff1d(free, list(prescribed.keys()))

    F = np.zeros(n_dof)
    for dof, val in prescribed.items():
        col_dense = K_global[:, dof].toarray().flatten()
        F -= col_dense * val
    F = F[free]

    K_free = K_global[free][:, free] + 1e-9 * np.eye(len(free))
    u_free = linalg.spsolve(K_free, F)

    u = np.zeros(n_dof)
    u[free] = u_free
    for dof, val in prescribed.items():
        u[dof] = val

    return 0.5 * u @ (K_global @ u)

def compute_strain_energy_compression(bits, grid_size=4, n_layers=3, young_mod=1.0, poisson=0.3):
    """Uniform compression on top face, uz = -0.1."""
    n_planes = n_layers + 1
    nodes_per_plane = (grid_size+1)**2
    prescribed = {}
    for j in range(grid_size+1):
        for i in range(grid_size+1):
            node_id = (n_planes-1)*nodes_per_plane + j*(grid_size+1) + i
            dof_z = node_id*3 + 2
            prescribed[dof_z] = -0.1
    return _assemble_and_solve(bits, grid_size, n_layers, young_mod, poisson, prescribed)

def compute_strain_energy_shear(bits, grid_size=4, n_layers=3, young_mod=1.0, poisson=0.3):
    """Shear on top face, ux = 0.05."""
    n_planes = n_layers + 1
    nodes_per_plane = (grid_size+1)**2
    prescribed = {}
    for j in range(grid_size+1):
        for i in range(grid_size+1):
            node_id = (n_planes-1)*nodes_per_plane + j*(grid_size+1) + i
            dof_x = node_id*3
            prescribed[dof_x] = 0.05
    return _assemble_and_solve(bits, grid_size, n_layers, young_mod, poisson, prescribed)

def combined_strain_energy(bits, weights=[1.0, 0.5, 0.0]):
    """
    Weighted sum of compression, shear, and torsion energies.
    Torsion weight currently 0 (can be added later).
    """
    e_comp = compute_strain_energy_compression(bits)
    e_shear = compute_strain_energy_shear(bits)
    return weights[0]*e_comp + weights[1]*e_shear