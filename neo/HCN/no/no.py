import numpy as np
import h5py
from pyblock2.driver.core import DMRGDriver, SymmetryTypes, MPOAlgorithmTypes
from time import time

# const
bond_dims = [250] * 4 + [500] * 4
noises = [1e-4] * 4 + [1e-5] * 4 + [0]
thrds = [1e-10] * 8

# load integral
filename = "neo_sz.h5"

with h5py.File(filename, "r") as f:
    try:
        ncas_e = f["ncas_e"][()]
        ncas_p = f["ncas_p"][()]
        n_elec = f["n_elec"][()]
        n_proton = f["n_proton"][()]
        spin = f["spin"][()]
        ecore = f["ecore"][()]

        h1e = f["h1e"][...]
        h1p = f["h1p"][...]
        g2ee = f["g2ee"][...]
        g2pp = f["g2pp"][...]
        g2ep = f["g2ep"][...]
    except KeyError as e:
        print(f"Error: Missing expected dataset in HDF5 file: {e}")
        raise

driver = DMRGDriver(
    scratch="/nvme/Yxwxwx/HCN_EXCITED_no",
    symm_type=SymmetryTypes.SAny,
    n_threads=8,
    stack_mem=200 << 30,
)

start = time()  # Start MPO construction
# quantum number wrapper (U1 / n_elec, U1 / 2*Sz, U1 / n_proton)
driver.set_symmetry_groups("U1Fermi", "U1", "U1Fermi")
Q = driver.bw.SX
L = ncas_e + ncas_p

# [Part A] Set states and matrix representation of operators in local Hilbert space
site_basis, site_ops = [], []

for k in range(L):
    if k < ncas_e:
        basis = [
            (Q(0, 0, 0), 1),  # 0: |vac>
            (Q(1, 1, 0), 1),  # 1: |alpha>
            (Q(1, -1, 0), 1),  # 2: |beta>
            (Q(2, 0, 0), 1),  # 3: |alpha beta>
        ]
        ops = {
            "": np.eye(4),
            "c": np.array(
                [[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]]
            ),  # alpha+
            "d": np.array(
                [[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
            ),  # alpha
            "C": np.array(
                [[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, -1, 0, 0]]
            ),  # beta+
            "D": np.array(
                [[0, 0, 1, 0], [0, 0, 0, -1], [0, 0, 0, 0], [0, 0, 0, 0]]
            ),  # beta
        }
    else:
        basis = [
            (Q(0, 0, 0), 1),  # 0: |vac>
            (Q(0, 0, 1), 1),  # 1: |proton>
        ]
        ops = {
            "": np.eye(2),
            "E": np.array([[0, 0], [1, 0]]),  # proton+
            "F": np.array([[0, 1], [0, 0]]),  # proton
        }

    site_basis.append(basis)
    site_ops.append(ops)

# [Part B] Set Hamiltonian terms in NEO model
driver.initialize_system(
    n_sites=L, vacuum=Q(0, 0, 0), target=Q(n_elec, spin, n_proton), hamil_init=False
)
driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)
b = driver.expr_builder()

h1e[np.abs(h1e) < 1e-10] = 0.0
h1p[np.abs(h1p) < 1e-10] = 0.0
g2ee[np.abs(g2ee) < 1e-10] = 0.0
g2pp[np.abs(g2pp) < 1e-10] = 0.0
g2ep[np.abs(g2ep) < 1e-10] = 0.0

# 1. electron-electron interaction
for i in range(ncas_e):
    for j in range(ncas_e):
        b.add_term("cd", [i, j], h1e[i, j])
        b.add_term("CD", [i, j], h1e[i, j])

for i in range(ncas_e):
    for j in range(ncas_e):
        for k in range(ncas_e):
            for l in range(ncas_e):
                coef = 0.5 * g2ee[i, j, k, l]
                b.add_term("ccdd", [i, k, l, j], coef)  # alpha-alpha
                b.add_term("CCDD", [i, k, l, j], coef)  # beta-beta
                b.add_term("cCDd", [i, k, l, j], coef)  # alpha-beta
                b.add_term("CcdD", [i, k, l, j], coef)  # beta-alpha

print("END set electron-electron interaction")
# 2. proton-proton interaction
for p in range(ncas_p):
    for q in range(ncas_p):
        idx = [p + ncas_e, q + ncas_e]
        b.add_term("EF", idx, h1p[p, q])

for p in range(ncas_p):
    for q in range(ncas_p):
        for r in range(ncas_p):
            for s in range(ncas_p):
                coef = 0.5 * g2pp[p, q, r, s]
                idx = [p + ncas_e, r + ncas_e, s + ncas_e, q + ncas_e]
                b.add_term("EEFF", idx, coef)
print("END set proton-proton interaction")
# 3. electron-proton interaction
for i in range(ncas_e):
    for j in range(ncas_e):
        for p in range(ncas_p):
            for q in range(ncas_p):
                coef = -1.0 * g2ep[i, j, p, q]
                idx = [i, j, p + ncas_e, q + ncas_e]
                b.add_term("cdEF", idx, coef)  # alpha
                b.add_term("CDEF", idx, coef)  # beta
print("END set electron-proton interaction")
b.add_const(ecore)

# [Part C] Perform DMRG
mpo = driver.get_mpo(
    b.finalize(adjust_order=True, fermionic_ops="cdCDEF"),
    algo_type=MPOAlgorithmTypes.FastBipartite,
    iprint=1,
)

end = time()  # End MPO construction
print(f"MPO construction time: {end - start:.2f} seconds")

start = time()  # Start DMRG sweeps
mps = driver.get_random_mps(tag="KET", bond_dim=250, nroots=1)
energy = driver.dmrg(
    mpo,
    mps,
    tol=1e-6,
    n_sweeps=40,
    bond_dims=bond_dims,
    noises=noises,
    thrds=thrds,
    iprint=2,
)
print("DMRG energy =\n", energy)
end = time()  # End DMRG sweeps
print(f"DMRG sweeps time: {end - start:.2f} seconds")


# [Part D] Natural orbitals and integrals in natural orbital basis
def measure_obs(term, sites):
    b_obs = driver.expr_builder()
    b_obs.add_term(term, sites, 1.0)
    finalized_expr = b_obs.finalize(adjust_order=True, fermionic_ops="cdCDEF")
    mpo_obs = driver.get_mpo(finalized_expr, iprint=0)
    return driver.expectation(mps, mpo_obs, mps)


# 1-RDM for spatial orbitals
rdm_e = np.zeros((ncas_e, ncas_e), dtype=np.complex128)
rdm_p = np.zeros((ncas_p, ncas_p), dtype=np.complex128)

for i in range(L):
    for j in range(i, L):
        is_e_i = i < ncas_e
        is_e_j = j < ncas_e

        if is_e_i and is_e_j:
            val = measure_obs("cd", [i, j]) + measure_obs("CD", [i, j])
            rdm_e[i, j] = val
            rdm_e[j, i] = np.conj(val)

        elif (not is_e_i) and (not is_e_j):
            ip = i - ncas_e
            jp = j - ncas_e
            val = measure_obs("EF", [i, j])
            rdm_p[ip, jp] = val
            rdm_p[jp, ip] = np.conj(val)

# hermitize
rdm_e = 0.5 * (rdm_e + rdm_e.conj().T)
rdm_p = 0.5 * (rdm_p + rdm_p.conj().T)

# diagonalize
evals_e, evecs_e = np.linalg.eigh(rdm_e)
evals_p, evecs_p = np.linalg.eigh(rdm_p)

idx_e = np.argsort(evals_e)[::-1]
idx_p = np.argsort(evals_p)[::-1]

occ_e = np.real(evals_e[idx_e])
occ_p = np.real(evals_p[idx_p])

C_e = np.real_if_close(evecs_e[:, idx_e])
C_p = np.real_if_close(evecs_p[:, idx_p])

# prune
threshold = 1e-12
keep_idx_e = occ_e > threshold
keep_idx_p = occ_p > threshold

C_e_trunc = C_e[:, keep_idx_e]
C_p_trunc = C_p[:, keep_idx_p]

new_ncas_e = C_e_trunc.shape[1]
new_ncas_p = C_p_trunc.shape[1]

print(f"Electron orbitals truncated: {ncas_e} -> {new_ncas_e}")
print(f"Proton orbitals truncated: {ncas_p} -> {new_ncas_p}")

# 2.3 transform integrals to natural orbital basis
# 2.3.1 1-body integral
# C^T * H * C
h1e_no = C_e_trunc.T @ h1e @ C_e_trunc
h1p_no = C_p_trunc.T @ h1p @ C_p_trunc

# 2.3.2 electron-electron
print("Transforming 2-electron integrals...")
g2ee_no = np.einsum(
    "ia, jb, kc, ld, ijkl -> abcd",
    C_e_trunc,
    C_e_trunc,
    C_e_trunc,
    C_e_trunc,
    g2ee,
    optimize=True,
)
print("Transforming 2-proton integrals...")
g2pp_no = np.einsum(
    "pa, qb, rc, sd, pqrs -> abcd",
    C_p_trunc,
    C_p_trunc,
    C_p_trunc,
    C_p_trunc,
    g2pp,
    optimize=True,
)
print("Transforming electron-proton integrals...")
g2ep_no = np.einsum(
    "ia, jb, pc, qd, ijpq -> abcd",
    C_e_trunc,
    C_e_trunc,
    C_p_trunc,
    C_p_trunc,
    g2ep,
    optimize=True,
)
# 2.3.3 save hdf5 file
with h5py.File("neo_sz_no_truncated.h5", "w") as f:
    f.create_dataset("ncas_e", data=new_ncas_e)
    f.create_dataset("ncas_p", data=new_ncas_p)
    f.create_dataset("n_elec", data=n_elec)
    f.create_dataset("n_proton", data=n_proton)
    f.create_dataset("spin", data=spin)
    f.create_dataset("ecore", data=ecore)
    f.create_dataset("h1e", data=h1e_no)
    f.create_dataset("h1p", data=h1p_no)
    f.create_dataset("g2ee", data=g2ee_no)
    f.create_dataset("g2pp", data=g2pp_no)
    f.create_dataset("g2ep", data=g2ep_no)
print("Truncated natural orbital integrals saved successfully.")
