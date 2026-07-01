from pyscf import gto, scf, fci
import json

bond_lengths = [
    1.4,
    1.4163265306122448,
    1.4326530612244897,
    1.4489795918367345,
    1.4653061224489796,
    1.4816326530612245,
    1.4979591836734694,
    1.5142857142857142,
    1.530612244897959,
    1.546938775510204,
    1.5632653061224488,
    1.5795918367346937,
    1.5959183673469388,
    1.6122448979591837,
    1.6285714285714286,
    1.6448979591836734,
    1.6612244897959183,
    1.6775510204081634,
    1.693877551020408,
    1.7102040816326531,
    1.726530612244898,
    1.7428571428571429,
    1.7591836734693878,
    1.7755102040816326,
    1.7918367346938777,
    1.8081632653061224,
    1.8244897959183675,
    1.8408163265306123,
    1.8571428571428572,
    1.873469387755102,
    1.889795918367347,
    1.906122448979592,
    1.9224489795918367,
    1.9387755102040818,
    1.9551020408163267,
    1.9714285714285715,
    1.9877551020408164,
    2.0040816326530613,
    2.0204081632653064,
    2.036734693877551,
    2.053061224489796,
    2.069387755102041,
    2.085714285714286,
    2.1020408163265305,
    2.1183673469387756,
    2.1346938775510207,
    2.1510204081632653,
    2.1673469387755104,
    2.183673469387755,
    2.2,
]

total_energies = []
for bond in bond_lengths:
    mol = gto.Mole()
    mol.atom = f"""
    Li
    H 1 {bond}
    """
    mol.symmetry = "c1"
    mol.basis = "6-311g"
    mol.build()

    mf = scf.RHF(mol).run()
    fs = fci.FCI(mf)
    fs.nroots = 5
    e, c = fs.kernel()

    total_energies.append(e.tolist())
    print(f"Finished bond = {bond:.4f}")


data_to_save = {"bond_lengths": bond_lengths, "fci_energies": total_energies}

output_filename = "lih_fci_data.json"
with open(output_filename, "w") as f:
    json.dump(data_to_save, f, indent=4)

print(f"\ndata saved to {output_filename}")
for i in range(len(total_energies)):
    print(f"bond length = {bond_lengths[i]}")
    print("FCI energies = \n", total_energies[i])
