from scipy.stats import ks_2samp
import numpy as np
from model import split

reference, current = split()[:2]
current[:, 0] += 5
for name, data in [("reference", reference), ("simulation", current)]:
    np.savetxt(name + ".csv", data, delimiter=",")
stat, p = ks_2samp(reference[:, 0], current[:, 0])
with open("rapport.md", "w") as report:
    print("# Rayon moyen — test de Kolmogorov-Smirnov", file=report)
    print("|Référence|Simulation|D|p|Alerte|\n|---|---|---|---|---|", file=report)
    print(f"|{reference[:,0].mean():.3f}|{current[:,0].mean():.3f}|{stat:.4f}|{p:.4g}|{p < .05}|", file=report)
assert p < .05
