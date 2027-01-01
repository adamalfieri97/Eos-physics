# Data sources

| File (`src/Eos/MatData/`) | Source | Terms |
|---|---|---|
| `Optical Constants/GaAs_Papatryfonos.txt`, `AlGaAs_Papatryfonos-*.txt` | K. Papatryfonos et al., *AIP Adv.* **11**, 025327 (2021), [doi:10.1063/5.0039631](https://doi.org/10.1063/5.0039631), via refractiveindex.info | CC0 1.0 (notice in each file) |
| `Optical Constants/Aspnes_InAs.txt` | D. E. Aspnes and A. A. Studna, *Phys. Rev. B* **27**, 985 (1983), [doi:10.1103/PhysRevB.27.985](https://doi.org/10.1103/PhysRevB.27.985), via refractiveindex.info | CC0 1.0 (notice in the file) |
| `Misc/ASTMG173.csv` | ASTM G173-03 reference solar spectra | |

To add a material, put a `.csv` (comma-separated) or `.txt` (tab-separated) file with the columns
wavelength, n, k in `Optical Constants/`, or a refractiveindex.info "tabulated nk" YAML file, and
give it a name in `MatDict.json`. A constant, an array or a function can also be used directly as
the `nk` of a layer.
