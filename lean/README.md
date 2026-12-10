# Lean 4 check of the supplementary proofs

A Lake project, library `LiepProofs`, built against Mathlib `v4.36.0-rc2` with the toolchain in `lean-toolchain`. It
has one declaration per labeled statement, named after the TeX label (`A_fixed_points`, `A_contour`, …), in namespace
`Liep`. A tag line `-- [n] label` above each declaration gives its status:

| n | Status |
|---|---|
| 1 | Proved as written. |
| 2 | Proved with a hypothesis made explicit, or on the Taylor or Fourier model that the text expands to. |
| 3 | Not formalized: the statement and the reason are recorded in `NotFormalised.lean`. |

The cited dynamical-systems results enter as stated hypotheses and are not proved here: LaSalle, Łojasiewicz, the
implicit function theorem and Tikhonov.

| File | Contents |
|---|---|
| `LiepProofs/Settle.lean`, `Projection.lean`, `Probe.lean`, `EP.lean`, `Lojasiewicz.lean` | Supplementary Proof A (arm `A` in the tables) |
| `LiepProofs/Transfer.lean` | Arm `B`: the transfer bounds from backprop-trained to EP-trained networks. They belonged to a supplementary note of an earlier draft, which the revised paper dropped when its recovery experiments moved to an EP-trained start. Kept because it builds and is cross-referenced. |
| `LiepProofs/NotFormalised.lean` | The statements left unformalized, with reasons. |
| `CROSSREF.md` | Every labeled statement, in document order, against the Lean declaration or hypothesis that carries it. |
| `results/theorems.csv` | One row per statement: label, Lean name, file, status code. |
| `results/summary.csv` | Build status (errors, declarations using `sorry`) and the counts per status. |
| `results/labels.csv` | The label inventory. |

## Build

Install [elan](https://github.com/leanprover/elan), then:

```bash
cd lean
lake exe cache get     # prebuilt Mathlib for this toolchain (a few GB); otherwise lake builds Mathlib (hours)
lake build             # LiepProofs: expect 0 errors and no declaration using `sorry`, as in results/summary.csv
```

`make lean` from the repository root does the same.
