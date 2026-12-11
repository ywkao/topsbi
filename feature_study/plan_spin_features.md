# Spin observables and lepton charge: plan

Written 2026-12-07 from the reco feature study (`feature_study/sensitivity.py`, results in
`/eos/user/y/ykao/www/topsbi/reco/feature_sensitivity_Run2_v6b/`). Feature code: ttbareft-v2
`python/ttbar_features.py`, `python/ttbar_reco.py`, `bin/SkimProcessor_Tensors.py`.

## Finding

- The helicity basis is already in the features (`cos_lep_k/r/n`, `cos_had_k/r/n`, `c_hel`, `c_han`), but every one has
  a marginal gain of 1.00-1.01 for all 16 WCs.
- The axes are right: k is the top (not t_lep) direction in the ttbar ZMF, assigned with `lep_charge`.
- Not right for CP studies: the analyzer of the tbar side uses the same +k, +r, +n axes as the top side, and nothing
  is multiplied by the lepton charge. The charge is not stored anywhere in train.p (`ids` = [region, mtt, sample]), so
  neither this study nor the network can separate l+ from l- events.
- Hadronic analyzer: the softer W jet in the hadronic-top rest frame (`ttbar_reco.py:103-109`), not the b jet.
  Analyzing power ~0.5-0.6 at parton level with the right jets, less after reco mis-assignment.

Expected effect of mixing the charges (own derivation with Bernreuther's convention, tbar axes = -axes, CP-even
<=> B1 = B2; **sign not yet checked**):

| quantity | l+ events measure | l- events measure | mixed sample keeps | mixed sample cancels |
|---|---|---|---|---|
| `cos_lep_i`, `cos_had_i` | +B1_i | -B2_i | (B1 - B2)/2, CP-odd | B1 + B2, CP-even polarization (chiral four-quark operators) |
| `cos_lep_i * cos_had_j` | C_ij | C_ji (lep/had swap t and tbar) | (C_ij + C_ji)/2 | C_ij - C_ji, CP-odd (ctGIm) |
| `c_hel`, `c_han` | symmetric, unaffected | | | |

## Step 1: gen-level check (no re-skim)

In ttbar_ml (`calc_top_features`, same definitions, truth t / tbar / l / d and charges available):

1. Signs: slopes of `cos_lep_k/r/n` for l+ and l- separately, at SM and at ctGIm != 0 and a chiral four-quark
   point (e.g. cQu1, ctu8). Confirms or corrects the table above.
2. Payoff: run `sensitivity.py` on the same gen sample with three versions of the spin features:
   current (charge-mixed), charge-signed single cosines, and the CP-odd antisymmetric products (step 3).
   If ctGIm and the chiral operators stay at gain ~1.05, do not re-skim for this.

## Step 2: ttbareft skim, one new column `lep_charge`

- `reco["lep_charge"]` exists already (`SkimProcessor_Tensors.py:257`); write it into the feature tensor.
- Append as col 74; `year_loc` stays 73, so the current feature yamls keep working.
- Do not change the definitions in `ttbar_features.py`: with the charge stored, both conventions are one
  multiplication away, and old and new samples stay comparable.
- Bundle with the next Run 2 re-skim (e.g. the systematics plan, `plan_for_systematics.md`); do not re-skim for this
  column alone.

## Step 3: topsbi, derived features downstream

With q = lep_charge:

| feature | definition | probes |
|---|---|---|
| `q*cos_lep_i`, `q*cos_had_i` | charge-signed cosines | CP-even polarizations (chiral four-quark operators) |
| CP-odd correlations, (i, j) = (r, n), (n, k), (k, r) | `q*(cos_lep_i*cos_had_j - cos_lep_j*cos_had_i)` | CP-odd spin correlation (ctGIm) |
| symmetric off-diagonal, same (i, j) | `cos_lep_i*cos_had_j + cos_lep_j*cos_had_i` | CP-even off-diagonal C_ij |

- Compute them on the fly in `sensitivity.py` first; add to the network inputs only the ones with gain.
- A network can in principle build products itself, but round1 networks learn little, so explicit inputs are safer.

## Not now

- Optimal hadronic analyzer (both W jets weighted by the probability of being down-type, analyzing power ~0.64 vs
  ~0.5): small gain; revisit after the charge question is settled.
- Switching to the Bernreuther axes (tbar side = -axes): with `lep_charge` stored, it is a downstream conversion;
  changing the skim definition only makes old and new samples inconsistent.
