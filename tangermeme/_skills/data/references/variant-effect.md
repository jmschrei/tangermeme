# Variant effects (tangermeme.variant_effect)

All three apply `func` (default `predict`) before and after the edit and
return `PerturbationResult(y_before, y_after)`; the distance is yours to
compute. A multi-output model gives lists. Positions are indices into the
window `X`, not genome coordinates; alphabet indices follow `alphabet`
(A 0, C 1, G 2, T 3).

| function | rows | `X` length | note |
|---|---|---|---|
| `substitution_effect(model, X, subs)` | `(example_idx, position, new_char_idx)` | model length | rows on one example are applied together, one score; duplicate `(example, position)` raises `ValueError` |
| `deletion_effect(model, X, dels, left=False)` | `(example_idx, position)` | model length + max deletions per example | every sequence is trimmed to the same post-deletion length; `y_before` is on the trimmed slice, `X[:, :, :model_length]` for `left=False` |
| `insertion_effect(model, X, ins, left=False)` | `(example_idx, position, char_idx)` | model length | result trimmed back; a string `S` is the rows `(k, p, S[-1])`, ..., `(k, p, S[0])`: rows at one position go in reversed, adjacent positions interleave |

Independent scores need one example copy per variant: `X[0:1].repeat(n, 1, 1)`
with row `i` on copy `i`. Slicing `X[k:k+1]` means re-basing `example_idx` to 0.
`deletion_effect` only raises when deletions consume the whole sequence; a
model-length `X` fails in the model, or silently scores a shorter window on a
length-flexible model. The edited sequences are not returned; `func=lambda model, X, args=None, **kw: X`
returns them as `y_after`.

## From a VCF

```python
X_ref, X_alt, variants = extract_variants("variants.vcf.gz", "genome.fa", in_window=2114)   # tangermeme.io
y_ref, y_alt = predict(model, X_ref), predict(model, X_alt)
```

- One row per alternate allele, each scored on its own: SNVs, MNVs, insertions,
  deletions, replacements. `X_ref` and `X_alt` go to any `func`; the
  `*_effect` functions are not needed. A DataFrame with `CHROM`, `POS`
  (1-based), `REF`, `ALT` works in place of the path.
- `variants` is the kept rows, multi-allelic ones split, with the input's
  index: use it, not the input, to label scores.
- Dropped with one `TangermemeWarning` that counts each reason: symbolic, `*`
  or `.` ALTs, a chromosome not in the genome (`22` against `chr22` drops
  everything), a window off the chromosome, an allele longer than half the
  window, REF not matching the genome. Read it: many mismatches mean the
  wrong genome build. Nothing kept gives shape `(0, 4, in_window)`.
- The first REF base is at `in_window // 2`, and the right flank absorbs the
  length change. **For an indel, `y_alt - y_ref` on a profile or an
  attribution compares different positions to the right of the variant.** Align first:

```python
y_alt = align_alleles(y_alt, variants)   # tangermeme.variant_effect; (n, ..., length), one tensor
delta = y_alt - y_ref                    # NaN at deleted bases and past the end: use torch.nansum
```

  `start=` is the output column of the first REF base, `length // 2` by
  default, right when the output is centered in the input. One output per base
  only, not binned outputs; counts need no alignment.

Scores vary at the 1e-6 level with batch composition on the CPU; that is
float noise, not dependence.
