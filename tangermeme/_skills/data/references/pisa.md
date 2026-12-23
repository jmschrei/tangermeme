# Per-position attribution (tangermeme.pisa)

PISA attributes every output position of a profile to every input position,
with the same hooks and rules as `deep_lift_shap`.

```python
pisa(model, X, args=None, batch_size=32, references=dinucleotide_shuffle,
	n_shuffles=20, return_references=False, hypothetical=False,
	warning_threshold=0.001, additional_nonlinear_ops=None,
	print_convergence_deltas=False, raw_outputs=False, device=None,
	random_state=None, verbose=False)
# -> (batch, n_outputs, len(alphabet), length)
```

- The model must return `(batch, n_outputs)`, one value per output position
  for one task, so a profile head `(batch, n_tasks, length)` is wrapped to
  `(batch, length)` first; every entry of axis 1 is explained, there is no
  `target=`. Any other trailing axis raises `ValueError`.
- `X`, `references` and `args` are cast to the dtype of the model's
  parameters one example at a time, so `X` can be int8.
- No `only_warn`; unknown characters are rejected.
- A forward pass holds `2 x min(batch_size, n_outputs)` rows, so GPU memory is
  at most about that of `deep_lift_shap` at the same `batch_size`; lower
  `batch_size` on OOM. The result is `n_outputs` times larger.
- `random_state=r` draws each example's references as
  `dinucleotide_shuffle(X[i:i+1], n=n_shuffles, random_state=r)`, which are not
  those `deep_lift_shap` draws; pass both the same `references=` tensor to
  compare them.
- Rules, convergence deltas and `additional_nonlinear_ops`
  behave as in `references/deep_lift_shap.md` and
  `references/deep_lift_shap-unhooked-ops.md`; `integrated_gradients_op`
  works here too.
