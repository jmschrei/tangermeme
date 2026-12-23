# test_variant_effect.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import numpy
import torch
import pytest
import pandas
import pyfaidx


from numpy.testing import assert_raises
from numpy.testing import assert_array_almost_equal

from .toy_models import FlattenDense
from .toy_models import SumModel
from .toy_models import SmallDeepSEA

from tangermeme.utils import random_one_hot
from tangermeme.utils import PackedSequence
from tangermeme.predict import predict
from tangermeme.utils import one_hot_encode
from tangermeme.utils import characters

from tangermeme.variant_effect import substitution_effect
from tangermeme.variant_effect import deletion_effect
from tangermeme.variant_effect import insertion_effect
from tangermeme.variant_effect import align_alleles

from tangermeme.io import extract_variants

from tangermeme.deep_lift_shap import deep_lift_shap
from ._packed import check_packed
from ._packed import Spy


@pytest.fixture
def X():
	torch.manual_seed(0)
	return random_one_hot((3, 4, 100), random_state=0)


@pytest.fixture
def X_del():
	torch.manual_seed(0)
	return random_one_hot((3, 4, 103), random_state=0)


@pytest.fixture
def substitutions():
	return torch.tensor([
		[0, 4, 1],
		[0, 5, 2],
		[1, 2, 1],
		[1, 3, 1],
		[1, 8, 0]])


@pytest.fixture
def deletions():
	return torch.tensor([
		[0, 4],
		[0, 5],
		[1, 2],
		[1, 3],
		[1, 8]])


###


def test_substitution_effect(X, substitutions, device):
	model = SmallDeepSEA()
	y, y_var = substitution_effect(model, X, substitutions, device=device)

	assert y.shape == (3, 1)
	assert y_var.shape == (3, 1)

	assert_array_almost_equal(y, [[-0.0851], [-0.0855], [-0.0644]], 4)
	assert_array_almost_equal(y_var, [[-0.0835], [-0.0963], [-0.0644]], 4)


def test_substitution_effect_summodel(X, substitutions, device):
	model = SumModel()
	y, y_var = substitution_effect(model, X, substitutions, device=device)

	assert y.shape == (3, 4)
	assert y_var.shape == (3, 4)

	assert all(y.sum(dim=-1) == 100)
	assert all(y_var.sum(dim=-1) == 100)

	assert_array_almost_equal(y, [
		[25, 24, 19, 32],
        [26, 18, 29, 27],
        [28, 25, 21, 26]])
	assert_array_almost_equal(y_var, [
		[25, 25, 20, 30],
        [26, 20, 29, 25],
        [28, 25, 21, 26]])


###


def test_deletion_effect(X_del, deletions, device):
	model = SmallDeepSEA()
	y, y_var = deletion_effect(model, X_del, deletions, device=device)

	assert y.shape == (3, 1)
	assert y_var.shape == (3, 1)

	assert_array_almost_equal(y, [[-0.0851], [-0.0976], [-0.0940]], 4)
	assert_array_almost_equal(y_var, [[-0.0814], [-0.0852], [-0.0940]], 4)


def test_deletion_effect_summodel(X_del, substitutions, device):
	model = SumModel()
	y, y_var = deletion_effect(model, X_del, substitutions, device=device)

	assert y.shape == (3, 4)
	assert y_var.shape == (3, 4)

	assert all(y.sum(dim=-1) == 100)
	assert all(y_var.sum(dim=-1) == 100)

	assert_array_almost_equal(y, [
		[25, 24, 19, 32],
        [25, 18, 29, 28],
        [30, 25, 19, 26]])
	assert_array_almost_equal(y_var, [
		[25, 25, 20, 30],
        [23, 18, 30, 29],
        [30, 25, 19, 26]])

	assert_array_almost_equal(y, X_del[:, :, :100].sum(dim=-1))


def test_deletion_effect_rejects_X_too_short():
	# X must be longer than the most deletions in one example. This used to
	# crash in the model on an empty tensor.
	model = FlattenDense()
	X = random_one_hot((2, 4, 5)).type(torch.float32)
	deletions = torch.tensor([[0, 0], [0, 1], [0, 2], [0, 3], [0, 4]])

	with pytest.raises(ValueError, match="max deletions per example"):
		deletion_effect(model, X, deletions)


@pytest.mark.parametrize("effect_fn, length, n_columns", [
	(substitution_effect, 100, 3),
	(deletion_effect, 105, 2),
	(insertion_effect, 100, 3)
], ids=["substitution", "deletion", "insertion"])
def test_variant_effect_rejects_empty_X(effect_fn, length, n_columns):
	# substitution_effect routes through predict's empty-input check.
	model = FlattenDense()
	X = torch.zeros(0, 4, length, dtype=torch.float32)
	variants = torch.zeros(0, n_columns, dtype=torch.int64)
	with pytest.raises(ValueError, match="at least one example"):
		effect_fn(model, X, variants)


def _return_X(model, X, args=None, **kwargs):
	return X


@pytest.mark.parametrize("left", [False, True])
def test_deletion_effect_deletion_next_to_trimmed_flank(left):
	# Example 0 has one deletion and example 1 has two, so example 0 is
	# trimmed by one more position. Its deletion sits right next to that
	# trimmed position and must still be removed.
	x0 = "GCAAAAAAAAAA" if left else "AAAAAAAAAACG"
	X = torch.stack([one_hot_encode(x0), one_hot_encode("ACGTACGTACGT")])
	deletions = torch.tensor([[0, 1 if left else 10], [1, 2], [1, 3]])

	_, X_var = deletion_effect(None, X, deletions, left=left, func=_return_X)

	assert characters(X_var[0]) == "AAAAAAAAAA"
	assert characters(X_var[1]) == "ACACGTACGT"


def test_deletion_effect_deletion_at_trimmed_end():
	# The only deletion is at the last position, so nothing is trimmed and
	# that position must be removed rather than kept.
	X = one_hot_encode("AAAAAAAAAACG").unsqueeze(0)

	X_before, X_var = deletion_effect(None, X, torch.tensor([[0, 11]]),
		func=_return_X)
	assert characters(X_before[0]) == "AAAAAAAAAAC"
	assert characters(X_var[0]) == "AAAAAAAAAAC"

	X_before, X_var = deletion_effect(None, X, torch.tensor([[0, 0]]),
		left=True, func=_return_X)
	assert characters(X_before[0]) == "AAAAAAAAACG"
	assert characters(X_var[0]) == "AAAAAAAAACG"


def test_insertion_effect_multibase_rows_reversed():
	# Rows at one position are inserted in reverse of the order given, so
	# the string S goes in as the rows (k, p, S[-1]), ..., (k, p, S[0]).
	X = one_hot_encode("AAAAAAAAAA")[None].type(torch.float32)
	def identity(model, X, args=None, **kwargs):
		return X

	rows = torch.tensor([[0, 5, 2], [0, 5, 1], [0, 5, 0]])   # "ACG" reversed
	X_before, X_after = insertion_effect(SumModel(), X, rows, func=identity,
		left=False)
	assert characters(X_after[0]) == "AAAAAACGAA"

	X_before, X_after = insertion_effect(SumModel(), X, rows, func=identity,
		left=True)
	assert characters(X_after[0]) == "AAACGAAAAA"


def test_insertion_effect_rejects_positions_outside_X():
	# An insertion goes in front of the character at its position, so the
	# positions available are 0 through length - 1.
	X = one_hot_encode("AAAAACCCCC").unsqueeze(0)

	for position in -1, 10:
		with pytest.raises(ValueError, match="insertion position"):
			insertion_effect(None, X, torch.tensor([[0, position, 1]]),
				func=_return_X)


###


def test_substitution_effect_args(X, substitutions, device):
	# FlattenDense adds `alpha` to its output.
	torch.manual_seed(0)
	model = FlattenDense()
	alpha = torch.full((X.shape[0], 1), 2.0)

	y0, y0_var = substitution_effect(model, X, substitutions, device=device)
	y, y_var = substitution_effect(model, X, substitutions, args=(alpha,),
		device=device)

	assert_array_almost_equal(y - y0, torch.full_like(y, 2.0))
	assert_array_almost_equal(y_var - y0_var, torch.full_like(y_var, 2.0))


def test_deletion_effect_args(X_del, deletions, device):
	torch.manual_seed(0)
	model = FlattenDense()
	alpha = torch.full((X_del.shape[0], 1), 2.0)

	y0, y0_var = deletion_effect(model, X_del, deletions, device=device)
	y, y_var = deletion_effect(model, X_del, deletions, args=(alpha,),
		device=device)

	assert_array_almost_equal(y - y0, torch.full_like(y, 2.0))
	assert_array_almost_equal(y_var - y0_var, torch.full_like(y_var, 2.0))


def test_insertion_effect_args(X, substitutions, device):
	# Reuse `substitutions` as insertions (same (idx, pos, char) layout).
	torch.manual_seed(0)
	model = FlattenDense()
	alpha = torch.full((X.shape[0], 1), 2.0)

	y0, y0_var = insertion_effect(model, X, substitutions, device=device)
	y, y_var = insertion_effect(model, X, substitutions, args=(alpha,),
		device=device)

	assert_array_almost_equal(y - y0, torch.full_like(y, 2.0))
	assert_array_almost_equal(y_var - y0_var, torch.full_like(y_var, 2.0))


###


def test_insertion_effect(X, substitutions, device):
	model = SmallDeepSEA()
	y, y_var = insertion_effect(model, X, substitutions, device=device)

	assert y.shape == (3, 1)
	assert y_var.shape == (3, 1)

	assert_array_almost_equal(y, [[-0.0851], [-0.0855], [-0.0644]], 4)
	assert_array_almost_equal(y_var, [[-0.0676], [-0.1054], [-0.0644]], 4)


def test_insertion_effect_summodel(X, substitutions, device):
	model = SumModel()
	y, y_var = insertion_effect(model, X, substitutions, device=device)

	assert y.shape == (3, 4)
	assert y_var.shape == (3, 4)

	assert_array_almost_equal(y, [
		[25, 24, 19, 32],
        [26, 18, 29, 27],
        [28, 25, 21, 26]])
	assert_array_almost_equal(y_var, [
		[24., 24., 20., 32.],
        [26., 19., 28., 27.],
        [28., 25., 21., 26.]])


###


def test_deletion_effect_left(X_del, deletions, device):
	model = SumModel()

	# left=False trims from the right; left=True trims from the left.
	y_right, y_var_right = deletion_effect(model, X_del, deletions,
		left=False, device=device)
	y_left, y_var_left = deletion_effect(model, X_del, deletions,
		left=True, device=device)

	assert_array_almost_equal(y_right, X_del[:, :, :100].sum(dim=-1))
	assert_array_almost_equal(y_left, X_del[:, :, -100:].sum(dim=-1))


def test_insertion_effect_left(X, substitutions, device):
	model = SumModel()

	y_right, y_var_right = insertion_effect(model, X, substitutions,
		left=False, device=device)
	y_left, y_var_left = insertion_effect(model, X, substitutions,
		left=True, device=device)

	# Both runs return the same y_before (predict on the unmodified X).
	assert_array_almost_equal(y_right, y_left)


@pytest.mark.parametrize("left", [False, True])
def test_insertion_effect_sequences(left):
	# Each insertion goes in front of the character at its position in the
	# original sequence, and the result is trimmed back to the original
	# length from the right, or from the left when left=True.
	X = torch.stack([one_hot_encode("AAAAACCCCC"),
		one_hot_encode("GGGGGTTTTT"), one_hot_encode("ACGTACGTAC")])
	insertions = torch.tensor([[0, 7, 3], [0, 3, 2], [1, 0, 1]])

	_, X_var = insertion_effect(None, X, insertions, left=left,
		func=_return_X)

	if left:
		assert characters(X_var[0]) == "AGAACCTCCC"
		assert characters(X_var[1]) == "GGGGGTTTTT"
	else:
		assert characters(X_var[0]) == "AAAGAACCTC"
		assert characters(X_var[1]) == "CGGGGGTTTT"
	assert characters(X_var[2]) == "ACGTACGTAC"


@pytest.mark.parametrize("effect_fn", [substitution_effect, deletion_effect,
	insertion_effect])
def test_variant_effect_X_on_device(X, X_del, substitutions, deletions,
	effect_fn, device):
	if effect_fn is deletion_effect:
		X, variants = X_del, deletions
	else:
		variants = substitutions

	_, X_var = effect_fn(None, X, variants, func=_return_X)
	_, X_var_device = effect_fn(None, X.to(device), variants, func=_return_X)

	assert X_var_device.device.type == device
	assert torch.equal(X_var_device.cpu(), X_var)


def test_substitution_effect_no_variant_for_example(X, device):
	model = SumModel()

	# Only example 0 has a variant; example 1 and 2 are untouched.
	substitutions = torch.tensor([[0, 4, 1]])
	y, y_var = substitution_effect(model, X, substitutions, device=device)

	assert_array_almost_equal(y[1], y_var[1])
	assert_array_almost_equal(y[2], y_var[2])
	assert_raises(AssertionError, assert_array_almost_equal, y[0], y_var[0])


def test_substitution_effect_does_not_mutate_X(X, substitutions, device):
	model = SumModel()
	X_before = X.clone()
	substitution_effect(model, X, substitutions, device=device)

	assert_array_almost_equal(X, X_before)


def test_substitution_effect_func_deep_lift_shap(X, substitutions, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	y, y_var = substitution_effect(model, X, substitutions,
		func=deep_lift_shap, n_shuffles=2, device=device, random_state=0)

	assert y.shape == (3, 4, 100)
	assert y_var.shape == (3, 4, 100)
	assert y.dtype == torch.float32
	assert y_var.dtype == torch.float32

	y_direct = deep_lift_shap(model, X, n_shuffles=2, device=device,
		random_state=0)
	assert_array_almost_equal(y, y_direct, 4)

	# The variants land in examples 0 and 1.
	assert_raises(AssertionError, assert_array_almost_equal, y, y_var, 4)

	assert_array_almost_equal(y_var[:, :, :10], [
		[[ 0.0000, -0.0000, -0.0000, -0.0242,  0.0000,  0.0000,  0.0000,
		   0.0000, -0.0000,  0.0000],
		 [ 0.0000,  0.0000,  0.0101,  0.0000, -0.0235,  0.0000, -0.0000,
		  -0.0000, -0.0096,  0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0000, -0.0000,  0.0469, -0.0000,
		   0.0000,  0.0000,  0.0000],
		 [-0.0000, -0.0247,  0.0000,  0.0000,  0.0000, -0.0000,  0.0230,
		   0.0000,  0.0000, -0.0126]],
		[[-0.0000, -0.0000, -0.0000, -0.0000, -0.0145,  0.0000,  0.0268,
		  -0.0000, -0.0234,  0.0069],
		 [ 0.0000,  0.0000,  0.0097,  0.0109, -0.0000,  0.0000, -0.0000,
		  -0.0000, -0.0000,  0.0000],
		 [-0.0000, -0.0015, -0.0000, -0.0000, -0.0000,  0.0469,  0.0000,
		   0.0000, -0.0000,  0.0000],
		 [-0.0000, -0.0000,  0.0000,  0.0000,  0.0000, -0.0000,  0.0000,
		  -0.0209,  0.0000, -0.0000]],
		[[-0.0000,  0.0000, -0.0000, -0.0000,  0.0000,  0.0000, -0.0000,
		   0.0782, -0.0121,  0.0126],
		 [ 0.0000,  0.0000,  0.0000, -0.0000, -0.0000,  0.0000, -0.0413,
		   0.0000, -0.0000,  0.0000],
		 [-0.0000,  0.0116, -0.0000, -0.0458,  0.0044,  0.0000, -0.0000,
		   0.0000,  0.0000,  0.0000],
		 [-0.0000, -0.0000,  0.0055,  0.0000,  0.0000, -0.0361,  0.0000,
		   0.0000,  0.0000, -0.0000]]], 4)


def test_variant_effect_returns_named_tuple():
	from tangermeme.results import PerturbationResult

	torch.manual_seed(0)
	model = FlattenDense()
	X = random_one_hot((4, 4, 100), random_state=0).type(torch.float32)
	substitutions = torch.tensor([[0, 5, 2], [1, 10, 3]], dtype=torch.int64)

	result = substitution_effect(model, X, substitutions)
	y_before, y_after = result
	assert torch.equal(result.y_before, y_before)
	assert torch.equal(result.y_after, y_after)
	assert isinstance(result, PerturbationResult)
	assert isinstance(result, tuple)

	# deletion_effect requires sequences of length model_length + max
	# deletions per example. Each example here has at most one deletion.
	deletions = torch.tensor([[0, 5], [1, 10]], dtype=torch.int64)
	X_with_extra = random_one_hot((4, 4, 101), random_state=0).type(torch.float32)
	result = deletion_effect(model, X_with_extra, deletions)
	assert isinstance(result, PerturbationResult)

	insertions = torch.tensor([[0, 5, 2], [1, 10, 3]], dtype=torch.int64)
	result = insertion_effect(model, X, insertions)
	assert isinstance(result, PerturbationResult)


###


def test_substitution_effect_rejects_duplicate_positions():
	# Two rows at one (example, position) would make a multi-hot column.
	model = SumModel()
	X = random_one_hot((1, 4, 20), random_state=0)
	substitutions = torch.tensor([[0, 5, 2], [0, 5, 0]])

	with pytest.raises(ValueError, match="duplicate"):
		substitution_effect(model, X, substitutions)


@pytest.mark.parametrize("row", [[0, -1, 0], [-1, 19, 0]])
def test_substitution_effect_rejects_negative_duplicates(row):
	# A negative index can name the same (example, position) as another row.
	model = SumModel()
	X = random_one_hot((1, 4, 20), random_state=0)

	with pytest.raises(ValueError, match="duplicate"):
		substitution_effect(model, X, torch.tensor([[0, 19, 2], row]))

	y = substitution_effect(model, X, torch.tensor([row]))
	assert torch.equal(y.y_after, substitution_effect(model, X,
		torch.tensor([[0, 19, 0]])).y_after)


def test_substitution_effect_allows_repeated_position_across_examples():
	model = SumModel()
	X = random_one_hot((2, 4, 20), random_state=0)
	substitutions = torch.tensor([[0, 5, 2], [1, 5, 0]])

	y_before, y_after = substitution_effect(model, X, substitutions)

	assert int(y_before.sum(dim=-1)[0]) == 20
	assert int(y_after.sum(dim=-1)[0]) == 20
	assert int(y_after.sum(dim=-1)[1]) == 20


###
# A PackedSequence gives the predictions of its one-hot encoding, whether
# `func` takes it packed or is given its int8 one-hot encoding.


_PREDICT_SPY = Spy(predict, 1)


@pytest.mark.parametrize("func", [predict, _PREDICT_SPY])
@pytest.mark.parametrize("chunk", [None, 100])
def test_substitution_effect_packed(X, substitutions, func, chunk, device,
	monkeypatch):
	if chunk is not None:
		monkeypatch.setattr("tangermeme.utils._CHUNK_POSITIONS", chunk)

	torch.manual_seed(0)
	model = SmallDeepSEA()
	check_packed(lambda X_: substitution_effect(model, X_, substitutions,
		func=func, device=device), X, [func] if func is _PREDICT_SPY else [])


@pytest.mark.parametrize("func", [predict, _PREDICT_SPY])
@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("chunk", [None, 100])
def test_deletion_effect_packed(X_del, deletions, func, left, chunk, device,
	monkeypatch):
	if chunk is not None:
		monkeypatch.setattr("tangermeme.utils._CHUNK_POSITIONS", chunk)

	# Unknown characters at a deleted position, next to a deletion, in the
	# middle and in both trimmed flanks.
	X_del[0, :, 4] = 0
	X_del[1, :, 9] = 0
	X_del[2, :, [0, 50, 51, 102]] = 0

	torch.manual_seed(0)
	model = SmallDeepSEA()
	check_packed(lambda X_: deletion_effect(model, X_, deletions, left=left,
		func=func, device=device), X_del, [func] if func is _PREDICT_SPY else [])


@pytest.mark.parametrize("func", [predict, _PREDICT_SPY])
@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("chunk", [None, 100])
def test_insertion_effect_packed(X, substitutions, func, left, chunk, device,
	monkeypatch):
	if chunk is not None:
		monkeypatch.setattr("tangermeme.utils._CHUNK_POSITIONS", chunk)

	# Unknown characters on both sides of an insertion, in front of another,
	# at ends that trimming drops and at the ends of a sequence without
	# insertions.
	X[0, :, [3, 4, 99]] = 0
	X[1, :, [0, 8]] = 0
	X[2, :, [0, 99]] = 0

	torch.manual_seed(0)
	model = SmallDeepSEA()
	check_packed(lambda X_: insertion_effect(model, X_, substitutions,
		left=left, func=func, device=device), X.float(), [func] if func is
		_PREDICT_SPY else [])


@pytest.mark.parametrize("name", ["substitution", "deletion", "insertion"])
def test_variant_effect_packed_raises_batch_axes(name):
	X = PackedSequence.from_one_hot(random_one_hot((6, 4, 40),
		random_state=1)).reshape(2, 3)
	model = FlattenDense(seq_len=40)
	calls = {
		"substitution": lambda: substitution_effect(model, X,
			torch.tensor([[0, 3, 1]]), device='cpu'),
		"deletion": lambda: deletion_effect(model, X, torch.tensor([[0, 3]]),
			device='cpu'),
		"insertion": lambda: insertion_effect(model, X,
			torch.tensor([[0, 3, 1]]), device='cpu'),
	}

	with pytest.raises(ValueError, match="must have shape"):
		calls[name]()


##


class LocalProfile(torch.nn.Module):
	"""One output per position, which depends on the 11 bases around it."""

	def __init__(self):
		super().__init__()
		torch.manual_seed(0)
		self.conv = torch.nn.Conv1d(4, 2, 11, padding=5)

	def forward(self, X):
		return torch.exp(self.conv(X))


@pytest.fixture
def genome():
	return random_one_hot((1, 4, 1000), random_state=0)[0]


@pytest.fixture
def variants(genome):
	"""A substitution, a deletion, an insertion, and two replacements."""

	seq = characters(genome)
	return pandas.DataFrame([
		("chr1", 501, seq[500], "ACGT"[("ACGT".index(seq[500]) + 1) % 4]),
		("chr1", 501, seq[500:504], seq[500]),
		("chr1", 501, seq[500], seq[500] + "GGA"),
		("chr1", 501, seq[500:505], "CA"),
		("chr1", 501, seq[500:502], "TTGCA")],
		columns=['CHROM', 'POS', 'REF', 'ALT'])


def test_extract_variants_matches_effect_functions(genome, variants):
	_, X_alt, variants = extract_variants(variants, {'chr1': genome},
		in_window=200)
	def return_X(model, X, args=None):
		return X

	X = genome[None, :, 400:600]
	i = "ACGT".index

	X_sub = substitution_effect(None, X, torch.tensor([[0, 100,
		i(variants.ALT[0])]]), func=return_X).y_after
	X_del = deletion_effect(None, genome[None, :, 400:603], torch.tensor([
		[0, 101], [0, 102], [0, 103]]), func=return_X).y_after
	X_ins = insertion_effect(None, X, torch.tensor([[0, 101, i(char)] for char
		in "AGG"]), func=return_X).y_after

	assert torch.equal(X_alt[:3], torch.cat([X_sub, X_del, X_ins]))


@pytest.mark.parametrize("trim", [0, 30])
def test_align_alleles_removes_shift(genome, variants, trim):
	X_ref, X_alt, variants = extract_variants(variants, {'chr1': genome},
		in_window=200)
	X_ref, X_alt = X_ref.float(), X_alt.float()
	end = 200 - trim
	y_ref = predict(LocalProfile(), X_ref, device='cpu')[..., trim:end]
	y_alt = predict(LocalProfile(), X_alt, device='cpu')[..., trim:end]
	y_aligned = align_alleles(y_alt, variants)
	assert y_aligned.shape == y_alt.shape and y_aligned.dtype == y_alt.dtype

	# From 5 bases after the longest allele to 5 before the end of the shortest
	# window, no output sees the variant or the edge.
	start = 100 - trim
	far = slice(start + 10, end - trim - 8)
	assert (y_alt - y_ref)[1:, :, far].abs().mean(dim=(1, 2)).min() > 0.1
	assert_array_almost_equal(y_aligned[..., far], y_ref[..., far], 5)
	assert_array_almost_equal(y_aligned[..., :start-5], y_ref[..., :start-5], 5)
	assert (y_aligned - y_ref)[..., start-5:start+1].abs().amax(dim=(1, 2)
		).min() > 0.01


def test_align_alleles_values():
	y = torch.arange(10.).repeat(5, 1)
	variants = pandas.DataFrame({'REF': ["A", "ACG", "A", "ACGT", "AC"],
		'ALT': ["C", "A", "ACG", "CC", "TTTT"]}, index=[3, 3, 0, 8, 1])
	n = float('nan')

	numpy.testing.assert_array_equal(align_alleles(y, variants), [
		[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
		[0, 1, 2, 3, 4, 5, n, n, 6, 7],
		[0, 1, 2, 3, 4, 5, 8, 9, n, n],
		[0, 1, 2, 3, 4, 5, 6, n, n, 7],
		[0, 1, 2, 3, 4, 5, 6, 9, n, n]])
	numpy.testing.assert_array_equal(y, torch.arange(10.).repeat(5, 1))

	# The first base of REF may lie outside of the output.
	numpy.testing.assert_array_equal(align_alleles(y, variants, start=-1), [
		[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
		[n, n, 0, 1, 2, 3, 4, 5, 6, 7],
		[2, 3, 4, 5, 6, 7, 8, 9, n, n],
		[0, n, n, 1, 2, 3, 4, 5, 6, 7],
		[0, 3, 4, 5, 6, 7, 8, 9, n, n]])
	numpy.testing.assert_array_equal(align_alleles(y, variants, start=-3)[1],
		[n, n, 0, 1, 2, 3, 4, 5, 6, 7])
	numpy.testing.assert_array_equal(align_alleles(y, variants, start=10), y)


def test_align_alleles_shapes_and_gradient(variants, device):
	y = torch.randn(5, 3, 2, 50, device=device, requires_grad=True)
	y_aligned = align_alleles(y, variants)
	assert y_aligned.device == y.device and y_aligned.shape == y.shape

	for i in range(3):
		for j in range(2):
			numpy.testing.assert_array_equal(y_aligned[:, i, j].numpy(
				force=True), align_alleles(y[:, i, j], variants).numpy(
				force=True))

	torch.nansum(y_aligned).backward()
	assert (y.grad[0] == 1).all() and (y.grad[2] == 0).any()


def test_align_alleles_raises(variants):
	with pytest.raises(ValueError, match="got 4 and 5"):
		align_alleles(torch.randn(4, 50), variants)
	with pytest.raises(ValueError, match="floating point"):
		align_alleles(torch.zeros(5, 50, dtype=torch.int32), variants)


def test_extract_variants_deep_lift_shap(genome, variants):
	X_ref, X_alt, variants = extract_variants(variants, {'chr1': genome},
		in_window=100)
	model = FlattenDense(seq_len=100)
	for X in X_ref, X_alt:
		X_attr = deep_lift_shap(model, X, n_shuffles=3, random_state=0,
			device='cpu')
		assert X_attr.shape == (5, 4, 100)
		assert ((X_attr != 0).sum(dim=1) <= 1).all()

	X_attr = align_alleles(X_attr, variants)
	assert X_attr[1, :, 51:54].isnan().all()
	assert not X_attr[1, :, 54:].isnan().any()


def test_substitution_effect_packed_example_index():
	X = random_one_hot((3, 4, 12), random_state=0)
	# Substitutes the character after the one that is there.
	char = int(X[2, :, 4].argmax() + 1) % 4
	model = FlattenDense(seq_len=12)

	_, expected = substitution_effect(model, X, [[2, 4, char]], device='cpu')
	for X_ in X, PackedSequence.from_one_hot(X):
		y_before, y_after = substitution_effect(model, X_, [[-1, -8, char]],
			device='cpu')
		assert_array_almost_equal(y_after, expected)
		assert (y_before[2] != y_after[2]).any()

		for idx in 3, -4:
			with pytest.raises(IndexError):
				substitution_effect(model, X_, [[idx, 4, char]], device='cpu')
