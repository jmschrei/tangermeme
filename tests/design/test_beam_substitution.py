# test_beam_substitution.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import itertools

import torch
import pytest

from tangermeme.utils import one_hot_encode
from tangermeme.utils import random_one_hot
from tangermeme.utils import PackedSequence
from tangermeme.ersatz import substitute
from tangermeme.predict import predict
from tangermeme.design import greedy_substitution
from tangermeme.design import beam_substitution
from tangermeme.io import read_meme
from tangermeme.utils import characters
from ..toy_models import FlattenDense
from ..toy_models import SmallDeepSEA
from .._threads import torch_threads_after
from numpy.testing import assert_array_almost_equal


torch.manual_seed(0)
torch.use_deterministic_algorithms(True, warn_only=True)


@pytest.fixture
def X():
	return random_one_hot((1, 4, 100), random_state=0)


@pytest.fixture
def motifs():
	return [characters(m, force=True) for m in 
		read_meme("tests/data/test.meme").values()]


###


def test_beam_substitution(X, motifs, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10]]

	X_hat = beam_substitution(model, X, y, motifs, beam_size=4, device=device,
		max_iter=1)

	assert X_hat.shape == (1, 4, 100)
	assert X_hat.dtype == torch.int8
	assert X_hat.sum(dim=1).min() == 1
	assert all(torch.unique(X_hat) == torch.tensor([0, 1], dtype=torch.int8))

	y_hat = predict(model, X_hat, device=device)

	assert_array_almost_equal(y_hat, [[-0.058557]])

	##

	X_hat = beam_substitution(model, X, y, motifs, beam_size=4, device=device,
		max_iter=4)

	assert X_hat.shape == (1, 4, 100)
	assert X_hat.dtype == torch.int8
	assert all(torch.unique(X_hat) == torch.tensor([0, 1], dtype=torch.int8))

	y_hat = predict(model, X_hat, device=device)

	assert_array_almost_equal(y_hat, [[-0.016410]])


def test_beam_substitution_equals_greedy(X, motifs, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10]]

	X_greedy = greedy_substitution(model, X, y, motifs, device=device,
		max_iter=4)
	X_beam = beam_substitution(model, X, y, motifs, beam_size=1, device=device,
		max_iter=4)

	assert_array_almost_equal(X_beam, X_greedy)


def test_beam_substitution_n_best(X, motifs, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10]]

	X_hat = beam_substitution(model, X, y, motifs, beam_size=4, n_best=3,
		device=device, max_iter=4)

	assert X_hat.shape == (3, 4, 100)
	assert X_hat.dtype == torch.int8

	y_hat = predict(model, X_hat, device=device)
	losses = ((torch.tensor([[10.0]]) - y_hat) ** 2).sum(dim=1)
	assert (losses[:-1] <= losses[1:]).all()
	assert len(torch.unique(X_hat, dim=0)) == 3


@pytest.mark.parametrize("kwargs", [
	dict(beam_size=4),
	dict(beam_size=16),
	dict(beam_size=16, motifs=['GAATTC', 'CACGTG', 'AAA'])
], ids=["4", "16", "palindromes"])
def test_beam_substitution_keeps_beam_size(X, kwargs, device):
	# The same sequence reached by two orders of edits, a palindrome and its
	# reverse complement, or edits that change nothing, takes one slot.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	n = kwargs["beam_size"]

	for max_iter in range(1, 5):
		X_hat = beam_substitution(model, X, n_best=n, max_iter=max_iter, tol=-1,
			device=device, **kwargs)
		assert len(torch.unique(X_hat, dim=0)) == len(X_hat) == n


def test_beam_substitution_exhaustive(device):
	# Over the 1 + 12 + 54 sequences within two edits of a 4 bp sequence, the
	# beam holds every one within one edit, so the ranking is that of a full
	# enumeration.
	torch.manual_seed(0)
	model = FlattenDense(seq_len=4, n_outputs=1)
	X = one_hot_encode('ACGT').unsqueeze(0)

	seqs = [''.join(s) for s in itertools.product('ACGT', repeat=4)]
	seqs = [s for s in seqs if sum(a != b for a, b in zip(s, 'ACGT')) <= 2]
	X_all = torch.stack([one_hot_encode(s) for s in seqs])
	y_all = predict(model, X_all, device=device)[:, 0]

	X_hat = beam_substitution(model, X, beam_size=13, n_best=13, max_iter=2,
		tol=-1, device=device)
	assert torch.equal(X_hat, X_all[y_all.argsort(descending=True)[:13]])


def test_beam_substitution_max_iter_default(X, motifs, device):
	# max_iter=-1 means no iteration limit; tol stops the search instead.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10]]

	X_hat = beam_substitution(model, X, y, motifs, beam_size=4, device=device)

	assert X_hat.shape == (1, 4, 100)
	assert X_hat.dtype == torch.int8
	assert not torch.equal(X_hat, X)

	y_orig = predict(model, X, device=device)
	y_hat = predict(model, X_hat, device=device)
	assert abs(y_hat - 10).sum() < abs(y_orig - 10).sum()


def test_beam_substitution_not_worse_than_greedy(X, motifs, device):
	# A wider beam carries the single best edit forward at every round, so its
	# final loss cannot exceed that of beam_size=1.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = torch.tensor([[10.0]])

	X_greedy = beam_substitution(model, X, y, motifs, beam_size=1, device=device,
		max_iter=5)
	X_beam = beam_substitution(model, X, y, motifs, beam_size=5, device=device,
		max_iter=5)

	loss_greedy = ((y - predict(model, X_greedy, device=device)) ** 2).sum()
	loss_beam = ((y - predict(model, X_beam, device=device)) ** 2).sum()

	assert loss_beam <= loss_greedy + 1e-3


def test_beam_substitution_no_y(X, device):
	# With y=None the objective is to maximize the model output.
	torch.manual_seed(0)
	model = SmallDeepSEA()

	y_before = predict(model, X, device=device)
	X_hat = beam_substitution(model, X, beam_size=4, device=device, max_iter=4)
	y_after = predict(model, X_hat, device=device)

	assert X_hat.shape == (1, 4, 100)
	assert y_after.sum() >= y_before.sum()


def test_beam_substitution_input_mask(X, device):
	# Only positions inside the mask may change (single-nucleotide edits).
	torch.manual_seed(0)
	input_mask = torch.zeros(100, dtype=bool)
	input_mask[54:58] = True

	model = SmallDeepSEA()
	y = [[10]]

	X_hat = beam_substitution(model, X, y, beam_size=4, device=device,
		input_mask=input_mask, max_iter=4)

	assert_array_almost_equal(X[:, :, :54], X_hat[:, :, :54])
	assert_array_almost_equal(X[:, :, 58:], X_hat[:, :, 58:])
	assert abs(X[:, :, 54:58] - X_hat[:, :, 54:58]).sum() == 8


def test_beam_substitution_rejects_batch(motifs, device):
	# A batch larger than one previously ran off the end of the numba
	# substitution kernel rather than raising.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	X = random_one_hot((2, 4, 100), random_state=0)
	y = [[10]]

	with pytest.raises(ValueError, match="X.shape\\[0\\] == 1"):
		beam_substitution(model, X, y, motifs, device=device, max_iter=1)


def test_beam_substitution_packed(X, motifs, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10]]
	X = X.clone()
	X[..., 5:9] = 0

	X_hat = beam_substitution(model, X, y, motifs, device=device, max_iter=2)
	X_hat_packed = beam_substitution(model, PackedSequence.from_one_hot(X), y, motifs,
		device=device, max_iter=2)
	assert isinstance(X_hat_packed, PackedSequence)
	assert torch.equal(X_hat_packed.to_one_hot(), X_hat)


def test_beam_substitution_packed_alphabet(X, device):
	# The design comes back labelled with `alphabet`, here an order other
	# than ACGT.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10]]
	alphabet = ['C', 'A', 'T', 'G']
	motifs = ["ACGT", "TTT"]
	X_packed = PackedSequence.from_one_hot(X, alphabet=alphabet)

	X_hat = beam_substitution(model, X_packed, y, motifs,
		alphabet=alphabet, device=device, max_iter=1)
	assert X_hat.alphabet == tuple(alphabet)

	X_hat_dense = beam_substitution(model, X_packed.to_one_hot(), y, motifs,
		alphabet=alphabet, device=device, max_iter=1)
	assert torch.equal(X_hat.to_one_hot(), X_hat_dense)
	assert not torch.equal(X_hat_dense, X)


def test_beam_substitution_keeps_torch_threads():
	# Under numba's OpenMP layer, the pool's launch in the substitution kernel
	# sets torch's thread count to NUMBA_NUM_THREADS. #137
	assert torch_threads_after(
		"from tangermeme.utils import random_one_hot\n"
		"from tangermeme.design import beam_substitution\n"
		"torch.manual_seed(0)\n"
		"X = random_one_hot((1, 4, 100), random_state=0)\n"
		"model = torch.nn.Sequential(torch.nn.Flatten(), "
		"torch.nn.Linear(400, 1))\n"
		"beam_substitution(model, X, [[5.0]], ['ACGTAC', 'GGGG'], "
		"max_iter=1, device='cpu')\n") == 1


def test_beam_substitution_N_keeps_original(X, device):
	# An N in a motif keeps the base already there when a placement is scored,
	# so the best of the placements that `substitute` makes is the one chosen.
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	motif = 'ANNNNNNC'

	X_hat = beam_substitution(model, X, motifs=[motif], reverse_complement=False,
		device=device, max_iter=1)

	X_all = torch.cat([substitute(X, motif, start=i) for i in range(93)])
	y_all = predict(model, X_all, device=device)
	assert torch.equal(X_hat[0], X_all[y_all[:, 0].argmax()])


def test_beam_substitution_args(X, motifs, device):
	# `args` holds one row, for the one sequence in X, that every candidate
	# is predicted with.
	class Scaled(torch.nn.Module):
		def __init__(self, model):
			super().__init__()
			self.model = model

		def forward(self, X):
			return self.model(X, alpha=0.5, beta=-2)

	torch.manual_seed(0)
	model = FlattenDense()
	args = (torch.tensor([[0.5]]), torch.tensor([[-2.0]]))

	X_hat = beam_substitution(model, X, [[1, 2, 3]], motifs, args=args,
		device=device, max_iter=2)
	X_hat_scaled = beam_substitution(Scaled(model), X, [[1, 2, 3]], motifs,
		device=device, max_iter=2)

	assert torch.equal(X_hat, X_hat_scaled)
	assert not torch.equal(X_hat, X)


def test_beam_substitution_input_mask_no_start(X, device):
	# The mask allows no start for the longer motif, which is skipped.
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	y = [[10]]
	input_mask = torch.zeros(100, dtype=bool)
	input_mask[-5:] = True

	X_hat = beam_substitution(model, X, y, ['A', 'C', 'ACGTACGT'], device=device,
		input_mask=input_mask, max_iter=1)
	X_hat_short = beam_substitution(model, X, y, ['A', 'C'], device=device,
		input_mask=input_mask, max_iter=1)
	assert torch.equal(X_hat, X_hat_short)
	assert not torch.equal(X_hat, X)

	X_hat = beam_substitution(model, X, y, ['ACGTACGT'], device=device,
		input_mask=input_mask, max_iter=1)
	assert torch.equal(X_hat, X)


def test_beam_substitution_packed_alphabet():
	X = random_one_hot((1, 4, 30), random_state=0)
	X = PackedSequence.from_one_hot(X, alphabet=('T', 'G', 'C', 'A'))
	model = FlattenDense(seq_len=30)
	y = torch.zeros(1, 3)

	with pytest.raises(ValueError, match="alphabet"):
		beam_substitution(model, X, y, ["ACGG"], max_iter=1, device='cpu')

	X_hat = beam_substitution(model, X, y, ["ACGG"], max_iter=1, device='cpu',
		alphabet=['T', 'G', 'C', 'A'])
	assert X_hat.alphabet == ('T', 'G', 'C', 'A')

	# T in a motif is the U of an RNA sequence.
	X = PackedSequence.from_one_hot(X.to_one_hot(), alphabet="ACGU")
	X_hat = beam_substitution(model, X, y, ["ACGT"], max_iter=1, device='cpu')
	assert X_hat.alphabet == ('A', 'C', 'G', 'U')
