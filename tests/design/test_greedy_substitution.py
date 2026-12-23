# test_greedy_substitution.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import torch
import pytest

from tangermeme.utils import random_one_hot
from tangermeme.utils import PackedSequence
from tangermeme.ersatz import substitute
from tangermeme.predict import predict
from tangermeme.design import greedy_substitution
from tangermeme.io import read_meme
from tangermeme.utils import characters
from ..toy_models import SumModel
from ..toy_models import FlattenDense
from ..toy_models import SmallDeepSEA
from .._threads import torch_threads_after
from numpy.testing import assert_raises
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


def test_greedy_substitution(X, motifs, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10]]

	X_hat = greedy_substitution(model, X, y, motifs, device=device, max_iter=1)

	assert X_hat.shape == (1, 4, 100)
	assert X_hat.dtype == torch.int8
	assert X_hat.sum(dim=1).min() == 1
	assert all(torch.unique(X_hat) == torch.tensor([0, 1], dtype=torch.int8))

	y_hat = predict(model, X_hat, device=device)

	assert_array_almost_equal(y_hat, [[-0.058557]])

	##

	X_hat = greedy_substitution(model, X, y, motifs, device=device, max_iter=4)

	assert X_hat.shape == (1, 4, 100)
	assert X_hat.dtype == torch.int8
	assert X_hat.sum(dim=1).min() == 1
	assert all(torch.unique(X_hat) == torch.tensor([0, 1], dtype=torch.int8))
	
	y_hat = predict(model, X_hat, device=device)

	assert_array_almost_equal(y_hat, [[-0.018134]])


def test_greedy_nucleotide_substitution(X, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10]]

	X_hat = greedy_substitution(model, X, y, device=device, max_iter=1)

	assert X_hat.shape == (1, 4, 100)
	assert X_hat.dtype == torch.int8
	assert X_hat.sum(dim=1).min() == 1
	assert all(torch.unique(X_hat) == torch.tensor([0, 1], dtype=torch.int8))
	assert abs(X_hat - X).sum() == 2

	y_hat = predict(model, X_hat, device=device)

	assert_array_almost_equal(y_hat, [[-0.076893]])

	##

	X_hat = greedy_substitution(model, X, y, device=device, max_iter=4)

	assert X_hat.shape == (1, 4, 100)
	assert X_hat.dtype == torch.int8
	assert X_hat.sum(dim=1).min() == 1
	assert all(torch.unique(X_hat) == torch.tensor([0, 1], dtype=torch.int8))
	assert abs(X_hat - X).sum() == 8
	
	y_hat = predict(model, X_hat, device=device)

	assert_array_almost_equal(y_hat, [[-0.057514]])


def test_greedy_nucleotide_substitution_only_As(X, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	motifs = ['A']
	y = [[10]]

	X_hat = greedy_substitution(model, X, y, motifs, device=device, max_iter=1, 
		reverse_complement=False)
	assert X_hat.sum(dim=(0, -1))[0] == X.sum(dim=(0, -1))[0] + 1

	X_hat = greedy_substitution(model, X, y, motifs, device=device, max_iter=4, 
		reverse_complement=False)
	assert X_hat.sum(dim=(0, -1))[0] == X.sum(dim=(0, -1))[0] + 4


def test_greedy_substitution_input_mask(X, device):
	torch.manual_seed(0)
	input_mask = torch.zeros(100, dtype=bool)
	input_mask[54:58] = True

	model = SmallDeepSEA()
	y = [[10]]

	X_hat = greedy_substitution(model, X, y, device=device, input_mask=input_mask,
		max_iter=4)

	assert_array_almost_equal(X[:, :, :54], X_hat[:, :, :54])
	assert_array_almost_equal(X[:, :, 58:], X_hat[:, :, 58:])
	assert abs(X[:, :, 54:58] - X_hat[:, :, 54:58]).sum() == 6


def test_greedy_substitution_output_mask(X, device):
	torch.manual_seed(0)
	output_mask = torch.zeros(4, dtype=bool)
	output_mask[3] = True

	model = SumModel()
	y = [[10, 10000, -26, 100]]

	X_hat = greedy_substitution(model, X, y, device=device, output_mask=output_mask,
		max_iter=101)

	assert all(X_hat.sum(dim=(0, 2)) == torch.tensor([0, 0, 0, 100]))


def test_greedy_substitution_reverse_complement(X, device):
	# reverse_complement=True searches each motif and its reverse complement.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10]]

	X_hat = greedy_substitution(model, X, y, ['AAC', 'CTG'], device=device,
		max_iter=101, reverse_complement=True)
	X_hat_both = greedy_substitution(model, X, y, ['AAC', 'CTG', 'GTT', 'CAG'],
		device=device, max_iter=101, reverse_complement=False)
	X_hat_fwd = greedy_substitution(model, X, y, ['AAC', 'CTG'], device=device,
		max_iter=101, reverse_complement=False)

	assert torch.equal(X_hat, X_hat_both)
	assert not torch.equal(X_hat, X_hat_fwd)


def test_greedy_substitution_no_y(X, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()

	X_hat = greedy_substitution(model, X, device=device, max_iter=15)
	y_hat = predict(model, X_hat, device=device)

	assert_array_almost_equal(y_hat, [[-0.01224]])


def test_greedy_substitution_max_iter_default(X, motifs, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10]]

	X_hat = greedy_substitution(model, X, y, motifs, device=device)

	assert_array_almost_equal(X_hat, X)


def test_greedy_substitution_tol_no_improvement_stops(X, motifs, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()

	y_current = predict(model, X, device=device)

	X_hat = greedy_substitution(model, X, y_current, motifs, device=device,
		max_iter=10, tol=1e-3)

	assert_array_almost_equal(X_hat, X)


def test_greedy_substitution_pre_encoded_motif_tensors(X, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10]]

	motif_tensor = torch.tensor(
		[[1, 0], [0, 1], [0, 0], [0, 0]], dtype=torch.int8
	)

	assert_raises(Exception, greedy_substitution, model, X, y, [motif_tensor],
		device=device, max_iter=1)


def test_greedy_substitution_rejects_batch(motifs, device):
	# A batch larger than one previously ran off the end of the numba
	# substitution kernel rather than raising.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	X = random_one_hot((2, 4, 100), random_state=0)
	y = [[10]]

	with pytest.raises(ValueError, match="X.shape\\[0\\] == 1"):
		greedy_substitution(model, X, y, motifs, device=device, max_iter=1)


def test_greedy_substitution_packed(X, motifs, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10]]
	X = X.clone()
	X[..., 5:9] = 0

	X_hat = greedy_substitution(model, X, y, motifs, device=device, max_iter=2)
	X_hat_packed = greedy_substitution(model, PackedSequence.from_one_hot(X), y, motifs,
		device=device, max_iter=2)
	assert isinstance(X_hat_packed, PackedSequence)
	assert torch.equal(X_hat_packed.to_one_hot(), X_hat)


def test_greedy_substitution_packed_alphabet(X, device):
	# The design comes back labelled with `alphabet`, here an order other
	# than ACGT.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10]]
	alphabet = ['C', 'A', 'T', 'G']
	motifs = ["ACGT", "TTT"]
	X_packed = PackedSequence.from_one_hot(X, alphabet=alphabet)

	X_hat = greedy_substitution(model, X_packed, y, motifs,
		alphabet=alphabet, device=device, max_iter=1)
	assert X_hat.alphabet == tuple(alphabet)

	X_hat_dense = greedy_substitution(model, X_packed.to_one_hot(), y, motifs,
		alphabet=alphabet, device=device, max_iter=1)
	assert torch.equal(X_hat.to_one_hot(), X_hat_dense)
	assert not torch.equal(X_hat_dense, X)


def test_greedy_substitution_keeps_torch_threads():
	# Under numba's OpenMP layer, the pool's launch in the substitution kernel
	# sets torch's thread count to NUMBA_NUM_THREADS. #137
	assert torch_threads_after(
		"from tangermeme.utils import random_one_hot\n"
		"from tangermeme.design import greedy_substitution\n"
		"torch.manual_seed(0)\n"
		"X = random_one_hot((1, 4, 100), random_state=0)\n"
		"model = torch.nn.Sequential(torch.nn.Flatten(), "
		"torch.nn.Linear(400, 1))\n"
		"greedy_substitution(model, X, [[5.0]], ['ACGTAC', 'GGGG'], "
		"max_iter=1, device='cpu')\n") == 1


def test_greedy_substitution_N_keeps_original(X, device):
	# An N in a motif keeps the base already there when a placement is scored,
	# so the best of the placements that `substitute` makes is the one chosen.
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	motif = 'ANNNNNNC'

	X_hat = greedy_substitution(model, X, motifs=[motif], reverse_complement=False,
		device=device, max_iter=1)

	X_all = torch.cat([substitute(X, motif, start=i) for i in range(93)])
	y_all = predict(model, X_all, device=device)
	assert torch.equal(X_hat[0], X_all[y_all[:, 0].argmax()])


def test_greedy_substitution_args(X, motifs, device):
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

	X_hat = greedy_substitution(model, X, [[1, 2, 3]], motifs, args=args,
		device=device, max_iter=2)
	X_hat_scaled = greedy_substitution(Scaled(model), X, [[1, 2, 3]], motifs,
		device=device, max_iter=2)

	assert torch.equal(X_hat, X_hat_scaled)
	assert not torch.equal(X_hat, X)


def test_greedy_substitution_input_mask_no_start(X, device):
	# The mask allows no start for the longer motif, which is skipped.
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	y = [[10]]
	input_mask = torch.zeros(100, dtype=bool)
	input_mask[-5:] = True

	X_hat = greedy_substitution(model, X, y, ['A', 'C', 'ACGTACGT'], device=device,
		input_mask=input_mask, max_iter=1)
	X_hat_short = greedy_substitution(model, X, y, ['A', 'C'], device=device,
		input_mask=input_mask, max_iter=1)
	assert torch.equal(X_hat, X_hat_short)
	assert not torch.equal(X_hat, X)

	X_hat = greedy_substitution(model, X, y, ['ACGTACGT'], device=device,
		input_mask=input_mask, max_iter=1)
	assert torch.equal(X_hat, X)


def test_greedy_substitution_packed_alphabet():
	X = random_one_hot((1, 4, 30), random_state=0)
	X = PackedSequence.from_one_hot(X, alphabet=('T', 'G', 'C', 'A'))
	model = FlattenDense(seq_len=30)
	y = torch.zeros(1, 3)

	with pytest.raises(ValueError, match="alphabet"):
		greedy_substitution(model, X, y, ["ACGG"], max_iter=1, device='cpu')

	X_hat = greedy_substitution(model, X, y, ["ACGG"], max_iter=1, device='cpu',
		alphabet=['T', 'G', 'C', 'A'])
	assert X_hat.alphabet == ('T', 'G', 'C', 'A')

	# T in a motif is the U of an RNA sequence.
	X = PackedSequence.from_one_hot(X.to_one_hot(), alphabet="ACGU")
	X_hat = greedy_substitution(model, X, y, ["ACGT"], max_iter=1, device='cpu')
	assert X_hat.alphabet == ('A', 'C', 'G', 'U')
