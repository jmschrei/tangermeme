# test_greedy_marginalize.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import torch
import pytest

from tangermeme.utils import random_one_hot
from tangermeme.utils import PackedSequence
from tangermeme.utils import reverse_complement
from tangermeme.design import greedy_marginalize
from tangermeme.ersatz import substitute
from tangermeme.predict import predict
from tangermeme.io import read_meme
from tangermeme.utils import characters
from ..toy_models import FlattenDense
from ..toy_models import SmallDeepSEA


torch.manual_seed(0)
torch.use_deterministic_algorithms(True, warn_only=True)


@pytest.fixture
def X_marg():
	return random_one_hot((5, 4, 100), random_state=0)


@pytest.fixture
def motifs():
	return [characters(m, force=True) for m in 
		read_meme("tests/data/test.meme").values()]


###


def test_greedy_marginalize(X_marg, motifs, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10.0]]

	X_hat = greedy_marginalize(model, X_marg, y, motifs, device=device, max_iter=1)

	assert X_hat.shape == (4, 12)
	assert X_hat.dtype == torch.int8
	assert X_hat.sum(dim=0).min() == 1
	assert all(torch.unique(X_hat) == torch.tensor([0, 1], dtype=torch.int8))

	# One iteration tries each motif and reverse complement at position 49
	# only, and keeps the one whose change to the predictions on the
	# backgrounds has the lowest squared error from y.
	candidates = motifs + [reverse_complement(motif) for motif in motifs]

	y_orig = predict(model, X_marg, device=device)
	losses = []
	for motif in candidates:
		y_hat = predict(model, substitute(X_marg, motif, start=49),
			device=device) - y_orig
		losses.append(((y_hat - 10.0) ** 2).mean())

	assert characters(X_hat) == candidates[torch.stack(losses).argmin()]


def test_greedy_marginalize_packed(X_marg, motifs, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[10.0]]
	X_marg = X_marg.clone()
	X_marg[0, :, 5:9] = 0
	X_marg[-1, :, -3:] = 0

	X_hat = greedy_marginalize(model, X_marg, y, motifs, device=device,
		max_iter=2)
	X_hat_packed = greedy_marginalize(model, PackedSequence.from_one_hot(X_marg),
		y, motifs, device=device, max_iter=2)
	assert isinstance(X_hat_packed, PackedSequence)
	assert torch.equal(X_hat_packed.to_one_hot(), X_hat)


def test_greedy_marginalize_packed_alphabet(X_marg, device):
	# The design comes back labelled with `alphabet`, here an order other
	# than ACGT.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	alphabet = ['C', 'A', 'T', 'G']
	X_packed = PackedSequence.from_one_hot(X_marg, alphabet=alphabet)

	X_hat = greedy_marginalize(model, X_packed, [[10.0]], ["ACGT", "TTT"],
		alphabet=alphabet, device=device, max_iter=1)
	assert X_hat.alphabet == tuple(alphabet)

	X_hat_dense = greedy_marginalize(model, X_packed.to_one_hot(), [[10.0]],
		["ACGT", "TTT"], alphabet=alphabet, device=device, max_iter=1)
	assert torch.equal(X_hat.to_one_hot(), X_hat_dense)
	assert characters(X_hat_dense, alphabet=alphabet) in ["ACGT", "TTT", "AAA"]


class _PositionWeights(torch.nn.Module):
	"""The sum of a weight per base and position, given as a dictionary."""

	def __init__(self, weights):
		super(_PositionWeights, self).__init__()
		w = torch.zeros(4, 100)
		for (char, pos), weight in weights.items():
			w[char, pos] = weight
		self.weight = torch.nn.Parameter(w)

	def forward(self, X):
		return (X * self.weight).sum(dim=(1, 2)).unsqueeze(-1)


def test_greedy_marginalize_alphabet(X_marg, device):
	# The alphabet names the channels, so permuting both gives the same
	# construct, also after the rounds that build on earlier motifs.
	class Reversed(torch.nn.Module):
		def __init__(self, model):
			super().__init__()
			self.model = model

		def forward(self, X):
			return self.model(X.flip(1))

	torch.manual_seed(0)
	model = SmallDeepSEA()
	motifs = ['GATAAG', 'CCGC', 'TGACTC']

	X_hat = greedy_marginalize(model, X_marg, [[10.0]], motifs, tol=0,
		device=device, max_iter=4)
	X_hat_flip = greedy_marginalize(Reversed(model), X_marg.flip(1), [[10.0]],
		motifs, tol=0, alphabet=['T', 'G', 'C', 'A'], device=device, max_iter=4)

	assert X_hat.shape[-1] > 6
	assert torch.equal(X_hat_flip.flip(0), X_hat)


def test_greedy_marginalize_N_keeps_earlier_motif(X_marg, device):
	# GATA is implanted at 49, and then a C on either side of it.
	model = _PositionWeights({(2, 49): 2, (0, 50): 2, (3, 51): 2, (0, 52): 2,
		(1, 48): 1, (1, 53): 1})

	X_hat = greedy_marginalize(model, X_marg, [[30.0]], ['GATA', 'CNNNNC'],
		reverse_complement=False, device=device, max_iter=2)

	assert characters(X_hat) == 'CGATAC'


@pytest.mark.parametrize("motif", ['ACGT', 'ACGTACGTACGTACGT'])
def test_greedy_marginalize_near_edges(motif, device):
	# Positions that would put a motif past either end are not tried. The
	# longer motif does not fit when it starts at the middle.
	torch.manual_seed(0)
	model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(80, 1))
	weight = model[1].weight.detach().reshape(4, 20)
	X = random_one_hot((3, 4, 20), random_state=0)

	X_hat = greedy_marginalize(model, X, [[100.0]], [motif, 'A', 'C', 'G', 'T'],
		reverse_complement=False, device=device, max_iter=40, tol=0)

	assert X_hat.shape[-1] == 20
	assert (X_hat.argmax(dim=0) == weight.argmax(dim=0)).all()


class _Recorder(torch.nn.Module):
	"""Records the size of each batch, and how often the model changes
	device."""

	def __init__(self):
		super(_Recorder, self).__init__()
		self.model = FlattenDense(n_outputs=1)
		self.batches = []
		self.n_moves = 0

	def to(self, *args, **kwargs):
		before = self.model.dense.weight.device
		super(_Recorder, self).to(*args, **kwargs)
		self.n_moves += self.model.dense.weight.device != before
		return self

	def forward(self, X, alpha=0):
		self.batches.append(len(X))
		return self.model(X, alpha)


def test_greedy_marginalize_batches(X_marg, cuda_device):
	# CUDA batches hold several candidates, with the same design as the CPU,
	# which predicts one at a time.
	torch.manual_seed(0)
	model = _Recorder()
	motifs = ['GATAAG', 'CCGC']
	kwargs = dict(args=(torch.arange(5.0).unsqueeze(1),), batch_size=20,
		max_iter=3, tol=0)

	X_hat_cpu = greedy_marginalize(model, X_marg, [[10.0]], motifs,
		device="cpu", **kwargs)
	assert set(model.batches) == {5}

	model.batches = []
	X_hat = greedy_marginalize(model, X_marg, [[10.0]], motifs,
		device=cuda_device, **kwargs)
	assert torch.equal(X_hat, X_hat_cpu)
	assert model.batches.count(20) > len(model.batches) / 2

	# To the GPU and back for the backgrounds, and once more for the search.
	assert model.n_moves == 4


def test_greedy_marginalize_packed_alphabet():
	X = random_one_hot((1, 4, 30), random_state=0)
	X = PackedSequence.from_one_hot(X, alphabet=('T', 'G', 'C', 'A'))
	model = FlattenDense(seq_len=30)
	y = torch.zeros(1, 3)

	with pytest.raises(ValueError, match="alphabet"):
		greedy_marginalize(model, X, y, ["ACGG"], max_iter=1, device='cpu')

	X_hat = greedy_marginalize(model, X, y, ["ACGG"], max_iter=1, device='cpu',
		alphabet=['T', 'G', 'C', 'A'])
	assert X_hat.alphabet == ('T', 'G', 'C', 'A')

	# T in a motif is the U of an RNA sequence.
	X = PackedSequence.from_one_hot(X.to_one_hot(), alphabet="ACGU")
	X_hat = greedy_marginalize(model, X, y, ["ACGT"], max_iter=1, device='cpu')
	assert X_hat.alphabet == ('A', 'C', 'G', 'U')
