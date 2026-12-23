# test_annotations.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import functools

import torch
import pytest

from tangermeme.ablate import ablate
from tangermeme.ablate import ablate_annotations
from tangermeme.deep_lift_shap import deep_lift_shap
from tangermeme.marginalize import marginalize
from tangermeme.marginalize import marginalize_annotations
from tangermeme.predict import predict
from tangermeme.space import space
from tangermeme.utils import random_one_hot

from .toy_models import FlattenDense

from numpy.testing import assert_array_almost_equal


torch.manual_seed(0)
torch.use_deterministic_algorithms(True, warn_only=True)


class Recorder(torch.nn.Module):
	"""A FlattenDense that records the size of each batch it is given and how
	many times it changes device."""

	def __init__(self):
		super(Recorder, self).__init__()
		self.model = FlattenDense(n_outputs=1)
		self.batches = []
		self.n_moves = 0

	def to(self, *args, **kwargs):
		before = self.model.dense.weight.device
		super(Recorder, self).to(*args, **kwargs)
		self.n_moves += self.model.dense.weight.device != before
		return self

	def forward(self, X, alpha=0):
		self.batches.append(len(X))
		return self.model(X, alpha)


@pytest.fixture
def X():
	return random_one_hot((6, 4, 100), random_state=0)


@pytest.fixture
def annotations():
	return torch.tensor([[0, 10, 20], [3, 40, 50], [3, 60, 80], [0, 5, 9],
		[5, 0, 100]])


###


def test_ablate_annotations_predicts_each_example_once(X, annotations):
	torch.manual_seed(0)
	model = Recorder()

	ablate_annotations(model, X, annotations, n=3, device="cpu")
	assert model.batches == [1, 3, 1, 3, 3, 3, 1, 3]


def test_marginalize_annotations_predicts_backgrounds_once(X, annotations):
	torch.manual_seed(0)
	model = Recorder()

	marginalize_annotations(model, X, X[:2], annotations, device="cpu")
	assert model.batches == [2, 2, 2, 2, 2, 2]


def test_annotations_share_batches(X, annotations, cuda_device):
	torch.manual_seed(0)
	model = Recorder()
	alpha = torch.arange(6.0).unsqueeze(1)

	y = ablate_annotations(model, X, annotations, n=3, args=(alpha,),
		batch_size=5, random_state=0, device=cuda_device)
	assert model.batches == [3, 5, 5, 5]

	for i, (idx, start, end) in enumerate(annotations):
		yb, ya = ablate(model, X[idx:idx+1], start, end, n=3,
			args=(alpha[idx:idx+1],), random_state=0, device=cuda_device)
		assert_array_almost_equal(y.y_befores[i], yb, 4)
		assert_array_almost_equal(y.y_afters[i], ya, 4)

	model.batches = []
	y = marginalize_annotations(model, X, X[:2], annotations, args=(alpha[:2],),
		batch_size=5, device=cuda_device)
	assert model.batches == [2, 5, 5]

	for i, (idx, start, end) in enumerate(annotations):
		yb, ya = marginalize(model, X[:2], X[idx:idx+1, :, start:end],
			args=(alpha[:2],), device=cuda_device)
		assert_array_almost_equal(y.y_befores[i], yb, 4)
		assert_array_almost_equal(y.y_afters[i], ya, 4)


def test_annotations_chunks(X, cuda_device):
	# More sequences than are held at once: 40 annotations of 3 shuffles, with
	# 32 sequences collected at a time.
	torch.manual_seed(0)
	model = Recorder()
	annotations = torch.tensor([[i % 6, i, i + 20] for i in range(40)])

	y = ablate_annotations(model, X, annotations, n=3, batch_size=2,
		random_state=0, device=cuda_device)
	for i, (idx, start, end) in enumerate(annotations):
		yb, ya = ablate(model, X[idx:idx+1], start, end, n=3, random_state=0,
			device=cuda_device)
		assert_array_almost_equal(y.y_befores[i], yb, 4)
		assert_array_almost_equal(y.y_afters[i], ya, 4)


def test_annotations_post_processing_sees_one_annotation(X, annotations,
	device):
	# A function applied to each batch of predictions can depend on the rest of
	# the batch, so annotations do not share batches when there is one.
	torch.manual_seed(0)
	model = Recorder()
	kwargs = dict(n=3, random_state=0, device=device,
		additional_func_kwargs={"func": lambda y: y - y.mean(dim=0)})

	y = ablate_annotations(model, X, annotations, **kwargs)
	for i, (idx, start, end) in enumerate(annotations):
		ya = ablate(model, X[idx:idx+1], start, end, **kwargs).y_after
		assert_array_almost_equal(y.y_afters[i], ya, 4)


@pytest.mark.parametrize("func", [predict, deep_lift_shap,
	functools.partial(predict, batch_size=4)])
def test_model_moves_once(X, annotations, func, cuda_device):
	torch.manual_seed(0)
	model = Recorder()
	kwargs = dict(func=func, device=cuda_device)

	for fn in (lambda: ablate_annotations(model, X, annotations, n=3, **kwargs),
		lambda: marginalize_annotations(model, X, X[:2], annotations, **kwargs),
		lambda: space(model, X, ["ACG", "TTG"], [[1], [2], [3]], **kwargs)):
		model.n_moves = 0
		fn()
		assert model.n_moves == 2
		assert model.model.dense.weight.device.type == "cpu"


def test_model_untouched_for_other_funcs(X, annotations):
	# A function of the user's is given the model as it is.
	model = Recorder().train()

	def func(model_, X, args=None, device=None):
		assert model_.training
		assert model_.model.dense.weight.device.type == "cpu"
		return X.sum(dim=-1)

	ablate_annotations(model, X, annotations, n=3, func=func)
	marginalize_annotations(model, X, X[:2], annotations, func=func)
	space(model, X, ["ACG", "TTG"], [[1], [2]], func=func)
	assert model.n_moves == 0


def test_ablate_annotations_rejects_example_outside_X(X):
	torch.manual_seed(0)
	model = Recorder()

	with pytest.raises(ValueError):
		ablate_annotations(model, X, torch.tensor([[0, 5, 9], [6, 5, 9]]))
