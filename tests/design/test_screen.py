# test_screen.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import numpy
import warnings
import torch
import pytest

from tangermeme.utils import random_one_hot
from tangermeme.predict import predict
from tangermeme.design import screen
from ..toy_models import Conv
from ..toy_models import SumModel
from ..toy_models import SmallDeepSEA
from numpy.testing import assert_raises
from numpy.testing import assert_array_almost_equal


torch.manual_seed(0)
torch.use_deterministic_algorithms(True, warn_only=True)


def _draw_ones(shape, random_state):
	"""Draw sequences whose sum is the seed plus one."""

	X = torch.zeros(shape, dtype=torch.int8)
	X[:, 0, :random_state+1] = 1
	return X


###


def test_screen(device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [10]

	X_hat = screen(model, (4, 100), y, device=device, max_iter=1, random_state=0)

	assert X_hat.shape == (1, 4, 100)
	assert X_hat.dtype == torch.int8
	assert X_hat.sum(dim=1).min() == 1
	assert all(torch.unique(X_hat) == torch.tensor([0, 1], dtype=torch.int8))

	assert_array_almost_equal(X_hat[:, :, :20], [
		[[1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0],
         [0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1],
         [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0],
         [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]]
	])

	y_hat = predict(model, X_hat, device=device)

	assert_array_almost_equal(y_hat, [[-0.054611]])

	##

	X_hat = screen(model, (4, 100), y, device=device, max_iter=10, random_state=0)

	assert X_hat.shape == (1, 4, 100)
	assert X_hat.dtype == torch.int8
	assert all(torch.unique(X_hat) == torch.tensor([0, 1], dtype=torch.int8))

	assert_array_almost_equal(X_hat[:, :, :20], [
		[[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
         [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0],
         [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1]]
	])

	y_hat = predict(model, X_hat, device=device)

	assert_array_almost_equal(y_hat, [[-0.03848]])


def test_screen_summodel(device):
	torch.manual_seed(0)
	model = SumModel()
	y = [10, 0, 0, 0]

	X_hat = screen(model, (4, 10), y, device=device, max_iter=25, random_state=0)

	assert X_hat.shape == (1, 4, 10)
	assert X_hat.dtype == torch.int8
	assert all(torch.unique(X_hat) == torch.tensor([0, 1], dtype=torch.int8))

	assert_array_almost_equal(X_hat[:, :, :20], [
		[[0, 1, 1, 1, 1, 1, 1, 0, 0, 1],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 1, 1, 0]]
	])

	y_hat = predict(model, X_hat, device=device)

	assert_array_almost_equal(y_hat, [[7., 0., 1., 2.]])


def test_screen_n_best(device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [10]
	
	X_hat = screen(model, (4, 100), y, device=device, n_best=7, 
		max_iter=10, random_state=0)

	assert X_hat.shape == (7, 4, 100)
	assert X_hat.dtype == torch.int8
	assert all(torch.unique(X_hat) == torch.tensor([0, 1], dtype=torch.int8))

	assert_array_almost_equal(X_hat[:3, :, :10], [
		[[0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
         [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 1, 0, 1, 0, 1],
         [1, 0, 0, 0, 1, 0, 0, 0, 1, 0]],

        [[0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
         [1, 0, 0, 0, 0, 0, 0, 1, 0, 0],
         [0, 1, 0, 0, 0, 0, 1, 0, 0, 0],
         [0, 0, 1, 0, 1, 1, 0, 0, 1, 1]],

        [[1, 0, 0, 0, 0, 0, 1, 0, 0, 1],
         [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 1, 0, 1, 0, 0],
         [0, 0, 1, 1, 1, 0, 0, 0, 1, 0]]])

	y_hat = predict(model, X_hat, device=device)

	assert_array_almost_equal(y_hat, [
		[-0.0385],
        [-0.0439],
        [-0.0454],
        [-0.0457],
        [-0.0466],
        [-0.0496],
        [-0.0510]
	], 4)


def test_screen_no_y(device):
	torch.manual_seed(0)
	model = SmallDeepSEA()

	X_hat = screen(model, (4, 100), device=device, random_state=0, max_iter=15)
	y_hat = predict(model, X_hat, device=device)

	assert_array_almost_equal(y_hat, [[-0.03848]])

	# Iteration i draws its sequences with random_state + i.
	X = torch.cat([random_one_hot((32, 4, 100), random_state=i)
		for i in range(15)])
	y = predict(model, X, device=device)
	assert torch.equal(X_hat[0], X[y[:, 0].argmax()])


def test_screen_no_y_ignores_tol(device):
	# SumModel's outputs are positive, so their negation is below any
	# positive tol from the first iteration.
	X_hat = screen(SumModel(), (1, 10), device=device, random_state=0,
		max_iter=3, func=_draw_ones)
	y_hat = predict(SumModel(), X_hat, device=device)

	assert_array_almost_equal(y_hat, [[3]])


def test_screen_no_y_3d_output(device):
	torch.manual_seed(0)
	model = Conv()

	X_hat = screen(model, (4, 20), device=device, random_state=0, max_iter=2,
		n_best=3)

	X = torch.cat([random_one_hot((32, 4, 20), random_state=i)
		for i in range(2)])
	y = predict(model, X, device=device).mean(dim=(1, 2))
	assert torch.equal(X_hat, X[y.argsort(descending=True)[:3]])


def test_screen_3d_output(device):
	torch.manual_seed(0)
	model = Conv()

	X = random_one_hot((32, 4, 20), random_state=0)
	y = predict(model, X, device=device)

	X_hat = screen(model, (4, 20), y[7:8], device=device, random_state=0,
		max_iter=1)
	assert torch.equal(X_hat[0], X[7])


def test_screen_ties(device):
	# Every sequence has the same loss, and the first ones drawn are kept.
	X_hat = screen(SumModel(), (4, 10), [0, 0, 0, 0], device=device,
		random_state=0, max_iter=2, n_best=3,
		loss=lambda y, y_hat: torch.zeros_like(y_hat))

	X = random_one_hot((32, 4, 10), random_state=0)
	assert torch.equal(X_hat, X[:3])


def test_screen_n_best_exceeds_drawn(device):
	torch.manual_seed(0)
	model = SmallDeepSEA()

	# max_iter ends the screen first, so everything drawn is returned.
	X_hat = screen(model, (4, 100), [10], device=device, random_state=0,
		batch_size=4, max_iter=2, n_best=10)
	assert X_hat.shape == (8, 4, 100)

	y_hat = predict(model, X_hat, device=device)
	assert (y_hat[:-1] >= y_hat[1:]).all()

	# tol does not end the screen before n_best sequences are held.
	X_hat = screen(model, (4, 100), [10], device=device, random_state=0,
		batch_size=4, tol=1e6, n_best=10)
	assert X_hat.shape == (10, 4, 100)


def test_screen_random_state_object(device):
	torch.manual_seed(0)
	model = SmallDeepSEA()

	X_hat = screen(model, (4, 100), [10], device=device, max_iter=3,
		random_state=numpy.random.RandomState(0))

	random_state = numpy.random.RandomState(0)
	X = torch.cat([random_one_hot((32, 4, 100), random_state=random_state)
		for _ in range(3)])
	y = predict(model, X, device=device)
	assert torch.equal(X_hat[0], X[y[:, 0].argmax()])


@pytest.mark.parametrize("kwargs", [
	dict(max_iter=10, random_state=0, func=lambda shape, random_state:
		random_one_hot(shape, probs=[1.0, 0.0, 0.0, 0.0])),
	dict(max_iter=1, additional_func_kwargs={'probs': [1, 0, 0, 0]})
], ids=["func", "additional_func_kwargs"])
def test_screen_custom_func(kwargs, device):
	# Both draw only all-A sequences.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [10]
	
	X_hat = screen(model, (4, 100), y, device=device, **kwargs)

	assert X_hat.shape == (1, 4, 100)
	assert X_hat.dtype == torch.int8
	assert all(torch.unique(X_hat) == torch.tensor([0, 1], dtype=torch.int8))

	assert_array_almost_equal(X_hat[:, :, :20], [
		[[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
	])

	y_hat = predict(model, X_hat, device=device)

	assert_array_almost_equal(y_hat, [[-0.0841]], 4)


def test_screen_raises(device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = [[0.5]]
	
	assert_raises(ValueError, screen, model, (1, 4, 100), y, device=device)
	assert_raises(ValueError, screen, model, (100,), y, device=device)


def test_screen_packed(device):
	import functools
	from tangermeme.utils import PackedSequence

	torch.manual_seed(0)
	model = SmallDeepSEA()
	X_hat = screen(model, (4, 100), [10], device=device, max_iter=2, n_best=3,
		random_state=0)
	X_hat_packed = screen(model, (4, 100), [10], device=device, max_iter=2,
		n_best=3, random_state=0, func=functools.partial(random_one_hot,
		return_packed=True))

	assert isinstance(X_hat_packed, PackedSequence)
	assert torch.equal(X_hat_packed.to_one_hot(), X_hat)


def test_screen_one_target_does_not_warn():
	"""One target for the whole batch is compared with every prediction
	without torch's warning that the two shapes differ, and gives the same
	sequences as the target repeated for each of them."""

	torch.manual_seed(0)
	model = SmallDeepSEA()
	y = torch.ones(1, 1)
	kwargs = dict(max_iter=2, batch_size=8, n_best=3, random_state=0,
		device='cpu')

	with warnings.catch_warnings():
		warnings.simplefilter("error")
		X_hat = screen(model, (4, 100), y, **kwargs)

	assert torch.equal(X_hat, screen(model, (4, 100), y.repeat(8, 1), **kwargs))
