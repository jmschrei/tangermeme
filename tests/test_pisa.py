# test_pisa.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import torch
torch.use_deterministic_algorithms(True, warn_only=True)
torch.manual_seed(0)


import pytest
import warnings

from tangermeme.utils import one_hot_encode
from tangermeme.utils import random_one_hot
from tangermeme.utils import PackedSequence

from tangermeme.ersatz import substitute
from tangermeme.ersatz import shuffle
from tangermeme.ersatz import dinucleotide_shuffle

from tangermeme.deep_lift_shap import deep_lift_shap
from tangermeme.deep_lift_shap import hypothetical_attributions
from tangermeme.deep_lift_shap import integrated_gradients_op

from tangermeme.pisa import pisa

from .toy_models import SumModel
from .toy_models import ConvBilinear
from .toy_models import ConvRNN
from .toy_models import ConvRuleSeq
from .toy_models import SharedRuleSeq
from .toy_models import TransformerBlock
from .toy_models import FlattenDense
from .toy_models import Conv1
from .toy_models import Scatter
from .toy_models import ConvDense
from .toy_models import ConvPoolDense
from .toy_models import SmallDeepSEA
from ._packed import MixedReferences
from ._packed import soft_references

from numpy.testing import assert_raises
from numpy.testing import assert_array_almost_equal


@pytest.fixture
def X():
	X_ = random_one_hot((2, 4, 100), random_state=0).type(torch.float32)
	X_ = substitute(X_, "ACGTACGT")
	return X_


@pytest.fixture
def references(X):
	return shuffle(X, n=5, random_state=0)


class LambdaWrapper(torch.nn.Module):
	"""Wrapper that runs a given forward function instead of the default.

	Several of the classes in toy_models.py return multiple outputs but the
	attributions from deep_lift_shap require that there's only one output per
	example to explain. This class helps overcome the issues with having
	multiple outputs by slicing out the output we're interested in.


	Parameters
	----------
	model: torch.nn.Module
		A PyTorch model that we want to use.

	forward: function
		A function that takes in a model and a batch of sequences and returns
		some output. Usually this is just running the forward function of the
		model and then slicing out an output.
	"""

	def __init__(self, model, forward):
		super(LambdaWrapper, self).__init__()
		self.model = model
		self._forward = forward

	def forward(self, X, *args):
		return self._forward(self.model, X, *args)


def test_pisa(X, device):
	torch.manual_seed(0)
	model = Conv1()

	X = X[:, :, :15]
	X_attr = pisa(model, X, device=device, n_shuffles=3, 
		random_state=0, batch_size=4)

	assert X_attr.shape == (2, 9, 4, 15)
	assert X_attr.dtype == torch.float32
	
	assert_array_almost_equal(X_attr[:, :2, :, :5], [
		[[[ 0.0000,  0.0000, -0.0000,  0.0103, -0.0000],
          [-0.0000,  0.0000,  0.0339, -0.0000, -0.0000],
          [ 0.0000,  0.0000,  0.0000, -0.0000,  0.0000],
          [ 0.0000,  0.0000, -0.0000, -0.0000,  0.0000]],

         [[ 0.0000, -0.0000,  0.0000,  0.0187,  0.0000],
          [ 0.0000, -0.0000,  0.0202,  0.0000, -0.0000],
          [ 0.0000,  0.0000,  0.0000,  0.0000, -0.0000],
          [ 0.0000,  0.0000, -0.0000, -0.0000,  0.0000]]],


        [[[ 0.0000,  0.0000,  0.0000,  0.0000, -0.0656],
          [ 0.0000, -0.0000,  0.0000, -0.0000, -0.0000],
          [ 0.0000,  0.0000,  0.0000, -0.0000,  0.0000],
          [ 0.0000, -0.0000, -0.0000, -0.0103,  0.0000]],

         [[ 0.0000, -0.0000,  0.0000,  0.0000,  0.0207],
          [ 0.0000, -0.0000, -0.0000,  0.0000, -0.0000],
          [ 0.0000,  0.0000, -0.0000,  0.0000, -0.0000],
          [ 0.0000, -0.0000, -0.0000, -0.0187, -0.0000]]]], 4)


def test_pisa_deep_lift_shap(X, device):
	torch.manual_seed(0)
	model = Conv1()

	references = dinucleotide_shuffle(X, n=3)

	X_attr0 = pisa(model, X, device=device, references=references)
	X_attr1 = deep_lift_shap(model, X, device=device, references=references, 
		target=0)
	X_attr2 = deep_lift_shap(model, X, device=device, references=references,
		target=28)
	X_attr3 = deep_lift_shap(model, X, device=device, references=references,
		target=-1)

	assert_array_almost_equal(X_attr0[:, 0], X_attr1)
	assert_array_almost_equal(X_attr0[:, 28], X_attr2)
	assert_array_almost_equal(X_attr0[:, -1], X_attr3)


def test_pisa_convergence(X, device):
	# fp32 attribution residuals on CUDA are a few orders of magnitude larger
	# than on CPU, so the convergence threshold is loosened for the cuda pass.
	threshold = 1e-7 if device == "cpu" else 1e-4
	torch.manual_seed(0)
	model = SmallDeepSEA()

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		pisa(model, X, device=device, n_shuffles=3, random_state=0,
			warning_threshold=threshold)

		assert_raises(RuntimeWarning, pisa, model, X,
			device=device, n_shuffles=3, random_state=0, warning_threshold=1e-10)


def test_pisa_hypothetical(X, device):
	torch.manual_seed(0)
	model = Conv1()

	X_attr = pisa(model, X, hypothetical=True, device=device, 
		random_state=0)

	assert X_attr.shape == (2, 94, 4, 100)
	assert X_attr.dtype == torch.float32

	assert_array_almost_equal(X_attr[:, :3, :, :4], [
		[[[ 0.0000,  0.0482,  0.0029,  0.0731],
          [-0.0195,  0.0110,  0.0487, -0.0715],
          [ 0.0362,  0.0216,  0.0686, -0.1113],
          [ 0.0155, -0.0496, -0.0531,  0.0421]],

         [[ 0.0000, -0.0023,  0.0568, -0.0045],
          [ 0.0000, -0.0218,  0.0196,  0.0412],
          [ 0.0000,  0.0340,  0.0302,  0.0612],
          [ 0.0000,  0.0132, -0.0411, -0.0605]],

         [[ 0.0000,  0.0000, -0.0103,  0.0426],
          [ 0.0000,  0.0000, -0.0298,  0.0055],
          [ 0.0000,  0.0000,  0.0259,  0.0160],
          [ 0.0000,  0.0000,  0.0052, -0.0552]]],


        [[[ 0.0195,  0.0344,  0.0001,  0.1124],
          [ 0.0000, -0.0028,  0.0459, -0.0322],
          [ 0.0557,  0.0077,  0.0658, -0.0720],
          [ 0.0350, -0.0635, -0.0559,  0.0814]],

         [[ 0.0000, -0.0221,  0.0519, -0.0224],
          [ 0.0000, -0.0416,  0.0147,  0.0233],
          [ 0.0000,  0.0141,  0.0253,  0.0432],
          [ 0.0000, -0.0066, -0.0459, -0.0784]],

         [[ 0.0000,  0.0000, -0.0095,  0.0420],
          [ 0.0000,  0.0000, -0.0290,  0.0049],
          [ 0.0000,  0.0000,  0.0267,  0.0154],
          [ 0.0000,  0.0000,  0.0059, -0.0558]]]
	], 4)


def test_pisa_independence(device):
	X_ = random_one_hot((12, 4, 25), random_state=0).type(torch.float32)
	X = substitute(X_, "ACGTACGT")

	torch.manual_seed(0)
	model = Conv1()

	X_attr = pisa(model, X, device=device, random_state=0)
	X_attr0 = pisa(model, X[0:1], device=device, random_state=0)
	X_attr1 = pisa(model, X[5:6], device=device, random_state=0)
	X_attr2 = pisa(model, X[8:10], device=device, random_state=0)
	X_attr3 = pisa(model, X[0:10], device=device, random_state=0)

	assert_array_almost_equal(X_attr[0:1], X_attr0)
	assert_array_almost_equal(X_attr[5:6], X_attr1)
	assert_array_almost_equal(X_attr[8:10], X_attr2)
	assert_array_almost_equal(X_attr[0:10], X_attr3)

	assert_raises(AssertionError, assert_array_almost_equal, X_attr0, X_attr1)
	assert_raises(AssertionError, assert_array_almost_equal, X_attr2, 
		X_attr3[:2])


def test_pisa_random_state(X, device):
	torch.manual_seed(0)
	model = Conv1()

	X_attr0 = pisa(model, X, device=device, random_state=0)
	X_attr1 = pisa(model, X, device=device, random_state=1)
	X_attr2 = pisa(model, X, device=device, random_state=2)

	assert_raises(AssertionError, assert_array_almost_equal, X_attr0, X_attr1)
	assert_raises(AssertionError, assert_array_almost_equal, X_attr0, X_attr2)


def test_pisa_reference_tensor(X, device):
	torch.manual_seed(0)
	model = Conv1()

	references = shuffle(X, n=20, random_state=0)

	X_attr0 = pisa(model, X, references=references, device=device, random_state=0)
	X_attr1 = pisa(model, X, references=references, device=device, random_state=1)
	X_attr2 = pisa(model, X, references=references, device=device, random_state=2)

	assert_array_almost_equal(X_attr0, X_attr1)
	assert_array_almost_equal(X_attr0, X_attr2)


def test_pisa_batch_size(X, device):
	torch.manual_seed(0)
	model = Conv1()
	X = X[:1, :, :15]

	X_attr0 = pisa(model, X, device=device, random_state=0, n_shuffles=3)
	X_attr1 = pisa(model, X, batch_size=1, device=device, random_state=0, n_shuffles=3)
	X_attr2 = pisa(model, X, batch_size=1000, device=device, random_state=0, n_shuffles=3)

	assert_array_almost_equal(X_attr0, X_attr1)
	assert_array_almost_equal(X_attr0, X_attr2)


def test_pisa_n_shuffles(X, device):
	torch.manual_seed(0)
	model = Conv1()

	X = X[:, :, :30]

	X_attr0 = pisa(model, X, n_shuffles=1, device=device, 
		random_state=0)
	X_attr1 = pisa(model, X, n_shuffles=1, batch_size=1, device=device, 
		random_state=0)
	X_attr2 = pisa(model, X, n_shuffles=30, batch_size=1000, 
		device=device, random_state=2)
	X_attr3 = pisa(model, X, n_shuffles=30, batch_size=1, 
		device=device, random_state=2)

	assert_array_almost_equal(X_attr0, X_attr1)
	assert_array_almost_equal(X_attr2, X_attr3)
	assert_raises(AssertionError, assert_array_almost_equal, X_attr0, X_attr3)


def test_pisa_shuffle_ordering(X, device):
	torch.manual_seed(0)
	model = Conv1()
	X = X[:1]

	references = dinucleotide_shuffle(X, n=1, random_state=0)

	X_attr0 = pisa(model, X, n_shuffles=1, device=device, random_state=0)
	X_attr1 = pisa(model, X, device=device, references=references)

	assert_array_almost_equal(X_attr0, X_attr1)


def test_pisa_raw_output(X, device):
	if device == "cuda":
		pytest.skip("pisa(raw_outputs=True) currently returns tensors on the "
			"input device instead of CPU; see library TODO")
	torch.manual_seed(0)
	model = Conv1()

	X_attr0, refs = pisa(model, X, device=device, raw_outputs=True, 
		random_state=0, return_references=True)
	X_attr1 = pisa(model, X, device=device, random_state=0)

	assert refs.shape == (2, 20, 4, 100)
	assert X_attr0.shape == (2, 20, 94, 4, 100)
	assert X_attr1.shape == (2, 94, 4, 100)

	assert_array_almost_equal(X_attr0[:, :2, :3, :, :3], [
		[[[[ 0.0054,  0.0253,  0.0155],
           [-0.0141, -0.0119,  0.0612],
           [ 0.0417, -0.0013,  0.0811],
           [ 0.0209, -0.0726, -0.0406]],

          [[ 0.0000,  0.0054,  0.0253],
           [ 0.0000, -0.0141, -0.0119],
           [ 0.0000,  0.0417, -0.0013],
           [ 0.0000,  0.0209, -0.0726]],

          [[ 0.0000,  0.0000,  0.0054],
           [ 0.0000,  0.0000, -0.0141],
           [ 0.0000,  0.0000,  0.0417],
           [ 0.0000,  0.0000,  0.0209]]],


         [[[ 0.0054,  0.0253,  0.0155],
           [-0.0141, -0.0119,  0.0612],
           [ 0.0417, -0.0013,  0.0811],
           [ 0.0209, -0.0726, -0.0406]],

          [[ 0.0000,  0.0054,  0.0253],
           [ 0.0000, -0.0141, -0.0119],
           [ 0.0000,  0.0417, -0.0013],
           [ 0.0000,  0.0209, -0.0726]],

          [[ 0.0000,  0.0000,  0.0054],
           [ 0.0000,  0.0000, -0.0141],
           [ 0.0000,  0.0000,  0.0417],
           [ 0.0000,  0.0000,  0.0209]]]],



        [[[[ 0.0054,  0.0253,  0.0155],
           [-0.0141, -0.0119,  0.0612],
           [ 0.0417, -0.0013,  0.0811],
           [ 0.0209, -0.0726, -0.0406]],

          [[ 0.0000,  0.0054,  0.0253],
           [ 0.0000, -0.0141, -0.0119],
           [ 0.0000,  0.0417, -0.0013],
           [ 0.0000,  0.0209, -0.0726]],

          [[ 0.0000,  0.0000,  0.0054],
           [ 0.0000,  0.0000, -0.0141],
           [ 0.0000,  0.0000,  0.0417],
           [ 0.0000,  0.0000,  0.0209]]],


         [[[ 0.0054,  0.0253,  0.0155],
           [-0.0141, -0.0119,  0.0612],
           [ 0.0417, -0.0013,  0.0811],
           [ 0.0209, -0.0726, -0.0406]],

          [[ 0.0000,  0.0054,  0.0253],
           [ 0.0000, -0.0141, -0.0119],
           [ 0.0000,  0.0417, -0.0013],
           [ 0.0000,  0.0209, -0.0726]],

          [[ 0.0000,  0.0000,  0.0054],
           [ 0.0000,  0.0000, -0.0141],
           [ 0.0000,  0.0000,  0.0417],
           [ 0.0000,  0.0000,  0.0209]]]]
	], 4)

	X_attr2 = hypothetical_attributions(
		(X_attr0.reshape(-1, 4, 100),), 
		(X.repeat_interleave(20*94, dim=0),), 
		(refs.reshape(-1, 4, 100).repeat_interleave(94, dim=0),)
	)[0]

	X_attr2 = X_attr2.reshape(X.shape[0], 20, 94, 4, 100)
	X_attr2 = torch.mean(X_attr2 * X.unsqueeze(1).unsqueeze(1), dim=1)

	assert_array_almost_equal(X_attr2, X_attr1, 4)


def test_pisa_return_references(X, device):
	if device == "cuda":
		pytest.skip("pisa(return_references=True) currently returns references "
			"on the input device instead of CPU; see library TODO")
	torch.manual_seed(0)
	model = Conv1()

	attr, refs = pisa(model, X, n_shuffles=1, return_references=True,
		device=device, random_state=0)

	assert attr.shape == (2, 94, 4, 100)
	assert refs.shape == (2, 1, 4, 100)
	assert refs.dtype == torch.float32
	assert refs[:, 0].sum(dim=1).max() == 1

	assert_array_almost_equal(refs[:4, :, :, :10], [
		[[[1., 0., 0., 0., 0., 0., 0., 0., 1., 0.],
          [0., 1., 0., 0., 1., 0., 0., 0., 0., 0.],
          [0., 0., 1., 0., 0., 0., 0., 0., 0., 1.],
          [0., 0., 0., 1., 0., 1., 1., 1., 0., 0.]]],

        [[[0., 0., 0., 1., 1., 0., 0., 0., 1., 0.],
          [1., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
          [0., 0., 0., 0., 0., 0., 1., 0., 0., 0.],
          [0., 1., 1., 0., 0., 1., 0., 1., 0., 1.]]]])


	_, refs2 = pisa(model, X, n_shuffles=3, return_references=True,
		device=device, random_state=0)

	assert_array_almost_equal(refs, refs2[:, 0:1])


def test_pisa_args(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	alpha = torch.randn(16, 1)
	beta = torch.randn(16, 1)

	X_attr0 = pisa(model, X, device=device, random_state=0)[:, 0]
	X_attr1 = pisa(model, X, args=(alpha,), device=device, 
		random_state=0)[:, 0]
	X_attr2 = pisa(model, X, args=(alpha, beta), device=device, 
		random_state=0)[:, 0]

	assert X.shape == X_attr0.shape
	assert X.shape == X_attr1.shape
	assert X.shape == X_attr2.shape

	assert_array_almost_equal(X_attr0, X_attr1)
	assert_raises(AssertionError, assert_array_almost_equal, X_attr0, X_attr2)

	# Pinned with args reaching every shuffle; they were once dropped after
	# the first.
	assert_array_almost_equal(X_attr2[:2, :, :10], [
		[[ 0.0000,  0.0000, -0.0000, -0.0205, -0.0000,  0.0000,  0.0000,
           0.0000, -0.0000,  0.0000],
         [ 0.0000,  0.0000,  0.0078,  0.0000, -0.0000,  0.0000, -0.0000,
          -0.0000, -0.0079,  0.0000],
         [ 0.0000,  0.0000, -0.0000, -0.0000, -0.0000,  0.0000, -0.0000,
           0.0000,  0.0000,  0.0000],
         [-0.0000, -0.0157,  0.0000,  0.0000,  0.0241, -0.0329,  0.0196,
           0.0049,  0.0000, -0.0084]],

        [[ 0.0000,  0.0000,  0.0113,  0.0000,  0.0098, -0.0000, -0.0111,
          -0.0000,  0.0000, -0.0105],
         [ 0.0000, -0.0000, -0.0000, -0.0000,  0.0000, -0.0000,  0.0000,
           0.0000,  0.0000, -0.0000],
         [ 0.0000, -0.0044,  0.0000,  0.0000,  0.0000, -0.0422,  0.0000,
          -0.0000, -0.0000, -0.0000],
         [ 0.0000,  0.0000, -0.0000, -0.0336, -0.0000,  0.0000, -0.0000,
           0.0006, -0.0094,  0.0000]]
	], 4)


def test_pisa_args_preserved_across_shuffles(X, device):
	# Args used to be dropped after the first shuffle, so a forward that
	# requires one raised TypeError; n_shuffles=2 reaches the second shuffle.

	class RequiresArg(torch.nn.Module):
		def __init__(self):
			super().__init__()
			self.dense = torch.nn.Linear(100 * 4, 1)

		def forward(self, X, alpha):
			return self.dense(X.reshape(X.shape[0], -1)) + alpha

	torch.manual_seed(0)
	model = RequiresArg()
	alpha = torch.randn(X.shape[0], 1)

	X_attr = pisa(model, X, args=(alpha,), n_shuffles=2, device=device,
		random_state=0)

	assert X_attr.shape == (X.shape[0], 1, X.shape[1], X.shape[2])


def test_pisa_args_batch_axis(X, references, device):
	"""Each argument reaches the model with the batch axis of `X_`.

	An argument of shape `(n, 3)` used to reach the model as `(6,)`, so a
	model adding it to a `(batch_size, 3)` output raised a RuntimeError.
	"""

	torch.manual_seed(0)
	model = FlattenDense(n_outputs=3)
	alpha = torch.randn(X.shape[0], 3)
	beta = torch.randn(X.shape[0], 3)

	X_attr = pisa(model, X, args=(alpha, beta), references=references,
		device=device)
	assert X_attr.shape == (X.shape[0], 3, X.shape[1], X.shape[2])

	for k in range(3):
		X_attr_k = deep_lift_shap(model, X, args=(alpha, beta), target=k,
			references=references, device=device)
		assert_array_almost_equal(X_attr[:, k], X_attr_k)


def test_pisa_args_one_dimensional(X, references, device):
	"""An argument of shape `(n,)` reaches the model as `(batch_size,)`.

	`a[i]` made it a zero-dimensional tensor, which `torch.cat` rejects.
	"""

	torch.manual_seed(0)
	model = LambdaWrapper(FlattenDense(n_outputs=3), lambda model, X, alpha:
		model(X) * alpha[:, None])
	alpha = torch.randn(X.shape[0])

	X_attr = pisa(model, X, args=(alpha,), references=references,
		device=device)
	assert X_attr.shape == (X.shape[0], 3, X.shape[1], X.shape[2])

	for k in range(3):
		X_attr_k = deep_lift_shap(model, X, args=(alpha,), target=k,
			references=references, device=device)
		assert_array_almost_equal(X_attr[:, k], X_attr_k)


def test_pisa_preserves_model_state(X, device):
	# SmallDeepSEA's ReLUs and pools get hooks, which must not outlive the call.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	model.train()
	orig_device = next(model.parameters()).device

	pisa(model, X, n_shuffles=2, device=device, random_state=0)

	assert model.training, "training mode was not restored"
	assert next(model.parameters()).device == orig_device, \
		"device was not restored"
	for module in model.modules():
		assert not hasattr(module, "_NON_LINEAR_OPS"), \
			"_NON_LINEAR_OPS attribute leaked onto module"
		assert not hasattr(module, "_dls_handles")
		assert len(module._forward_hooks) == 0
		assert len(module._backward_hooks) == 0


@pytest.mark.parametrize("cls", [torch.nn.LSTM, torch.nn.GRU])
def test_pisa_rnn(X, references, device, cls):
	torch.manual_seed(0)
	model = ConvRNN(cls)

	# No rule covers an RNN, so the deltas are large. A `batch_size` of 1 runs
	# several backward passes over one forward pass.
	with warnings.catch_warnings():
		warnings.simplefilter("ignore", category=RuntimeWarning)
		X_attr = pisa(model, X, references=references, batch_size=1,
			device=device)
		X_attr_cpu = pisa(model, X, references=references, device="cpu")

	assert_array_almost_equal(X_attr, X_attr_cpu, 4)


def test_pisa_cleans_up_hooks_on_exception(X, device):
	class Boom(torch.nn.Module):
		def __init__(self):
			super().__init__()
			self.dense = torch.nn.Linear(100 * 4, 1)

		def forward(self, X):
			raise RuntimeError("intentional boom")

	model = Boom()

	with pytest.raises(RuntimeError):
		pisa(model, X, n_shuffles=1, device=device, random_state=0)

	for module in model.modules():
		assert not hasattr(module, "_NON_LINEAR_OPS"), \
			"_NON_LINEAR_OPS leaked after exception"


def test_pisa_raises(references, device):
	X_ = random_one_hot((16, 4, 100), random_state=0).type(torch.float32)
	X = substitute(X_, "ACGTACGT")
	
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	alpha = torch.randn(16, 1)
	beta = torch.randn(16, 1)

	assert_raises(ValueError, pisa, model, X[0], device=device)
	assert_raises(ValueError, pisa, model, X.unsqueeze(1), 
		device=device)
	assert_raises(RuntimeError, pisa, model, X, n_shuffles=0, 
		device=device)

	assert_raises(IndexError, pisa, model, X, args=(alpha[:10],),
		device=device)
	assert_raises(IndexError, pisa, model, X, args=(alpha, beta[:3]),
		device=device)
	assert_raises(IndexError, pisa, model, X, args=(alpha[:5], 
		beta[:3]), device=device)

	with pytest.raises(ValueError, match=r"has shape .*\[2, 5, 4, 100\]"):
		pisa(model, X, references=references[:10], device=device)

	# References built from this X, so that only the sliced axis is wrong.
	refs = shuffle(X, n=2, random_state=0)
	with pytest.raises(ValueError, match=r"has shape .*\[16, 2, 2, 100\]"):
		pisa(model, X, references=refs[:, :, :2], device=device)
	with pytest.raises(ValueError, match=r"has shape .*\[16, 2, 4, 10\]"):
		pisa(model, X, references=refs[:, :, :, :10], device=device)


### Test a bunch of different models with different configurations/operations


def test_pisa_flattendense(X, references, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = pisa(model, X, device=device, references=references, 
			warning_threshold=1e-5)

		assert_raises(RuntimeWarning, pisa, model, X, device=device, 
			random_state=0, warning_threshold=1e-10)

	X_attr2 = deep_lift_shap(model, X, device=device, references=references)
	
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:, 0], X_attr2)


def test_pisa_flattendense_n_outputs(X, device):
	model = FlattenDense(n_outputs=1)
	X_attr = pisa(model, X, device=device)
	assert X_attr.shape == (2, 1, 4, 100)

	model = FlattenDense(n_outputs=4)
	X_attr = pisa(model, X, device=device)
	assert X_attr.shape == (2, 4, 4, 100)

	model = FlattenDense(n_outputs=12)
	X_attr = pisa(model, X, device=device)
	assert X_attr.shape == (2, 12, 4, 100)


@pytest.mark.parametrize("n_trailing", [1, 2])
def test_pisa_trailing_singleton_output(X, device, n_trailing, capsys):
	"""Trailing output axes of length 1 are dropped.

	`n_outputs` used to be read from the last axis of the output, so a model
	returning `(batch_size, n_outputs, 1)`, such as one ending in a global
	pool, was attributed for its first output only (#106).
	"""

	torch.manual_seed(0)
	model = FlattenDense(n_outputs=3)

	def unsqueeze(model, X):
		y = model(X)
		return y.reshape(*y.shape, *([1] * n_trailing))

	X_attr0 = pisa(model, X, n_shuffles=3, device=device, random_state=0,
		print_convergence_deltas=True)
	deltas0 = capsys.readouterr().out

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)
		X_attr1 = pisa(LambdaWrapper(model, unsqueeze), X, n_shuffles=3,
			device=device, random_state=0, print_convergence_deltas=True)
	deltas1 = capsys.readouterr().out

	assert X_attr1.shape == (2, 3, 4, 100)
	assert deltas1 == deltas0
	assert_array_almost_equal(X_attr1, X_attr0)


@pytest.mark.parametrize("shape", [(3, 2), (3, 1, 2), (3, 2, 1)])
def test_pisa_multidimensional_output_raises(X, device, shape):
	"""An output axis longer than 1 after the outputs raises a ValueError.

	A profile `(batch_size, n_tasks, length)` used to raise an IndexError or,
	with at least as many tasks as positions, be attributed for the wrong
	outputs.
	"""

	torch.manual_seed(0)
	model = LambdaWrapper(FlattenDense(n_outputs=6), lambda model, X: model(
		X).reshape(X.shape[0], *shape))

	assert_raises(ValueError, pisa, model, X, n_shuffles=2, device=device,
		random_state=0)


def test_pisa_convdense_dense_wrapper(X, references, device):
	torch.manual_seed(0)
	model = LambdaWrapper(ConvDense(n_outputs=1), lambda model, X: model(X)[1])

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = pisa(model, X, device=device, references=references, 
			warning_threshold=1e-5)

		assert_raises(RuntimeWarning, pisa, model, X, device=device, 
			random_state=0, warning_threshold=1e-8)

	X_attr2 = deep_lift_shap(model, X, device=device, references=references)
	assert_array_almost_equal(X_attr[:, 0], X_attr2)


def test_pisa_convdense_conv_wrapper(X, references, device):
	torch.manual_seed(0)
	model = LambdaWrapper(ConvDense(n_outputs=1), 
		lambda model, X: model(X)[0].sum(dim=(-1, -2)).unsqueeze(-1))

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = pisa(model, X, device=device, references=references, 
			warning_threshold=1e-4)

		assert_raises(RuntimeWarning, pisa, model, X, device=device, 
			random_state=0, warning_threshold=1e-8)

	X_attr2 = deep_lift_shap(model, X, device=device, references=references)
	assert_array_almost_equal(X_attr[:, 0], X_attr2)


### Now test some custom models with weird architectures just to check


class TorchSum(torch.nn.Module):
	def __init__(self):
		super(TorchSum, self).__init__()

	def forward(self, X):
		if len(X.shape) == 2:
			return torch.sum(X, dim=-1, keepdims=True)
		else:
			return torch.sum(X, dim=(-1, -2)).unsqueeze(-1)


# Each model is built from its layers after the seed is set.
SEQUENTIAL_MODELS = [
	(lambda: [torch.nn.Flatten(), torch.nn.Linear(400, 5), torch.nn.ReLU(),
		TorchSum()], 1e-5),
	(lambda: [torch.nn.Flatten(), torch.nn.Linear(400, 5, bias=False),
		torch.nn.ReLU(), TorchSum()], 1e-5),
	(lambda: [torch.nn.Conv1d(4, 8, (5,)), torch.nn.ReLU(), TorchSum()],
		1e-5),
	(lambda: [torch.nn.Conv1d(4, 8, (5,), dilation=5), torch.nn.ReLU(),
		TorchSum()], 1e-5),
	(lambda: [torch.nn.Conv1d(4, 8, (5,), stride=5), torch.nn.ReLU(),
		TorchSum()], 1e-5),
	(lambda: [torch.nn.Conv1d(4, 8, (5,), bias=False), torch.nn.ReLU(),
		TorchSum()], 1e-4),
	(lambda: [torch.nn.Conv1d(4, 8, (5,), padding=5), torch.nn.ReLU(),
		TorchSum()], {"cpu": 1e-4, "cuda": 1e-2}),
	(lambda: [torch.nn.Conv1d(4, 8, (5,), padding='same'),
		torch.nn.Flatten(), torch.nn.ReLU(), torch.nn.Linear(800, 1)], 1e-5),
	(lambda: [torch.nn.MaxPool1d(4), TorchSum()], 1e-5),
	(lambda: [torch.nn.Conv1d(4, 8, (5,)), torch.nn.ReLU(),
		torch.nn.MaxPool1d(4), TorchSum()], 1e-5),
	(lambda: [torch.nn.Conv1d(4, 8, (5,)), torch.nn.Tanh(),
		torch.nn.MaxPool1d(4), TorchSum()], 1e-5),
	(lambda: [torch.nn.Conv1d(4, 8, (5,)), torch.nn.ELU(),
		torch.nn.MaxPool1d(4), TorchSum()], 1e-5),
	(lambda: [torch.nn.Conv1d(4, 8, (5,)), torch.nn.ReLU(),
		torch.nn.MaxPool1d(4), torch.nn.ReLU(), TorchSum()], 1e-5),
	(lambda: [torch.nn.ReLU(), torch.nn.Conv1d(4, 8, (5,)), torch.nn.ReLU(),
		torch.nn.MaxPool1d(4), torch.nn.ReLU(), TorchSum()], 1e-5),
	(lambda: [torch.nn.ReLU(), torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.MaxPool1d(4), torch.nn.ReLU(), TorchSum()], 1e-5),
	(lambda: [torch.nn.ReLU(), torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.MaxPool1d(4), torch.nn.ReLU(), torch.nn.ReLU(), TorchSum()],
		1e-5),
	(lambda: [torch.nn.Conv1d(4, 8, (5,)), torch.nn.ReLU(), torch.nn.Tanh(),
		torch.nn.MaxPool1d(4), TorchSum()], 1e-5),
	(lambda: [torch.nn.Conv1d(4, 8, (5,)), torch.nn.ReLU(),
		torch.nn.MaxPool1d(4), torch.nn.Flatten(), torch.nn.Linear(192, 1)],
		1e-5),
	(lambda: [torch.nn.Conv1d(4, 8, (5,)), torch.nn.ReLU(),
		torch.nn.MaxPool1d(4), torch.nn.Flatten(), torch.nn.Linear(192, 10),
		torch.nn.Linear(10, 1)], 1e-5),
	(lambda: [torch.nn.Conv1d(4, 8, (5,)), torch.nn.ReLU(),
		torch.nn.MaxPool1d(4), torch.nn.Flatten(), torch.nn.Linear(192, 10),
		torch.nn.ReLU(), torch.nn.Linear(10, 1)], 1e-5),
]

SEQUENTIAL_IDS = ["linear", "linear_bias", "conv", "conv_dilated",
	"conv_stride", "conv_bias", "conv_padding", "conv_padding_same",
	"max_pool", "conv_relu_pool", "conv_tanh_pool", "conv_elu_pool",
	"conv_relu_pool_relu", "relu_conv_relu_pool_relu", "relu_conv_pool_relu",
	"relu_conv_pool_relu_relu", "conv_relu_tanh_pool", "conv_relu_pool_linear",
	"conv_relu_pool_linear_linear", "conv_relu_pool_linear_relu_linear"]


@pytest.mark.parametrize("layers,threshold", SEQUENTIAL_MODELS,
	ids=SEQUENTIAL_IDS)
def test_pisa_sequential(X, references, device, layers, threshold):
	if isinstance(threshold, dict):
		threshold = threshold[device]

	torch.manual_seed(0)
	model = torch.nn.Sequential(*layers())

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)
		X_attr = pisa(model, X, references=references, device=device,
			warning_threshold=threshold)

	# Every model has one output, which deep_lift_shap explains too. The two
	# differ by up to 2e-4 for the padded convolution on CUDA.
	decimal = 6 if device == "cpu" else 3
	assert_array_almost_equal(X_attr[:, 0], deep_lift_shap(model, X,
		references=references, device=device), decimal)

###


def test_pisa_n_outputs_lt_batch_size(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=3)

	X_attr_big = pisa(model, X, n_shuffles=2, batch_size=32, device=device,
		random_state=0)
	X_attr_small = pisa(model, X, n_shuffles=2, batch_size=3, device=device,
		random_state=0)

	assert X_attr_big.shape == (X.shape[0], 3, 4, 100)
	assert_array_almost_equal(X_attr_big, X_attr_small, 4)


def test_pisa_hypothetical_vs_projection_equivalence(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	X_attr_proj = pisa(model, X, n_shuffles=3, device=device,
		random_state=0, hypothetical=False)

	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	X_attr_hyp = pisa(model, X, n_shuffles=3, device=device,
		random_state=0, hypothetical=True)

	manual = X_attr_hyp * X.unsqueeze(1)
	assert_array_almost_equal(X_attr_proj, manual, 4)


def test_pisa_empty_X(device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	X_empty = torch.zeros(0, 4, 100)

	assert_raises(ValueError, pisa, model, X_empty, n_shuffles=2,
		device=device, random_state=0)


def test_pisa_return_references_named_tuple(X, device):
	from tangermeme.results import AttributionReferencesResult

	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	result = pisa(model, X, n_shuffles=2, return_references=True,
		device=device, random_state=0)

	attributions, references = result
	assert torch.equal(result.attributions, attributions)
	assert torch.equal(result.references, references)
	assert isinstance(result, AttributionReferencesResult)
	assert isinstance(result, tuple)

	attr = pisa(model, X, n_shuffles=2, return_references=False,
		device=device, random_state=0)
	assert isinstance(attr, torch.Tensor)


def test_pisa_verbose(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	X_quiet = pisa(model, X[:2], n_shuffles=2, device=device,
		random_state=0, verbose=False)
	X_loud = pisa(model, X[:2], n_shuffles=2, device=device,
		random_state=0, verbose=True)

	assert_array_almost_equal(X_quiet, X_loud)


###
# The DeepLIFT rules, run through `pisa`.
###


PISA_RULES = ["layernorm", "rmsnorm", "softmax", "log_softmax", "glu",
	"bilinear"]

# First example, first two output positions, first four input positions.
PISA_REGRESSION = {
	"layernorm": [
		[[ 0.0000,  0.0000, -0.0000, -0.1357],
		 [ 0.0000, -0.0000,  0.0350,  0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000],
		 [ 0.0000,  0.0000, -0.0000,  0.0000]],

		[[ 0.0000, -0.0000,  0.0000,  0.0211],
		 [ 0.0000, -0.0000, -0.0829,  0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000,  0.0000,  0.0000, -0.0000]]],
	"rmsnorm": [
		[[ 0.0000,  0.0000, -0.0000, -0.1420],
		 [ 0.0000, -0.0000,  0.0290,  0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000],
		 [ 0.0000,  0.0000, -0.0000,  0.0000]],

		[[ 0.0000, -0.0000,  0.0000,  0.0143],
		 [ 0.0000, -0.0000, -0.0881,  0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000,  0.0000,  0.0000, -0.0000]]],
	"softmax": [
		[[ 0.0000,  0.0000, -0.0000, -0.0039],
		 [-0.0000, -0.0000,  0.0008,  0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000],
		 [ 0.0000,  0.0000, -0.0000,  0.0000]],

		[[ 0.0000, -0.0000,  0.0000,  0.0008],
		 [ 0.0000, -0.0000, -0.0027,  0.0000],
		 [ 0.0000, -0.0000, -0.0000,  0.0000],
		 [-0.0000,  0.0000,  0.0000, -0.0000]]],
	"log_softmax": [
		[[ 0.0000,  0.0000, -0.0000, -0.0485],
		 [ 0.0000, -0.0000,  0.0094,  0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000],
		 [ 0.0000,  0.0000, -0.0000,  0.0000]],

		[[ 0.0000, -0.0000,  0.0000,  0.0044],
		 [ 0.0000, -0.0000, -0.0311,  0.0000],
		 [ 0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000,  0.0000,  0.0000, -0.0000]]],
	"glu": [
		[[ 0.0000, -0.0000,  0.0000, -0.0194],
		 [ 0.0000, -0.0000, -0.0073, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000],
		 [ 0.0000,  0.0000,  0.0000,  0.0000]],

		[[ 0.0000, -0.0000,  0.0000,  0.0039],
		 [ 0.0000,  0.0000, -0.0152, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000,  0.0000,  0.0000, -0.0000]]],

	"bilinear": [
		[[ 0.0000,  0.0000,  0.0000,  0.0139],
		 [ 0.0000,  0.0000, -0.0080, -0.0000],
		 [ 0.0000,  0.0000,  0.0000, -0.0000],
		 [ 0.0000,  0.0000,  0.0000, -0.0000]],

		[[ 0.0000,  0.0000, -0.0000,  0.0133],
		 [ 0.0000, -0.0000,  0.0243, -0.0000],
		 [-0.0000, -0.0000, -0.0000, -0.0000],
		 [-0.0000,  0.0000, -0.0000, -0.0000]]]
}


@pytest.mark.parametrize("rule", PISA_RULES)
def test_pisa_rules(X, device, rule):
	torch.manual_seed(0)
	model = ConvRuleSeq(rule=rule)
	X = X[:, :, :15]

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = pisa(model, X, device=device, n_shuffles=3, random_state=0,
			batch_size=4,
			warning_threshold=1e-4 if device == "cpu" else 1e-2)

	assert X_attr.shape == (2, 13, 4, 15)
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[0, :2, :, :4], PISA_REGRESSION[rule], 4)


@pytest.mark.parametrize("rule", PISA_RULES)
def test_pisa_rules_batch_size(X, device, rule):
	torch.manual_seed(0)
	model = ConvRuleSeq(rule=rule, seq_len=12)

	# batch_size=1 runs one output position per pass, so the window is short
	# and n_shuffles=1. A shorter window leaves dinucleotide_shuffle too few
	# distinct shuffles and it raises.
	X = X[:, :, :12]

	# `pisa` batches over output positions rather than examples, so the rules
	# have to give the same answer however those positions are grouped.
	X_attr0 = pisa(model, X, device=device, n_shuffles=1, random_state=0,
		batch_size=4)
	X_attr1 = pisa(model, X, device=device, n_shuffles=1, random_state=0,
		batch_size=1)
	X_attr2 = pisa(model, X, device=device, n_shuffles=1, random_state=0,
		batch_size=100000)

	assert_array_almost_equal(X_attr0, X_attr1, 4)
	assert_array_almost_equal(X_attr0, X_attr2, 4)


@pytest.mark.parametrize("pre_norm", [False, True])
def test_pisa_transformer_block(X, device, pre_norm):
	"""The rules must also compose through `pisa`, not only one at a time.

	`ConvRuleSeq` puts one rule in a model; a transformer block chains four
	of them through each other.
	"""

	torch.manual_seed(0)
	model = TransformerBlock(seq_len=15, n_outputs=13, n_blocks=2,
		pre_norm=pre_norm)
	X = X[:, :, :15]

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = pisa(model, X, device=device, n_shuffles=3, random_state=0,
			batch_size=4,
			warning_threshold=1e-4 if device == "cpu" else 1e-2)

	assert X_attr.shape == (2, 13, 4, 15)
	assert X_attr.dtype == torch.float32

	if pre_norm:
		assert_array_almost_equal(X_attr[0, :2, :, :4], [
		[[ 0.0000, -0.0000, -0.0000, -0.0733],
		 [ 0.0000, -0.0000, -0.0210,  0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000],
		 [ 0.0000,  0.0000,  0.0000,  0.0000]],

		[[ 0.0000, -0.0000,  0.0000,  0.0195],
		 [ 0.0000,  0.0000, -0.0165, -0.0000],
		 [-0.0000, -0.0000, -0.0000,  0.0000],
		 [ 0.0000,  0.0000,  0.0000, -0.0000]]], 4)


@pytest.mark.parametrize("batch_size", [1, 4, 100000])
def test_pisa_integrated_gradients_op(X, device, batch_size):
	"""`integrated_gradients_op` re-runs its module from inside a backward pass.

	`pisa` takes one backward pass per block of output positions over a
	single forward graph, so that inner pass happens repeatedly against
	activations an earlier block has already read. It must neither disturb
	them nor make the answer depend on how the output positions are grouped.
	"""

	torch.manual_seed(0)
	model = ConvRuleSeq(rule="rmsnorm", seq_len=12)
	X = X[:, :, :12]
	ops = {torch.nn.RMSNorm: integrated_gradients_op(K=8, name="rmsnorm")}

	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)

		X_attr = pisa(model, X, device=device, n_shuffles=1, random_state=0,
			batch_size=batch_size, additional_nonlinear_ops=ops,
			warning_threshold=1e-4 if device == "cpu" else 1e-2)

	assert X_attr.shape == (2, 10, 4, 12)
	assert X_attr.dtype == torch.float32

	X_attr_ = pisa(model, X, device=device, n_shuffles=1, random_state=0,
		batch_size=2, additional_nonlinear_ops=ops)
	assert_array_almost_equal(X_attr, X_attr_, 4)


def test_pisa_clears_hook_caches(X, device):
	torch.manual_seed(0)
	model = torch.nn.Sequential(
		torch.nn.Conv1d(4, 8, (5,)),
		torch.nn.ReLU(),
		torch.nn.MaxPool1d(4),
		torch.nn.ReLU(),
		TorchSum()
	)

	pisa(model, X[:1], n_shuffles=2, device=device, random_state=0)

	# `pisa` shares `_clear_hooks` with `deep_lift_shap`, so the cached
	# activations must not outlive the call here either.
	for module in model.modules():
		assert "input" not in module.__dict__
		assert "output" not in module.__dict__


def test_pisa_clears_bilinear_caches(X, device):
	torch.manual_seed(0)
	model = ConvBilinear(seq_len=X.shape[-1])

	pisa(model, X[:1], n_shuffles=2, device=device, random_state=0)

	# The two operands BilinearOp caches must not outlive the call either.
	for module in model.modules():
		assert "left" not in module.__dict__
		assert "right" not in module.__dict__


###


@pytest.mark.parametrize("rule", PISA_RULES)
def test_pisa_shared_rules(X, device, rule):
	torch.manual_seed(0)
	shared = SharedRuleSeq(rule=rule, share=True)
	separate = SharedRuleSeq(rule=rule, share=False)
	separate.load_state_dict(shared.state_dict())

	X = X[:1, :, :15]

	X_attr = pisa(shared, X, device=device, n_shuffles=3, random_state=0,
		batch_size=4)
	X_attr_ = pisa(separate, X, device=device, n_shuffles=3, random_state=0,
		batch_size=4)

	# The two models are the same function, differing only in whether the
	# operation is one module called twice or two modules called once.
	assert_array_almost_equal(X_attr, X_attr_, 5)


@pytest.mark.parametrize("rule", PISA_RULES)
def test_pisa_shared_rules_batch_size(X, device, rule):
	torch.manual_seed(0)
	model = SharedRuleSeq(rule=rule, share=True, seq_len=12)
	X = X[:1, :, :12]

	# The activations a reused module caches must survive every backward pass,
	# not only the first; when they did not, the answer depended on batch_size.
	X_attr0 = pisa(model, X, device=device, n_shuffles=1, random_state=0,
		batch_size=1)
	X_attr1 = pisa(model, X, device=device, n_shuffles=1, random_state=0,
		batch_size=4)
	X_attr2 = pisa(model, X, device=device, n_shuffles=1, random_state=0,
		batch_size=100000)

	assert_array_almost_equal(X_attr0, X_attr1, 4)
	assert_array_almost_equal(X_attr0, X_attr2, 4)


def test_pisa_shared_module_cleanup(X):
	torch.manual_seed(0)
	model = SharedRuleSeq(rule="bilinear", share=True, seq_len=12)

	pisa(model, X[:1, :, :12], device='cpu', n_shuffles=1, random_state=0)

	for module in model.modules():
		for name in ("_dls_handles", "_caches",
			"_fwd_counter", "_bw_idx", "_staged", "input", "output", "left", "right"):
			assert name not in module.__dict__


###
# A PackedSequence as X or as references gives the attributions of its
# one-hot encoding, and packed sequences in give packed references out.


def test_pisa_packed(X, references, device):
	torch.manual_seed(0)
	model = FlattenDense()
	X_packed = PackedSequence.from_one_hot(X)
	refs_packed = PackedSequence.from_one_hot(references)

	X_attr, refs = pisa(model, X, n_shuffles=3, random_state=0,
		return_references=True, device=device)
	X_attr_packed, refs_back = pisa(model, X_packed, n_shuffles=3,
		random_state=0, return_references=True, device=device)
	assert torch.equal(X_attr_packed.cpu(), X_attr.cpu())
	assert isinstance(refs_back, PackedSequence)
	assert torch.equal(refs_back.to_one_hot(), refs.cpu().to(torch.int8))

	X_attr = pisa(model, X, references=references, device=device)
	assert torch.equal(pisa(model, X_packed, references=refs_packed,
		device=device).cpu(), X_attr.cpu())
	assert torch.equal(pisa(model, X, references=refs_packed,
		device=device).cpu(), X_attr.cpu())


def test_pisa_packedsoft_references(X, device):
	# References that are not one-hot cannot be packed, so with a packed X
	# they come back as a tensor, the one a one-hot X gives.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	kwargs = dict(references=soft_references, n_shuffles=3,
		return_references=True, random_state=0, device=device)

	X_attr, refs = pisa(model, X, **kwargs)
	X_attr_packed, refs_packed = pisa(model, PackedSequence.from_one_hot(X),
		**kwargs)

	assert torch.equal(X_attr_packed, X_attr)
	assert isinstance(refs_packed, torch.Tensor)
	assert torch.equal(refs_packed, refs)


def test_pisa_packed_references_N(X, references, device):
	# Packed references with unknown characters in several examples come
	# back with each run at its own sequence.
	torch.manual_seed(0)
	model = FlattenDense()
	references = references.clone()
	references[0, 4, :, 50:53] = 0
	references[1, 2, :, 10:15] = 0
	refs_packed = PackedSequence.from_one_hot(references)

	X_attr = pisa(model, X, references=references, device=device)
	X_attr_packed, refs_back = pisa(model, PackedSequence.from_one_hot(X),
		references=refs_packed, return_references=True, device=device)
	assert torch.equal(X_attr_packed.cpu(), X_attr.cpu())
	assert torch.equal(refs_back.data, refs_packed.data)
	assert torch.equal(refs_back.n_runs, refs_packed.n_runs)


def test_pisa_packed_mixed_references(X, device):
	# When a later batch of references cannot be packed, the earlier ones are
	# decoded and all of them come back as the tensor a one-hot X gives.
	torch.manual_seed(0)
	model = SmallDeepSEA()
	kwargs = dict(n_shuffles=3, return_references=True, random_state=0,
		device=device)

	X_attr, refs = pisa(model, X, references=MixedReferences(shuffle), **kwargs)
	X_attr_packed, refs_packed = pisa(model, PackedSequence.from_one_hot(X),
		references=MixedReferences(shuffle), **kwargs)

	assert torch.equal(X_attr_packed, X_attr)
	assert isinstance(refs_packed, torch.Tensor)
	assert torch.equal(refs_packed, refs)


@pytest.mark.parametrize("dtype", [torch.int8, torch.float32, torch.float64])
@pytest.mark.parametrize("model_dtype", [torch.float32, torch.float64])
def test_pisa_input_dtypes(X, references, device, dtype, model_dtype):
	torch.manual_seed(0)
	model = torch.nn.Sequential(torch.nn.Conv1d(4, 8, 7), torch.nn.ReLU(),
		torch.nn.Flatten(), torch.nn.Linear(8 * 94, 3)).to(model_dtype)
	expected = pisa(model, X.to(model_dtype),
		references=references.to(model_dtype), device=device)

	X_attr = pisa(model, X.to(dtype), references=references.to(dtype),
		device=device)

	assert X_attr.dtype == model_dtype
	assert_array_almost_equal(X_attr, expected, 6)


def test_pisa_no_parameters_keeps_dtype(X, references, device):
	class Weighted(torch.nn.Module):
		def forward(self, X):
			return (X * torch.arange(100, device=X.device)).sum(dim=1)[:, :5]

	for dtype in torch.float32, torch.float64:
		X_attr = pisa(Weighted(), X.to(dtype), references=references.to(dtype),
			device=device)
		assert X_attr.dtype == dtype


def test_pisa_args_dtype(X, references, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=3).double()
	alpha = torch.tensor([[2.0], [3.0]])

	X_attr = pisa(model, X, args=(alpha,), references=references,
		device=device)
	X_attr_ = pisa(model, X.double(), args=(alpha.double(),),
		references=references.double(), device=device)

	assert_array_almost_equal(X_attr, X_attr_, 6)


def test_pisa_no_grad(X, references, device):
	torch.manual_seed(0)
	model = torch.nn.Sequential(torch.nn.Conv1d(4, 8, 7), torch.nn.ReLU(),
		torch.nn.Flatten(), torch.nn.Linear(8 * 94, 3))
	expected = pisa(model, X, references=references, device=device)

	with torch.no_grad():
		X_attr = pisa(model, X, references=references, device=device)

	assert_array_almost_equal(X_attr, expected, 6)


def test_pisa_relative_convergence_warning(X, references, device):
	class FunctionalReLU(torch.nn.Module):
		def __init__(self, scale):
			super().__init__()
			self.conv = torch.nn.Conv1d(4, 8, 7)
			self.dense = torch.nn.Linear(8 * 94, 40)
			with torch.no_grad():
				self.dense.weight *= scale

		def forward(self, X):
			return self.dense(torch.relu(self.conv(X)).flatten(1))

	# The outputs are too small for the absolute threshold to be reached.
	torch.manual_seed(0)
	with pytest.warns(RuntimeWarning, match="no DeepLIFT rule") as record:
		pisa(FunctionalReLU(1e-4), X, references=references, device=device)
	assert not any("too high" in str(w.message) for w in record)

	# One warning per example, however many batches its outputs take.
	assert len(record) == X.shape[0]

	# A model whose operations all have rules raises neither, even where an
	# output does not differ from the reference.
	model = torch.nn.Sequential(torch.nn.Conv1d(4, 8, 7), torch.nn.ReLU(),
		torch.nn.Flatten(), torch.nn.Linear(8 * 94, 40))
	with torch.no_grad():
		model[-1].weight *= 1e-4
		model[-1].weight[:35] = 0
	with warnings.catch_warnings():
		warnings.simplefilter("error", category=RuntimeWarning)
		pisa(model, X, references=references, device=device)


@pytest.mark.parametrize("n_outputs, batch_size", [(1, 32), (5, 32), (5, 5),
	(5, 2)])
def test_pisa_passes(X, references, device, n_outputs, batch_size):
	torch.manual_seed(0)
	model = torch.nn.Sequential(torch.nn.Conv1d(4, 8, 7), torch.nn.ReLU(),
		torch.nn.Flatten(), torch.nn.Linear(8 * 94, n_outputs))
	expected = pisa(model, X[:1], references=references[:1], batch_size=1,
		device=device)

	rows, backwards = [], []
	model[0].register_forward_hook(lambda m, x, y: rows.append(len(y))
		if y.requires_grad else None)
	model[0].register_full_backward_hook(lambda *args: backwards.append(1))
	X_attr = pisa(model, X[:1], references=references[:1],
		batch_size=batch_size, device=device)

	# One forward pass per reference, with an example-reference pair for each
	# output that a backward pass explains, and no backward pass beyond those.
	n_batches = -(-n_outputs // batch_size)
	assert rows == [2 * min(batch_size, n_outputs)] * 5
	assert len(backwards) == 5 * n_batches
	assert_array_almost_equal(X_attr, expected, 4)


class _BufferConv(torch.nn.Module):
	"""A float64 model whose only weights are a buffer."""

	def __init__(self):
		super().__init__()
		self.register_buffer("weight", torch.randn(3, 4, 5,
			dtype=torch.float64))

	def forward(self, X):
		return torch.nn.functional.conv1d(X, self.weight).sum(dim=1)


def test_pisa_float64_buffers_no_parameters(X, device):
	torch.manual_seed(0)
	model = _BufferConv()

	X_attr = pisa(model, X[:2, :, :20].double(), n_shuffles=2,
		random_state=0, device=device)

	assert X_attr.shape == (2, 16, 4, 20)
	assert X_attr.dtype == torch.float64
