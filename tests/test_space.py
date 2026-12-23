# test_space.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import numpy
import torch
import pytest

from tangermeme.utils import one_hot_encode
from tangermeme.utils import random_one_hot

from tangermeme.space import space
from tangermeme.predict import predict
from tangermeme.ersatz import multisubstitute
from tangermeme.deep_lift_shap import deep_lift_shap
from tangermeme.saturation_mutagenesis import saturation_mutagenesis

from .toy_models import SumModel
from .toy_models import FlattenDense
from .toy_models import Conv
from .toy_models import Scatter
from .toy_models import ConvDense
from .toy_models import SmallDeepSEA
from ._packed import check_packed
from ._packed import Spy

from numpy.testing import assert_raises
from numpy.testing import assert_array_almost_equal


torch.manual_seed(0)
torch.use_deterministic_algorithms(True, warn_only=True)


@pytest.fixture
def X():
	return random_one_hot((64, 4, 100), random_state=0).type(torch.float32)


@pytest.fixture
def alpha():
	r = numpy.random.RandomState(0)
	return torch.from_numpy(r.randn(64, 1)).type(torch.float32)

@pytest.fixture
def beta():
	r = numpy.random.RandomState(1)
	return torch.from_numpy(r.randn(64, 1)).type(torch.float32)


##

def test_space_summodel(X, device):
	torch.manual_seed(0)
	model = SumModel()
	y_before, y_after = space(model, X, ["ACGTC", "GAGA"], [[1]], 
		batch_size=5, device=device)

	assert y_before.shape == (64, 4)
	assert y_before.dtype == torch.float32
	assert y_before.sum() == X.sum()
	assert_array_almost_equal(y_before[:8], [
		[25., 24., 19., 32.],
        [26., 18., 29., 27.],
        [28., 25., 21., 26.],
        [21., 33., 19., 27.],
        [27., 22., 23., 28.],
        [31., 27., 21., 21.],
        [26., 20., 21., 33.],
        [21., 28., 31., 20.]])

	assert y_after.shape == (64, 1, 4)
	assert y_after.dtype == torch.float32
	assert y_after.sum() == X.sum()
	assert_array_almost_equal(y_after[:8, 0], [
		[28., 22., 21., 29.],
        [28., 18., 29., 25.],
        [28., 24., 23., 25.],
        [21., 34., 19., 26.],
        [27., 22., 25., 26.],
        [28., 29., 22., 21.],
        [28., 17., 23., 32.],
        [22., 28., 32., 18.]])

	y_before2, y_after2 = space(model, X, ["ACGTC", "GAGA"], [[1]], 
		batch_size=64, device=device)
	assert_array_almost_equal(y_before, y_before2)
	assert_array_almost_equal(y_after, y_after2)	


def test_space_flattendense(X, device):
	torch.manual_seed(0)
	model = FlattenDense()
	y_before, y_after = space(model, X, ["ACGTC", "GAGA"], [[1]], 
		batch_size=5, device=device)

	assert y_before.shape == (64, 3)
	assert y_before.dtype == torch.float32
	assert_array_almost_equal(y_before[:8], [
		[ 0.1928,  0.2788, -0.1000],
        [-0.0505,  0.0174, -0.1751],
        [-0.1408,  0.0105,  0.0673],
        [-0.2375, -0.0069,  0.0835],
        [ 0.0442, -0.0692, -0.1565],
        [-0.3489, -0.0876, -0.2994],
        [-0.3894, -0.1332, -0.3717],
        [-0.3682,  0.5173, -0.4089]], 4)

	assert y_after.shape == (64, 1, 3)
	assert y_after.dtype == torch.float32
	assert_array_almost_equal(y_after[:8, 0], [
		[ 0.1087,  0.3662,  0.0668],
        [-0.1331,  0.0071, -0.0907],
        [-0.3239,  0.0593,  0.1154],
        [-0.3762,  0.0659,  0.0011],
        [-0.1361, -0.0605, -0.0853],
        [-0.4873, -0.1080, -0.3462],
        [-0.3656, -0.0071, -0.1459],
        [-0.4935,  0.6714, -0.3008]], 4)

	y_before2, y_after2 = space(model, X, ["ACGTC", "GAGA"], [[1]], 
		batch_size=64, device=device)
	assert_array_almost_equal(y_before, y_before2)
	assert_array_almost_equal(y_after, y_after2)


def test_space_conv(X, device):
	torch.manual_seed(0)
	model = Conv()
	y_before, y_after = space(model, X, ["ACGTC", "GAGA"], [[1]], 
		start=0, batch_size=5, device=device)

	assert y_before.shape == (64, 12, 98)
	assert y_before.dtype == torch.float32
	assert_array_almost_equal(y_before[:2, :4, :10], [
		[[-0.2713, -0.5317, -0.3737, -0.4055, -0.3269, -0.3269, -0.1928,
          -0.3509, -0.4816, -0.3197],
         [-0.2988,  0.0980, -0.1013, -0.2560,  0.2595,  0.2595,  0.2167,
           0.4330, -0.0124,  0.3218],
         [-0.1247,  0.1433, -0.3111, -0.3220, -0.4084, -0.4084, -0.2111,
          -0.3884, -0.3460, -0.3052],
         [-0.1362, -0.0067,  0.5554,  0.1810,  0.2007,  0.2007, -0.1166,
           0.0337,  0.1722, -0.3441]],

        [[-0.4805, -0.1669, -0.5863, -0.0537, -0.2702, -0.1669, -0.4055,
          -0.5078, -0.0848, -0.5863],
         [-0.3709, -0.3077, -0.5910,  0.0165, -0.6573, -0.3077, -0.2560,
          -0.0755,  0.1277, -0.5910],
         [ 0.4396, -0.1558,  0.2097, -0.0929,  0.6608, -0.1558, -0.3220,
           0.1234, -0.1761,  0.2097],
         [-0.0027,  0.4644,  0.1406, -0.1111, -0.3111,  0.4644,  0.1810,
           0.1603,  0.2667,  0.1406]]], 4)

	assert y_after.shape == (64, 1, 12, 98)
	assert y_after.dtype == torch.float32
	assert_array_almost_equal(y_after[:2, 0, :4, :10], [
		[[-0.3983, -0.2996, -0.2749, -0.3509, -0.5846, -0.1916, -0.1358,
          -0.2702, -0.0328, -0.3983],
         [-0.1937, -0.0358, -0.2188,  0.4330, -0.0807, -0.1418, -0.4189,
          -0.6573, -0.3505, -0.1937],
         [-0.2188, -0.0922, -0.1907, -0.3884, -0.4600,  0.5745, -0.0725,
           0.6608,  0.0415, -0.2188],
         [-0.3638,  0.0378,  0.0811,  0.0337,  0.1116, -0.2914,  0.0865,
          -0.3111,  0.1471, -0.3638]],

        [[-0.3983, -0.2996, -0.2749, -0.3197, -0.2685, -0.2737, -0.1358,
          -0.2702, -0.1669, -0.5863],
         [-0.1937, -0.0358, -0.2188,  0.3218, -0.1470, -0.5773, -0.4189,
          -0.6573, -0.3077, -0.5910],
         [-0.2188, -0.0922, -0.1907, -0.3052, -0.0089,  0.5948, -0.0725,
           0.6608, -0.1558,  0.2097],
         [-0.3638,  0.0378,  0.0811, -0.3441, -0.3401, -0.0938,  0.0865,
          -0.3111,  0.4644,  0.1406]]], 4)

	y_before2, y_after2 = space(model, X, ["ACGTC", "GAGA"], [[1]], 
		start=0, batch_size=64, device=device)
	assert_array_almost_equal(y_before, y_before2)
	assert_array_almost_equal(y_after, y_after2)


def test_space_scatter(X, device):
	torch.manual_seed(0)
	model = Scatter()
	y_before, y_after = space(model, X, ["ACGTC", "GAGA"], [[1]], 
		start=0, batch_size=8, device=device)

	assert y_before.shape == (64, 100, 4)
	assert y_before.dtype == torch.float32
	assert y_before.sum() == X.sum()
	assert (y_before.sum(axis=-1) == X.sum(axis=-2)).all()

	assert_array_almost_equal(y_before[:4, :5], [
		[[1., 0., 0., 0.],
         [0., 0., 0., 1.],
         [0., 1., 0., 0.],
         [1., 0., 0., 0.],
         [0., 0., 0., 1.]],

        [[0., 1., 0., 0.],
         [0., 0., 1., 0.],
         [1., 0., 0., 0.],
         [0., 0., 0., 1.],
         [1., 0., 0., 0.]],

        [[0., 1., 0., 0.],
         [0., 0., 1., 0.],
         [0., 0., 0., 1.],
         [0., 0., 1., 0.],
         [0., 0., 1., 0.]],

        [[0., 1., 0., 0.],
         [1., 0., 0., 0.],
         [0., 0., 0., 1.],
         [1., 0., 0., 0.],
         [0., 0., 1., 0.]]], 4)

	assert y_after.shape == (64, 1, 100, 4)
	assert y_after.dtype == torch.float32
	assert y_after.sum() == X.sum()
	assert_array_almost_equal(y_after[:4, 0, :5], [
		[[1., 0., 0., 0.],
         [0., 1., 0., 0.],
         [0., 0., 1., 0.],
         [0., 0., 0., 1.],
         [0., 1., 0., 0.]],

        [[1., 0., 0., 0.],
         [0., 1., 0., 0.],
         [0., 0., 1., 0.],
         [0., 0., 0., 1.],
         [0., 1., 0., 0.]],

        [[1., 0., 0., 0.],
         [0., 1., 0., 0.],
         [0., 0., 1., 0.],
         [0., 0., 0., 1.],
         [0., 1., 0., 0.]],

        [[1., 0., 0., 0.],
         [0., 1., 0., 0.],
         [0., 0., 1., 0.],
         [0., 0., 0., 1.],
         [0., 1., 0., 0.]]], 4)

	y_before2, y_after2 = space(model, X, ["ACGTC", "GAGA"], [[1]], 
		start=0, batch_size=64, device=device)
	assert_array_almost_equal(y_before, y_before2)
	assert_array_almost_equal(y_after, y_after2)


def test_space_convdense(X, device):
	torch.manual_seed(0)
	model = ConvDense()
	y_before, y_after = space(model, X, ["ACGTC", "GAGA"], [[1]], 
		start=0, batch_size=2, device=device)

	assert len(y_before) == 2
	assert y_before[0].shape == (64, 12, 98)
	assert y_before[1].shape == (64, 3)

	assert y_before[0].dtype == torch.float32
	assert y_before[1].dtype == torch.float32

	assert_array_almost_equal(y_before[0][:2, :4, :4], [
		[[-0.7757,  0.0397, -0.8799, -1.0194],
         [ 0.0947,  0.2042, -0.2302, -0.3144],
         [ 0.3781,  0.5009,  0.8585,  0.6738],
         [-0.5986, -0.0296, -0.0995, -0.2718]],

        [[-0.6676, -0.8873, -0.8696, -0.4684],
         [-0.0768, -0.0089,  0.0244,  0.1355],
         [ 0.4828,  0.5419,  0.3170,  0.3288],
         [-0.1026, -0.4676, -0.3080, -0.2606]]], 4)

	assert_array_almost_equal(y_before[1][:4], [
		[ 0.1928,  0.2788, -0.1000],
        [-0.0505,  0.0174, -0.1751],
        [-0.1408,  0.0105,  0.0673],
        [-0.2375, -0.0069,  0.0835]], 4)

	assert len(y_after) == 2
	assert y_after[0].shape == (64, 1, 12, 98)
	assert y_after[1].shape == (64, 1, 3)

	assert y_after[0].dtype == torch.float32
	assert y_after[1].dtype == torch.float32

	assert_array_almost_equal(y_after[0][:2, 0, :4, :4], [
		[[-3.8092e-01, -8.1744e-01, -7.0452e-01, -1.1013e-01],
         [-1.7080e-01, -4.1553e-01,  4.2124e-01, -1.3453e-01],
         [ 4.8191e-01,  8.3968e-01,  1.5083e-01,  8.5779e-01],
         [-7.7912e-01, -6.6461e-02, -6.1201e-01,  6.5689e-03]],

        [[-3.8092e-01, -8.1744e-01, -7.0452e-01, -4.2652e-04],
         [-1.7080e-01, -4.1553e-01,  4.2124e-01,  8.2816e-02],
         [ 4.8191e-01,  8.3968e-01,  1.5083e-01,  4.4968e-01],
         [-7.7912e-01, -6.6461e-02, -6.1201e-01, -2.8948e-01]]], 4)

	assert_array_almost_equal(y_after[1][:4, 0], [
		[ 0.2248,  0.2780,  0.0710],
        [-0.1218,  0.1338, -0.2101],
        [-0.1292,  0.1851,  0.2033],
        [-0.2042,  0.1904,  0.2121]], 4)

	y_before2, y_after2 = space(model, X, ["ACGTC", "GAGA"], [[1]],
		start=0, batch_size=68, device=device)
	assert_array_almost_equal(y_before[0], y_before2[0])
	assert_array_almost_equal(y_before[1], y_before2[1])
	assert_array_almost_equal(y_after[0], y_after2[0])
	assert_array_almost_equal(y_after[1], y_after2[1])


def test_space_raises_shape(X, device):
	torch.manual_seed(0)
	model = Scatter()
	assert_raises(ValueError, space, model, X[0], ["ACGTC", "ACC"], [[0]], 
		device=device)
	assert_raises(ValueError, space, model, X[:, 0], ["ACGTC", "ACC"], [[0]],
		device=device)
	assert_raises(ValueError, space, model, X.unsqueeze(0), ["ACGTC", "ACC"], 
		[[0]], device=device)


def test_space_raises_args(X, alpha, beta, device):
	torch.manual_seed(0)
	model = FlattenDense()
	assert_raises(ValueError, space, model, X, ["ACGTC", "ACC"], [[0, 1]], 
		batch_size=2, device=device)
	assert_raises(ValueError, space, model, X, ["ACGTC", "ACC"], -5, 
		batch_size=2, device=device)
	assert_raises(ValueError, space, model, X, ["ACGTC", "ACC"], [-3], 
		batch_size=2, device=device)
	assert_raises(ValueError, space, model, X, ["ACGTC", "ACC"], [], 
		batch_size=2, device=device)
	assert_raises(ValueError, space, model, X, ["ACGTC", "ACC"], [1500], 
		batch_size=2, device=device)

	assert_raises(TypeError, space, model, X, ["ACGTC", "ACC"], [[0]], 
		batch_size=2, args=5, device=device)
	assert_raises(AttributeError, space, model, X, ["ACGTC", "ACC"], [[0]], 
		batch_size=2, args=(5,), device=device)
	assert_raises(ValueError, space, model, X, ["ACGTC", "ACC"], [[0]], 
		batch_size=2, args=alpha, device=device)
	assert_raises(ValueError, space, model, X, ["ACGTC", "ACC"], [[0]],
		batch_size=2, args=(alpha[:5],), device=device)
	assert_raises(ValueError, space, model, X, ["ACGTC", "ACC"], [[0]], 
		batch_size=2, args=(alpha, beta[:5]), device=device)


###


def test_space_deep_lift_shap(X, device):
	torch.manual_seed(0)
	model = SmallDeepSEA()
	y_before, y_after = space(model, X[:2], ["ACGTC", "GAGA"], [[1]], 
		batch_size=5, func=deep_lift_shap, device=device, n_shuffles=3, 
		random_state=0)

	assert y_before.shape == (2, 4, 100)
	assert y_before.dtype == torch.float32
	assert_array_almost_equal(y_before[:, :, 48:52], [
				[[-0.0000,  0.0000,  0.0003, -0.0000],
         [ 0.0000,  0.0000, -0.0000, -0.0017],
         [ 0.0002, -0.0000,  0.0000, -0.0000],
         [-0.0000, -0.0002,  0.0000,  0.0000]],

        [[-0.0000,  0.0000, -0.0005, -0.0000],
         [-0.0034, -0.0000,  0.0000, -0.0000],
         [ 0.0000, -0.0000, -0.0000, -0.0032],
         [-0.0000, -0.0015,  0.0000,  0.0000]]], 4)

	assert y_after.shape == (2, 1, 4, 100)
	assert y_after.dtype == torch.float32
	assert_array_almost_equal(y_after[:, 0, :, 48:52], [
				[[ 0.0000e+00,  0.0000e+00,  5.3050e-05, -0.0000e+00],
         [ 0.0000e+00, -4.0775e-04,  0.0000e+00,  0.0000e+00],
         [ 0.0000e+00, -0.0000e+00,  0.0000e+00,  5.3834e-04],
         [ 1.1801e-04, -0.0000e+00, -0.0000e+00, -0.0000e+00]],

        [[-0.0000e+00,  0.0000e+00, -2.3183e-03, -0.0000e+00],
         [-0.0000e+00, -4.4215e-04, -0.0000e+00, -0.0000e+00],
         [ 0.0000e+00, -0.0000e+00, -0.0000e+00,  6.5692e-04],
         [-5.4217e-04,  0.0000e+00,  0.0000e+00,  0.0000e+00]]], 4)

	y_before2, y_after2 = space(model, X[:8], ["ACGTC", "GAGA"], [[1]], 
		batch_size=64, func=deep_lift_shap, device=device, n_shuffles=3, 
		random_state=0)
	assert_array_almost_equal(y_before, y_before2[:2], 4)
	assert_array_almost_equal(y_after, y_after2[:2], 4)


def test_space_deep_lift_shap_flattendense(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	y_before, y_after = space(model, X[:8], ["ACGTC", "GAGA"], [[1]], 
		batch_size=5, func=deep_lift_shap, device=device, n_shuffles=3, 
		random_state=0)

	assert y_before.shape == (8, 4, 100)
	assert y_before.dtype == torch.float32
	assert_array_almost_equal(y_before[:4, :, 48:53], [
				[[-0.0000,  0.0000,  0.0330,  0.0000,  0.0000],
         [-0.0000, -0.0000, -0.0000, -0.0704, -0.0272],
         [ 0.0161, -0.0000, -0.0000, -0.0000,  0.0000],
         [-0.0000,  0.0176, -0.0000,  0.0000, -0.0000]],

        [[-0.0000, -0.0000,  0.0554,  0.0000, -0.0000],
         [-0.0179, -0.0000, -0.0000, -0.0000, -0.0000],
         [ 0.0000, -0.0000, -0.0000, -0.0396,  0.0072],
         [-0.0000,  0.0108,  0.0000, -0.0000, -0.0000]],

        [[-0.0067, -0.0161,  0.0000,  0.0000,  0.0000],
         [-0.0000, -0.0000, -0.0000, -0.0000, -0.0275],
         [ 0.0000, -0.0000, -0.0000, -0.0000,  0.0000],
         [-0.0000,  0.0000, -0.0165,  0.0037, -0.0000]],

        [[ 0.0000,  0.0000,  0.0000,  0.0000, -0.0000],
         [ 0.0000, -0.0000, -0.0525, -0.0000, -0.0343],
         [ 0.0000,  0.0099, -0.0000, -0.0252,  0.0000],
         [-0.0061,  0.0000, -0.0000,  0.0000, -0.0000]]], 4)

	assert y_after.shape == (8, 1, 4, 100)
	assert y_after.dtype == torch.float32
	assert_array_almost_equal(y_after[:4, 0, :, 48:53], [
				[[ 0.0000,  0.0000,  0.0593,  0.0000,  0.0121],
         [ 0.0000, -0.0243, -0.0000, -0.0000, -0.0000],
         [ 0.0000,  0.0000,  0.0000, -0.0396,  0.0000],
         [-0.0043,  0.0000,  0.0000, -0.0000, -0.0000]],

        [[-0.0000,  0.0000,  0.0524,  0.0000, -0.0215],
         [-0.0000, -0.0199, -0.0000, -0.0000, -0.0000],
         [ 0.0000,  0.0000, -0.0000,  0.0019,  0.0000],
         [-0.0159,  0.0000,  0.0000,  0.0000, -0.0000]],

        [[-0.0000,  0.0000,  0.0000,  0.0000,  0.0296],
         [-0.0000, -0.0351, -0.0000, -0.0000, -0.0000],
         [ 0.0000, -0.0000,  0.0000, -0.0252,  0.0000],
         [-0.0137,  0.0000,  0.0127,  0.0000,  0.0000]],

        [[-0.0000,  0.0000,  0.0000,  0.0000,  0.0028],
         [-0.0000, -0.0099, -0.0428, -0.0000, -0.0000],
         [ 0.0000,  0.0000, -0.0000,  0.0019,  0.0000],
         [-0.0168,  0.0000, -0.0000,  0.0000, -0.0000]]], 4)

	y_before2, y_after2 = space(model, X[:8], ["ACGTC", "GAGA"], [[1]], 
		batch_size=64, func=deep_lift_shap, device=device, n_shuffles=3, 
		random_state=0)
	assert_array_almost_equal(y_before, y_before2)
	assert_array_almost_equal(y_after, y_after2)


def test_space_deep_lift_shap_vs_attribute(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)
	y_before, y_after = space(model, X[:8], ["ACGTC", "GAGA"], [[1]], 
		batch_size=5, func=deep_lift_shap, device=device, n_shuffles=3, 
		random_state=0)

	y_before0 = deep_lift_shap(model, X[:8], device=device, n_shuffles=3, 
		random_state=0)
	y_after0 = deep_lift_shap(model, multisubstitute(X[:8], ["ACGTC", "GAGA"], 
		1), device=device, n_shuffles=3, random_state=0)

	assert y_before.shape == (8, 4, 100)
	assert y_before.dtype == torch.float32
	assert_array_almost_equal(y_before, y_before0, 4)

	assert y_after.shape == (8, 1, 4, 100)
	assert y_after.dtype == torch.float32
	assert_array_almost_equal(y_after[:, 0], y_after0, 4)


def test_space_deep_lift_shap_alpha(X, alpha, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	y_before0, y_after0 = space(model, X[:8], ["ACGTC", "GAGA"], [[1]], 
		batch_size=5, func=deep_lift_shap, device=device, n_shuffles=3, 
		random_state=0)
	y_before1, y_after1 = space(model, X[:8], ["ACGTC", "GAGA"], [[1]], 
		batch_size=5, func=deep_lift_shap, device=device, n_shuffles=3, 
		random_state=0, args=(alpha,))

	assert y_before0.shape == (8, 4, 100)
	assert y_before0.dtype == torch.float32
	assert_array_almost_equal(y_before0, y_before1, 4)

	assert y_after0.shape == (8, 1, 4, 100)
	assert y_after0.dtype == torch.float32
	assert_array_almost_equal(y_after0, y_after1, 4)


def test_space_deep_lift_shap_alpha_beta(X, alpha, beta, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	y_before0, y_after0 = space(model, X[:8], ["ACGTC", "GAGA"], [[1]], 
		batch_size=5, func=deep_lift_shap, device=device, n_shuffles=3, 
		random_state=0)
	y_before1, y_after1 = space(model, X[:8], ["ACGTC", "GAGA"], [[1]], 
		batch_size=5, func=deep_lift_shap, device=device, n_shuffles=3, 
		random_state=0, args=(alpha, beta))

	assert y_before0.shape == (8, 4, 100)
	assert y_before0.dtype == torch.float32
	assert_raises(AssertionError, assert_array_almost_equal, y_before0, 
		y_before1, 4)
	assert_array_almost_equal(y_before1, y_before0 * beta[:8, :, None], 6)

	assert y_after0.shape == (8, 1, 4, 100)
	assert y_after0.dtype == torch.float32
	assert_raises(AssertionError, assert_array_almost_equal, y_after0, 
		y_after1, 4)
	assert_array_almost_equal(y_after1, y_after0 * beta[:8, :, None, None],
		6)


def test_space_deep_lift_shap_n_shuffles(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	y_before0, y_after0 = space(model, X[:8], ["ACGTC", "GAGA"], [[1]], 
		batch_size=5, func=deep_lift_shap, device=device, n_shuffles=3, 
		random_state=0)
	y_before1, y_after1 = space(model, X[:8], ["ACGTC", "GAGA"], [[1]], 
		batch_size=5, func=deep_lift_shap, device=device, n_shuffles=10, 
		random_state=0)

	assert y_before0.shape == (8, 4, 100)
	assert y_before0.dtype == torch.float32
	assert_array_almost_equal(y_before0[:2, :, :4], [
				[[ 0.0000, -0.0000, -0.0000, -0.0169],
         [ 0.0000,  0.0000,  0.0028,  0.0000],
         [ 0.0000, -0.0000, -0.0000, -0.0000],
         [-0.0000, -0.0247, -0.0000,  0.0000]],

        [[-0.0000, -0.0000, -0.0062, -0.0000],
         [ 0.0000,  0.0000,  0.0000,  0.0000],
         [-0.0000,  0.0000, -0.0000, -0.0000],
         [-0.0000, -0.0000,  0.0000,  0.0314]]], 4)

	assert y_before1.shape == (8, 4, 100)
	assert y_before1.dtype == torch.float32
	assert_array_almost_equal(y_before1[:2, :, :4], [
				[[ 0.0000, -0.0000, -0.0000, -0.0268],
         [ 0.0000,  0.0000,  0.0087, -0.0000],
         [ 0.0000,  0.0000, -0.0000, -0.0000],
         [-0.0000, -0.0209,  0.0000,  0.0000]],

        [[-0.0000,  0.0000, -0.0056, -0.0000],
         [ 0.0000,  0.0000,  0.0000,  0.0000],
         [-0.0000,  0.0056, -0.0000, -0.0000],
         [-0.0000, -0.0000,  0.0000,  0.0336]]], 4)

	assert y_after0.shape == (8, 1, 4, 100)
	assert y_after0.dtype == torch.float32
	assert_array_almost_equal(y_after0[:2, 0, :, :4], [
				[[ 0.0000,  0.0000, -0.0000, -0.0170],
         [ 0.0000,  0.0000,  0.0078,  0.0000],
         [ 0.0000,  0.0000, -0.0000, -0.0000],
         [-0.0000, -0.0160,  0.0000,  0.0000]],

        [[-0.0000, -0.0000, -0.0011, -0.0000],
         [ 0.0000,  0.0000,  0.0000, -0.0000],
         [-0.0000, -0.0005,  0.0000, -0.0000],
         [-0.0000, -0.0000,  0.0000,  0.0161]]], 4)

	assert y_after1.shape == (8, 1, 4, 100)
	assert y_after1.dtype == torch.float32
	assert_array_almost_equal(y_after1[:2, 0, :, :4], [
				[[ 0.0000, -0.0000, -0.0000, -0.0249],
         [ 0.0000,  0.0000,  0.0109, -0.0000],
         [ 0.0000,  0.0000, -0.0000, -0.0000],
         [-0.0000, -0.0185,  0.0000,  0.0000]],

        [[-0.0000, -0.0000, -0.0029, -0.0000],
         [ 0.0000,  0.0000,  0.0000,  0.0000],
         [-0.0000,  0.0037,  0.0000, -0.0000],
         [-0.0000, -0.0000,  0.0000,  0.0287]]], 4)


def test_space_deep_lift_shap_hypothetical(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	y_before, y_after = space(model, X[:8], ["ACGTC", "GAGA"], [[1]], 
		batch_size=5, func=deep_lift_shap, device=device, n_shuffles=3, 
		hypothetical=True, random_state=0)

	assert y_before.shape == (8, 4, 100)
	assert y_before.dtype == torch.float32
	assert_array_almost_equal(y_before[:2, :, :4], [
				[[ 0.0000, -0.0069, -0.0166, -0.0169],
         [ 0.0474,  0.0000,  0.0028,  0.0073],
         [ 0.0025, -0.0015, -0.0132, -0.0145],
         [-0.0237, -0.0247, -0.0014,  0.0314]],

        [[-0.0474, -0.0054, -0.0062, -0.0170],
         [ 0.0000,  0.0015,  0.0132,  0.0072],
         [-0.0449,  0.0000, -0.0028, -0.0145],
         [-0.0712, -0.0232,  0.0090,  0.0314]]], 4)

	assert y_after.shape == (8, 1, 4, 100)
	assert y_after.dtype == torch.float32
	assert_array_almost_equal(y_after[:2, 0, :, :4], [
				[[ 0.0000,  0.0019, -0.0115, -0.0170],
         [ 0.0474,  0.0087,  0.0078,  0.0072],
         [ 0.0025,  0.0073, -0.0082, -0.0145],
         [-0.0237, -0.0160,  0.0037,  0.0314]],

        [[-0.0474, -0.0059, -0.0011, -0.0322],
         [ 0.0000,  0.0010,  0.0182, -0.0080],
         [-0.0449, -0.0005,  0.0022, -0.0298],
         [-0.0712, -0.0237,  0.0141,  0.0161]]], 4)

	y_before1, y_after1 = space(model, X[:8], ["ACGTC", "GAGA"], [[1]], 
		batch_size=5, func=deep_lift_shap, device=device, n_shuffles=3, 
		additional_func_kwargs={'hypothetical': True}, random_state=0)

	assert_array_almost_equal(y_before, y_before1, 4)
	assert_array_almost_equal(y_after, y_after1, 4)


def test_space_deep_lift_shap_raises(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	assert_raises(TypeError, space, model, X, ["ACGTC", "GAGA"], [[1]],
		func=deep_lift_shap, device=device,
		additional_func_kwargs={'device': 'cpu'})
	assert_raises(TypeError, space, model, X, ["ACGTC", "GAGA"], [[1]],
		func=deep_lift_shap, device=device, end=10)


###


def test_space_pre_encoded_tensor_motifs(X, device):
	torch.manual_seed(0)
	model = FlattenDense()

	motif_a = one_hot_encode("ACGTC").unsqueeze(0)
	motif_b = one_hot_encode("GAGA").unsqueeze(0)

	yb_str, ya_str = space(model, X, ["ACGTC", "GAGA"], [[1]],
		batch_size=8, device=device)
	yb_ten, ya_ten = space(model, X, [motif_a, motif_b], [[1]],
		batch_size=8, device=device)

	assert_array_almost_equal(yb_str, yb_ten, 4)
	assert_array_almost_equal(ya_str, ya_ten, 4)


def test_space_verbose(X, device):
	torch.manual_seed(0)
	model = FlattenDense()

	yb0, ya0 = space(model, X, ["ACGTC", "GAGA"], [[1]],
		batch_size=8, device=device, verbose=False)
	yb1, ya1 = space(model, X, ["ACGTC", "GAGA"], [[1]],
		batch_size=8, device=device, verbose=True)

	assert_array_almost_equal(yb0, yb1, 4)
	assert_array_almost_equal(ya0, ya1, 4)


def test_space_multiple_motifs_multiple_spacings(X, device):
	torch.manual_seed(0)
	model = FlattenDense()

	motifs = ["ACGTC", "GAGA", "TTTT"]
	spacing = [[1, 2], [3, 4], [5, 6]]

	yb, ya = space(model, X, motifs, spacing, batch_size=8, device=device)

	assert yb.shape == (64, 3)
	assert ya.shape == (64, 3, 3)
	assert torch.equal(yb, predict(model, X, batch_size=8, device=device))

	for k in range(3):
		X_sub = multisubstitute(X, motifs, spacing[k])
		assert torch.equal(ya[:, k], predict(model, X_sub, batch_size=8,
			device=device))


def test_space_func_saturation_mutagenesis(X, device):
	torch.manual_seed(0)
	model = FlattenDense(n_outputs=1)

	y_before, y_after = space(model, X[:3], ["ACGTC", "GAGA"], [[1], [5]],
		func=saturation_mutagenesis, batch_size=8, device=device)

	assert y_before.shape == (3, 4, 100)
	assert y_before.dtype == torch.float32
	assert y_after.shape == (3, 2, 4, 100)
	assert y_after.dtype == torch.float32

	y_direct = saturation_mutagenesis(model, X[:3], batch_size=8, device=device)
	assert_array_almost_equal(y_before, y_direct, 4)

	assert_array_almost_equal(y_after[:2, :, :, 45:55], [
		[[[-0.0126,  0.0000,  0.0000, -0.0000,  0.0000,  0.0466,  0.0000,
		    0.0093, -0.0000,  0.0236],
		  [-0.0000,  0.0026, -0.0000, -0.0000, -0.0297, -0.0000, -0.0000,
		   -0.0000,  0.0000,  0.0000],
		  [-0.0000,  0.0000, -0.0451,  0.0000,  0.0000, -0.0000, -0.0067,
		    0.0000, -0.0244, -0.0000],
		  [ 0.0000, -0.0000,  0.0000, -0.0119,  0.0000, -0.0000,  0.0000,
		   -0.0000,  0.0000, -0.0000]],
		 [[-0.0000,  0.0000,  0.0000, -0.0000,  0.0000,  0.0466,  0.0000,
		    0.0000, -0.0000,  0.0236],
		  [-0.0000,  0.0000, -0.0040, -0.0000, -0.0000, -0.0000, -0.0555,
		   -0.0207,  0.0000,  0.0000],
		  [-0.0351,  0.0000, -0.0000,  0.0201,  0.0000, -0.0000, -0.0000,
		    0.0000, -0.0244, -0.0000],
		  [ 0.0000, -0.0073,  0.0000, -0.0000,  0.0229, -0.0000,  0.0000,
		   -0.0000,  0.0000, -0.0000]]],
		[[[-0.0126,  0.0000,  0.0000, -0.0000,  0.0000,  0.0466,  0.0000,
		    0.0093, -0.0000,  0.0236],
		  [-0.0000,  0.0026, -0.0000, -0.0000, -0.0297, -0.0000, -0.0000,
		   -0.0000,  0.0000,  0.0000],
		  [-0.0000,  0.0000, -0.0451,  0.0000,  0.0000, -0.0000, -0.0067,
		    0.0000, -0.0244, -0.0000],
		  [ 0.0000, -0.0000,  0.0000, -0.0119,  0.0000, -0.0000,  0.0000,
		   -0.0000,  0.0000, -0.0000]],
		 [[-0.0000,  0.0000,  0.0000, -0.0000,  0.0000,  0.0466,  0.0000,
		    0.0000, -0.0000,  0.0236],
		  [-0.0000,  0.0000, -0.0040, -0.0054, -0.0000, -0.0000, -0.0000,
		   -0.0000,  0.0000,  0.0000],
		  [-0.0351,  0.0000, -0.0000,  0.0000,  0.0000, -0.0000, -0.0067,
		    0.0308, -0.0244, -0.0000],
		  [ 0.0000, -0.0073,  0.0000, -0.0000,  0.0229, -0.0000,  0.0000,
		   -0.0000,  0.0000, -0.0000]]]], 4)


def test_space_func_raw_saturation_mutagenesis_multihead(X, device):
	# The reference and the edited predictions, each with one entry per output
	# of the model.
	torch.manual_seed(0)
	model = ConvDense()
	kwargs = dict(func=saturation_mutagenesis, raw_outputs=True, device=device,
		additional_func_kwargs={"start": 48, "end": 51})

	y_before, y_afters = space(model, X[:2], ["ACGTC", "GAGA"], [[1], [5], [7]],
		**kwargs)
	assert [[y.shape for y in ys] for ys in y_afters] == [
		[(2, 3, 12, 98), (2, 3, 3)], [(2, 3, 4, 3, 12, 98), (2, 3, 4, 3, 3)]]

	y_after = space(model, X[:2], ["ACGTC", "GAGA"], [[5]], **kwargs).y_afters
	for i in range(2):
		for j in range(2):
			assert torch.equal(y_afters[i][j][:, 1], y_after[i][j][:, 0])


def test_space_rejects_empty_X():
	from tangermeme.space import space
	torch.manual_seed(0)
	model = FlattenDense()
	X = torch.zeros(0, 4, 100, dtype=torch.float32)
	with pytest.raises(ValueError, match="at least one example"):
		space(model, X, ["ACGT", "ACGT"], spacing=[[1]])


def test_space_rejects_device_mismatch():
	# This used to fail inside multisubstitute(). String motifs are encoded on
	# the CPU and skip the check, and `meta` lets the test run without CUDA.
	torch.manual_seed(0)
	model = FlattenDense()
	X = random_one_hot((2, 4, 100), random_state=0).type(torch.float32)
	motif_meta = torch.zeros(1, 4, 5, device='meta')
	motif_str = "ACGTC"

	with pytest.raises(ValueError, match="same device"):
		space(model, X, [motif_str, motif_meta], spacing=[[1]])


def test_space_returns_named_tuple(X, device):
	from tangermeme.space import SpaceResult

	torch.manual_seed(0)
	model = FlattenDense()
	spacing = torch.tensor([[5]], dtype=torch.int32)

	result = space(model, X, motifs=["ACGT", "ACGT"], spacing=spacing,
		device=device)

	y_before, y_afters = result
	assert torch.equal(result.y_before, y_before)
	assert torch.equal(result.y_afters, y_afters)
	assert isinstance(result, SpaceResult)
	assert isinstance(result, tuple)


###
# A PackedSequence gives the predictions of its one-hot encoding, and a
# function of the user's is given the int8 one-hot encoding of the packed
# copies that space makes.


_PREDICT_SPY = Spy(predict, 1)


@pytest.mark.parametrize("func", [predict, _PREDICT_SPY], ids=["predict",
	"spy"])
def test_space_packed(X, func, device):
	torch.manual_seed(0)
	model = FlattenDense()
	X = X.clone()
	X[5, :, 50:55] = 0
	motifs, spacing = ["ACG", "TTNA"], [[2], [5], [9]]

	check_packed(lambda X_: space(model, X_, motifs, spacing, func=func,
		device=device), X, [func] if func is _PREDICT_SPY else [])
