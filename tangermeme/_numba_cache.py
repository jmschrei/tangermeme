# _numba_cache.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""
numba's on-disk cache, with each entry checked against its signature when it
is loaded. Adapted from figwig's module of the same name.

numba files each compiled signature of a kernel in the first data file its
index does not use, with no lock between processes. Two processes that save
two signatures of one kernel at once can take the same data file, which
leaves one signature filed with the machine code of the other. A process that
loads that entry fails with "can't unbox array from PyObject into native
value", and so does every later one until the cache is cleared. The caches
here pass over such an entry, so numba compiles the signature again and its
save puts the right code in the data file.
"""

import numba

from numba.core import sigutils
from numba.core.caching import FunctionCache
from numba.core.typing.templates import Signature


# What _CheckedCache uses of numba's cache, which is not public.
_PARTS = ('_load_overload', '_index_key', '_impl', '_cache_file', '_enabled')


class _CheckedCache(FunctionCache):
	"""numba's cache of a kernel, loading an entry only when the code it holds
	is for the signature it is filed under."""

	def _load_overload(self, sig, target_context):
		if not self._enabled:
			return None

		key = self._index_key(sig, target_context.codegen())
		data = self._cache_file.load(key)
		if data is None or not _holds(data, sig):
			return None

		return self._impl.rebuild(target_context, data)


def _holds(data, sig):
	"""Whether a cache entry is for `sig`. An entry whose signature cannot be
	found is taken as it is, as numba does."""

	held = None
	if isinstance(data, tuple):
		held = next((x for x in data if isinstance(x, Signature)), None)
	if held is None:
		return True

	args, return_type = sigutils.normalize_signature(sig)
	return tuple(held.args) == tuple(args) and (return_type is None or
		held.return_type == return_type)


def _check_cache_loads(namespace):
	"""Make every kernel in a module's namespace check the entries its cache
	loads. A module calls it on `globals()` after its last kernel. A kernel
	is left with numba's own cache where a version of numba lacks a part that
	`_CheckedCache` uses."""

	for value in list(namespace.values()):
		if not isinstance(value, numba.core.dispatcher.Dispatcher):
			continue

		cache = value._cache
		if type(cache) is FunctionCache and all(hasattr(cache, part)
				for part in _PARTS):
			cache.__class__ = _CheckedCache
