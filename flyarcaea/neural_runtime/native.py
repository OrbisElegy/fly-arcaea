"""Optional fused dense update. The Python runtime retains the signed synapse and spike rules."""

import ctypes
from pathlib import Path

import numpy as np

from ..brain import _THRESHOLD_MV
from .runtime import NeuralRuntime, _NO_SPIKES


class NativeRuntime(NeuralRuntime):
    """Use an explicitly selected, locally built native_leak library."""

    def __init__(self, brain, library, *, probe_indices=()):
        self._library = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        self._leak = self._library.flyarcaea_leak_v1
        self._leak.restype = ctypes.c_uint8
        self._leak.argtypes = [
            ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ]
        super().__init__(brain, probe_indices=probe_indices)

    def reset(self):
        super().reset()
        self._vm_ptr = self._vm.ctypes.data
        self._conductance_ptr = self._conductance.ctypes.data

    def _execute_step(self, step):
        self._integrated_steps += 1
        crossed = self._leak(self.n_neurons, self._vm_ptr, self._conductance_ptr,
                             self._membrane_decay, self._conductance_decay, self._gain,
                             _THRESHOLD_MV)
        cues = self._apply_cues(step)
        spiking = np.flatnonzero(self._vm > _THRESHOLD_MV) if crossed or cues else _NO_SPIKES
        self._propagate_spikes(step, spiking)
