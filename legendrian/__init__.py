"""
Legendrian knot and link invariants, with an object-oriented interface.

The implementation, with an overview of the input formats, is in
legendrian/core.py; the knot and link atlases are in legendrian/data/.
This file lists the public API.
"""

import sys
import types
from typing import TYPE_CHECKING

from . import core
from .core import (
    ATLAS,
    AugSearchLimitError,
    Augmentation,
    DGA,
    GroundRing,
    Leg,
    split_augmentation,
    twisted_2cable,
    two_copy,
    two_copy_shifted,
    whitehead_double,
)

if TYPE_CHECKING:  # at runtime these are forwarded to core; see below
    from .core import (DEFAULT_AUG_SEARCH_LIMIT, DEFAULT_GROUND_RING,
                       DEFAULT_ONE_AUG_NODE_LIMIT)

__version__ = "1.0.0"

__all__ = [
    'ATLAS', 'AugSearchLimitError', 'Augmentation', 'DGA', 'GroundRing', 'Leg',
    'split_augmentation', 'twisted_2cable', 'two_copy', 'two_copy_shifted',
    'whitehead_double',
    'DEFAULT_GROUND_RING', 'DEFAULT_AUG_SEARCH_LIMIT', 'DEFAULT_ONE_AUG_NODE_LIMIT',
]

# Settings that core reads at call time. They live only in core, and the
# package forwards reads and writes to it, so that for example
# `legendrian.DEFAULT_GROUND_RING = GroundRing.Zn(5)` changes the default
# everywhere (a plain re-export would be a separate copy that core never reads).
_SETTINGS = frozenset({'DEFAULT_GROUND_RING', 'DEFAULT_AUG_SEARCH_LIMIT',
                       'DEFAULT_ONE_AUG_NODE_LIMIT'})


class _Package(types.ModuleType):
    def __getattr__(self, name):
        if name in _SETTINGS:
            return getattr(core, name)
        raise AttributeError(f"module 'legendrian' has no attribute {name!r}")

    def __setattr__(self, name, value):
        if name in _SETTINGS:
            setattr(core, name, value)
        else:
            super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in _SETTINGS:
            raise AttributeError(f"cannot delete the setting {name!r}; assign "
                                 f"to it instead")
        super().__delattr__(name)

    def __dir__(self):
        return sorted(set(super().__dir__()) | _SETTINGS)


sys.modules[__name__].__class__ = _Package
