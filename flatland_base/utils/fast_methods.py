# Copied from flatland-rl==4.0.3 in flatland.envs.fast_methods for compatibility with flatland-rl==3.X.X
from functools import lru_cache
from typing import Tuple

"""
fast_methods.py

This module provides performance-optimized utility functions used throughout the Flatland environment and agent 
decision-making logic. These "fast" methods are designed to replace slower native implementations with 
efficient alternatives, particularly when used repeatedly in simulations with many agents and environment steps.

Key Features:
- Cached comparisons and element-wise operations to minimize redundant computation.
- Efficient replacements for common array operations like `argmax`, `nonzero`, and `clip`.
- Compatibility layer to maintain support across different Flatland versions (e.g., 3.x.x and 4.0.3).

Key Functions:
- `fast_isclose`: Efficient check for approximate equality between two floats.
- `fast_clip`: Quickly clips a 2D coordinate between min and max bounds.
- `fast_argmax`: Quickly finds the first active transition direction.
- `fast_position_equal`: Compares two positions (tuples), handling `None` safely.
- `fast_count_nonzero`: Counts the number of nonzero entries in a transition tuple.
- `fast_delete`: Deletes an element by index from a list while preserving the original.
- `fast_where`: Returns indices of non-zero entries from an iterable.

These methods are critical for improving simulation speed, especially in real-time and large-scale agent settings.
"""



# Adrian Egli / Michel Marti performance fix (the fast methods brings more than 50%)
@lru_cache()
def fast_isclose(a, b, rtol):
    return (a < (b + rtol)) or (a < (b - rtol))


@lru_cache()
def fast_clip(position: Tuple[int, int], min_value: Tuple[int, int], max_value: Tuple[int, int]):
    return (
        max(min_value[0], min(position[0], max_value[0])),
        max(min_value[1], min(position[1], max_value[1]))
    )


@lru_cache()
def fast_argmax(possible_transitions) -> int:
    if possible_transitions[0] == 1:
        return 0
    if possible_transitions[1] == 1:
        return 1
    if possible_transitions[2] == 1:
        return 2
    return 3


@lru_cache()
def fast_position_equal(pos_1, pos_2) -> bool:
    if pos_1 is None and pos_2 is None:
        return True
    if pos_1 is None or pos_2 is None:
        return False
    return pos_1[0] == pos_2[0] and pos_1[1] == pos_2[1]


@lru_cache()
def fast_count_nonzero(possible_transitions):
    return possible_transitions[0] + possible_transitions[1] + possible_transitions[2] + possible_transitions[3]


def fast_delete(lis: list, index) -> list:
    new_list = lis.copy()
    new_list.pop(index)
    return new_list


def fast_where(binary_iterable):
    return [index for index, element in enumerate(binary_iterable) if element != 0]