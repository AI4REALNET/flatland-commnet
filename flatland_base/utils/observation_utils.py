import numpy as np
from flatland.envs.observations import TreeObsForRailEnv
import random

"""
observation_utils.py

This module contains utility functions for handling and normalizing tree-based observations in the Flatland
environment. It is tailored to transform complex tree-structured observation data into flattened, normalized
feature vectors suitable for use in reinforcement learning pipelines.

Functions:
----------
- max_lt(seq, val):
    Finds the largest value in `seq` that is less than `val`.

- min_gt(seq, val):
    Finds the smallest value in `seq` that is greater than `val`.

- norm_obs_clip(obs, clip_min, clip_max, fixed_radius, normalize_to_range):
    Clips and optionally normalizes observation values to a target range.

- _split_node_into_feature_groups(node):
    Separates observation features of a single node into logical groups (distance, agent presence, etc.).

- _split_subtree_into_feature_groups(node, current_tree_depth, max_tree_depth):
    Recursively extracts feature groups from all nodes in a tree from a given node.

- split_tree_into_feature_groups(tree, max_tree_depth):
    Extracts and flattens the entire observation tree into three feature arrays.

- normalize_observation(observation, max_depth, observation_radius):
    Converts tree-structured observations into a fixed-length, normalized 1D NumPy array.

- get_observation_size(max_depth):
    Computes the total number of features in a full tree of given depth.

Usage:
------
These functions are essential for preparing Flatland observations for consumption by neural network agents.
They handle edge cases such as missing children, NaNs, and variable observation structures.
"""



def max_lt(seq, val):
    """
    Return greatest item in seq for which item < val applies.
    None is returned if seq was empty or all items in seq were >= val.
    """
    max = 0
    idx = len(seq) - 1
    while idx >= 0:
        if seq[idx] < val and seq[idx] >= 0 and seq[idx] > max:
            max = seq[idx]
        idx -= 1
    return max


def min_gt(seq, val):
    """
    Return smallest item in seq for which item > val applies.
    None is returned if seq was empty or all items in seq were >= val.
    """
    min = np.inf
    idx = len(seq) - 1
    while idx >= 0:
        if seq[idx] >= val and seq[idx] < min:
            min = seq[idx]
        idx -= 1
    return min


def norm_obs_clip(obs, clip_min=-1, clip_max=1, fixed_radius=0, normalize_to_range=False):
    """
    This function returns the difference between min and max value of an observation
    :param obs: Observation that should be normalized
    :param clip_min: min value where observation will be clipped
    :param clip_max: max value where observation will be clipped
    :return: returnes normalized and clipped observatoin
    """
    if fixed_radius > 0:
        max_obs = fixed_radius
    else:
        max_obs = max(1, max_lt(obs, 1000)) + 1

    min_obs = 0  # min(max_obs, min_gt(obs, 0))
    if normalize_to_range:
        min_obs = min_gt(obs, 0)
    if min_obs > max_obs:
        min_obs = max_obs
    if max_obs == min_obs:
        return np.clip(np.array(obs) / max_obs, clip_min, clip_max)
    norm = np.abs(max_obs - min_obs)
    return np.clip((np.array(obs) - min_obs) / norm, clip_min, clip_max)


def _split_node_into_feature_groups(node) -> (np.ndarray, np.ndarray, np.ndarray):
    data = np.zeros(6)
    distance = np.zeros(1)
    agent_data = np.zeros(4)

    data[0] = node.dist_own_target_encountered
    data[1] = node.dist_other_target_encountered
    data[2] = node.dist_other_agent_encountered
    data[3] = node.dist_potential_conflict
    data[4] = node.dist_unusable_switch
    data[5] = node.dist_to_next_branch

    distance[0] = node.dist_min_to_target

    agent_data[0] = node.num_agents_same_direction
    agent_data[1] = node.num_agents_opposite_direction
    agent_data[2] = node.num_agents_malfunctioning
    agent_data[3] = node.speed_min_fractional

    return data, distance, agent_data


def _split_subtree_into_feature_groups(node, current_tree_depth: int, max_tree_depth: int) -> (np.ndarray, np.ndarray, np.ndarray):
    if node == -np.inf:
        remaining_depth = max_tree_depth - current_tree_depth
        # reference: https://stackoverflow.com/questions/515214/total-number-of-nodes-in-a-tree-data-structure
        num_remaining_nodes = int((4 ** (remaining_depth + 1) - 1) / (4 - 1))
        return [-np.inf] * num_remaining_nodes * 6, [-np.inf] * num_remaining_nodes, [-np.inf] * num_remaining_nodes * 4

    data, distance, agent_data = _split_node_into_feature_groups(node)

    if not node.childs:
        return data, distance, agent_data

    for direction in TreeObsForRailEnv.tree_explored_actions_char:
        sub_data, sub_distance, sub_agent_data = _split_subtree_into_feature_groups(node.childs[direction], current_tree_depth + 1, max_tree_depth)
        data = np.concatenate((data, sub_data))
        distance = np.concatenate((distance, sub_distance))
        agent_data = np.concatenate((agent_data, sub_agent_data))

    return data, distance, agent_data


def split_tree_into_feature_groups(tree, max_tree_depth: int) -> (np.ndarray, np.ndarray, np.ndarray):
    """
    This function splits the tree into three difference arrays of values
    """
    data, distance, agent_data = _split_node_into_feature_groups(tree)

    for direction in TreeObsForRailEnv.tree_explored_actions_char:
        sub_data, sub_distance, sub_agent_data = _split_subtree_into_feature_groups(tree.childs[direction], 1, max_tree_depth)
        data = np.concatenate((data, sub_data))
        distance = np.concatenate((distance, sub_distance))
        agent_data = np.concatenate((agent_data, sub_agent_data))

    return data, distance, agent_data

"""
def normalize_observation(observation, tree_depth: int, observation_radius=0):
    
    #This function normalizes the observation used by the RL algorithm

    data, distance, agent_data = split_tree_into_feature_groups(observation, tree_depth)

    data = norm_obs_clip(data, fixed_radius=observation_radius)
    distance = norm_obs_clip(distance, normalize_to_range=True)
    agent_data = np.clip(agent_data, -1, 1)
    normalized_obs = np.concatenate((np.concatenate((data, distance)), agent_data))
    return normalized_obs"
    """
def get_observation_size(max_depth):
    # Berechnet die exakte Größe basierend auf der Baumtiefe
    # Formel: 11 * (4^(max_depth+1) - 1) / 3
    return 11 * ((4 ** (max_depth + 1) - 1) // 3)


def normalize_observation(observation, max_depth, observation_radius=0):
    """Normalisiert die Tree Observation zu einem festen Feature-Vektor der Länge 252."""
    # Feste Größe für max_depth=2 (berechnet basierend auf der Baumstruktur)
    FIXED_SIZE = 252  
    
    if observation is None:
        return np.zeros(FIXED_SIZE, dtype=np.float32)

    # Rekursive Funktion zur Extraktion der Baumdaten
    def recurse(tree, current_depth=0):
        if tree is None or current_depth > max_depth:
            return []

        # Basis-Features jedes Knotens (11 Werte)
        node_features = [
            tree.dist_own_target_encountered,
            tree.dist_other_target_encountered,
            tree.dist_other_agent_encountered,
            tree.dist_potential_conflict,
            tree.dist_unusable_switch,
            tree.dist_to_next_branch,
            tree.dist_min_to_target,
            tree.num_agents_same_direction,
            tree.num_agents_opposite_direction,
            tree.num_agents_malfunctioning,
            tree.speed_min_fractional,
            tree.num_agents_ready_to_depart
        ]

        # Rekursion für alle Richtungen (L, F, R, B)
        for direction in ["L", "F", "R", "B"]:
            child = tree.childs.get(direction)
            if child is not None and isinstance(child, type(tree)):
                node_features.extend(recurse(child, current_depth + 1))
            else:
                # Platzhalter für fehlende Kinder
                node_features.extend([0.0] * 11 * (4 ** (max_depth - current_depth)))

        return node_features

    # Daten extrahieren
    data = recurse(observation)
    
    # Auf feste Größe bringen
    if len(data) < FIXED_SIZE:
        data.extend([0.0] * (FIXED_SIZE - len(data)))
    elif len(data) > FIXED_SIZE:
        data = data[:FIXED_SIZE]

    # Sicherstellen, dass keine NaN/Inf Werte vorhanden sind
    normalized = np.nan_to_num(
        np.array(data, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    """
    # Debug-Ausgabe (nur gelegentlich)
    if random.random() < 0.001:  # 0.1% Chance
        print(f"\nObservation Debug:")
        print(f"Raw length: {len(data)}")
        print(f"First 10 features: {normalized[:10]}")
        print(f"Min: {np.min(normalized)}, Max: {np.max(normalized)}")
        print(f"NaN count: {np.isnan(normalized).sum()}")
        """
    
    return normalized


