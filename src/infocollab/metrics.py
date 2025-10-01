from __future__ import annotations

import itertools
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Set, Tuple

from .compression import coalition_value_bits_saved, per_token_bits_saved
from .oracles import MixtureOracle, Oracle


def powerset(iterable: Iterable[str]) -> List[Tuple[str, ...]]:
    s = list(iterable)
    return [tuple()] + [subset for r in range(1, len(s) + 1) for subset in itertools.combinations(s, r)]


def shapley_values(players: Sequence[str], v: Mapping[frozenset, float]) -> Dict[str, float]:
    n = len(players)
    factorial = [1]
    for i in range(1, n + 1):
        factorial.append(factorial[-1] * i)
    denom = float(factorial[n])

    phi: Dict[str, float] = {p: 0.0 for p in players}
    players_set = set(players)
    for i in players:
        others = list(players_set - {i})
        for r in range(0, len(others) + 1):
            for S in itertools.combinations(others, r):
                S_set = frozenset(S)
                with_i = frozenset(set(S) | {i})
                coeff = (factorial[r] * factorial[n - r - 1]) / denom
                marginal = v.get(with_i, 0.0) - v.get(S_set, 0.0)
                phi[i] += coeff * marginal
    return phi


def shapley_interaction_pair(players: Sequence[str], v: Mapping[frozenset, float], i: str, j: str) -> float:
    if i == j:
        return 0.0
    n = len(players)
    others = [p for p in players if p not in (i, j)]
    # coefficient: |S|!(n-|S|-2)! / (n-1)!
    factorial = [1]
    for k in range(1, n + 1):
        factorial.append(factorial[-1] * k)
    denom = float(factorial[n - 1])

    interaction = 0.0
    for r in range(0, len(others) + 1):
        for S in itertools.combinations(others, r):
            S_set = frozenset(S)
            S_i = frozenset(set(S) | {i})
            S_j = frozenset(set(S) | {j})
            S_ij = frozenset(set(S) | {i, j})
            coeff = (factorial[r] * factorial[n - r - 2]) / denom
            delta = v.get(S_ij, 0.0) - v.get(S_i, 0.0) - v.get(S_j, 0.0) + v.get(S_set, 0.0)
            interaction += coeff * delta
    return interaction


def build_coalition_values(
    tokens: Sequence[str],
    player_oracles: Mapping[str, Oracle],
    baseline_oracle: Oracle,
) -> Dict[frozenset, float]:
    players = list(player_oracles.keys())
    values: Dict[frozenset, float] = {}
    for subset in powerset(players):
        if not subset:
            values[frozenset()] = 0.0
            continue
        oracles = [player_oracles[p] for p in subset]
        mixture = MixtureOracle(oracles)
        val = coalition_value_bits_saved(tokens, mixture, baseline_oracle)
        values[frozenset(subset)] = val
    return values


def per_token_owner(
    tokens: Sequence[str],
    player_oracles: Mapping[str, Oracle],
    baseline_oracle: Oracle,
) -> List[str]:
    # Winner-take-all by max bits saved per token among singletons
    players = list(player_oracles.keys())
    bits_saved_by_player: Dict[str, List[float]] = {
        p: per_token_bits_saved(tokens, player_oracles[p], baseline_oracle) for p in players
    }
    owners: List[str] = []
    for t_idx in range(len(tokens)):
        best_player = None
        best_value = 0.0
        tie = False
        for p in players:
            v = bits_saved_by_player[p][t_idx]
            if v > best_value + 1e-9:
                best_value = v
                best_player = p
                tie = False
            elif abs(v - best_value) <= 1e-9 and v > 0.0 and best_player is not None and p != best_player:
                tie = True
        if tie or best_value <= 0.0:
            owners.append("shared")
        else:
            owners.append(best_player if best_player is not None else "shared")
    return owners
