"""Nano Baseline (182 B): Center-Proximity Greedy Move vs 194K-Param HexConvNet."""
import numpy as np


class HexAgent:
    def select_move(self, board, player):
        rs, cs = np.where(board == 0)
        i = int(np.argmin(np.abs(rs - 3) + np.abs(cs - 3)))
        return int(rs[i]), int(cs[i])
