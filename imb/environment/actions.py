"""Action definitions for both agents."""

from enum import IntEnum


class AttackerAction(IntEnum):
    WAIT = 0
    MOVE = 1
    APPROACH_TARGET = 2


class DefenderAction(IntEnum):
    WAIT = 0
    MONITOR = 1
    CONTAIN = 2
