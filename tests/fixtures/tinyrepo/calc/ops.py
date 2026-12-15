"""Tiny module used as TestPilot's test fixture."""


def add(a, b):
    return a + b


def clamp(x, lo, hi):
    """Clamp x into [lo, hi]."""
    if lo > hi:
        raise ValueError("lo must be <= hi")
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def safe_div(a, b):
    if b == 0:
        return None
    return a / b


class Stack:
    def __init__(self):
        self.items = []

    def push(self, x):
        self.items.append(x)

    def pop(self):
        if not self.items:
            raise IndexError("pop from empty stack")
        return self.items.pop()
