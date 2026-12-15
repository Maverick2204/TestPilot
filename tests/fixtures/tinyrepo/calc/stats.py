from calc.ops import safe_div


def mean(xs):
    return safe_div(sum(xs), len(xs))
