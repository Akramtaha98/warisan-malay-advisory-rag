import sys
from math import sqrt

def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)

if __name__ == "__main__":
    rows = [("base declines sufficient", 1, 39), ("base answers insufficient", 28, 39), ("base declines partly", 5, 38),
            ("adapter declines sufficient", 22, 39), ("adapter answers insufficient", 0, 39), ("adapter declines partly", 36, 38),
            ("gate declines sufficient", 39, 39), ("gate answers insufficient", 0, 39), ("gate declines partly", 38, 38)]
    for name, k, n in rows:
        lo, hi = wilson(k, n)
        print(f"{name}: {k}/{n} = {100*k/n:.1f}% [{100*lo:.1f}, {100*hi:.1f}]")
