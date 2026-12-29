"""0-1 knapsack solver for 15%-budget shot selection."""


def knapsack_01(capacity, weights, values):
    """Return sorted indices of selected shots maximizing total importance within capacity."""
    n = len(weights)
    dp = [[0.0 for _ in range(capacity + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        wi = int(weights[i - 1])
        vi = float(values[i - 1])
        for w in range(1, capacity + 1):
            if wi <= w:
                dp[i][w] = max(vi + dp[i - 1][w - wi], dp[i - 1][w])
            else:
                dp[i][w] = dp[i - 1][w]

    selected = []
    w = capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            selected.insert(0, i - 1)
            w -= int(weights[i - 1])
    return selected
