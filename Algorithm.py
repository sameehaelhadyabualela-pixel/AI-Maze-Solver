import heapq
import random
import time
from collections import deque

import numpy as np

import Models

DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ALGORITHMS = [
    'BFS', 'UCS', 'A*', 'A* + Decision Tree', 'A* + Random Forest',
    'Weighted A* + HC', 'Weighted A* + GA'
]
WEIGHTS = [1 + i * .25 for i in range(17)]


def create_maze(size, density, rng):
    maze = [[0 if rng.random() < density else rng.randint(1, 5)
             for _ in range(size)] for _ in range(size)]
    maze[0][0] = maze[-1][-1] = 1
    return maze


def to_uniform(maze):
    return [[int(cell > 0) for cell in row] for row in maze]


def neighbors(maze, cell):
    r, c = cell
    for dr, dc in DIRECTIONS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < len(maze) and 0 <= nc < len(maze[0]) and maze[nr][nc] > 0:
            yield nr, nc


def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def bfs(maze, start, goal):
    parent, cost = {start: None}, {start: 0}
    queue, explored = deque([start]), []
    while queue:
        cell = queue.popleft()
        explored.append(cell)
        if cell == goal:
            break
        for nxt in neighbors(maze, cell):
            if nxt not in parent:
                parent[nxt] = cell
                cost[nxt] = cost[cell] + maze[nxt[0]][nxt[1]]
                queue.append(nxt)
    return parent, cost, explored


def features(maze, goal):
    # One row per cell: offset to goal, Manhattan distance, own cost, 4 neighbour costs.
    grid = np.asarray(maze, dtype=float)
    rows, cols = np.indices(grid.shape)
    dr, dc = goal[0] - rows, goal[1] - cols
    padded = np.pad(grid, 1)
    around = [padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]]
    return np.stack([dr.ravel(), dc.ravel(), (abs(dr) + abs(dc)).ravel(), grid.ravel(),
                     *[x.ravel() for x in around]], axis=1)


def direction_probs(model, maze, goal):
    # Probability that each of the 4 moves is a good move, for every cell (one batch call).
    probs = np.zeros((len(maze) * len(maze[0]), 4))
    probs[:, model.classes_] = model.predict_proba(features(maze, goal))
    return probs.reshape(len(maze), len(maze[0]), 4)


def best_first(maze, start, goal, weight=1, model=None):
    # UCS (weight 0), A* (weight 1) and Weighted A* share this loop.
    # The model only orders cells with the SAME f-score, so A* keeps its optimal cost.
    parent, cost = {start: None}, {start: 0}
    explored, closed = [], set()
    probs = direction_probs(model, maze, goal) if model is not None else None
    heap = [(weight * heuristic(start, goal), 0, 0, start)]

    while heap:
        _, _, current_cost, cell = heapq.heappop(heap)
        if current_cost != cost[cell]:
            continue
        if cell not in closed:
            closed.add(cell)
            explored.append(cell)
        if cell == goal:
            break
        for nxt in neighbors(maze, cell):
            new_cost = current_cost + maze[nxt[0]][nxt[1]]
            if new_cost < cost.get(nxt, float('inf')):
                parent[nxt], cost[nxt] = cell, new_cost
                tie = 0 if probs is None else 1 - probs[cell[0], cell[1], DIRECTIONS.index((nxt[0] - cell[0], nxt[1] - cell[1]))]
                heapq.heappush(heap, (new_cost + weight * heuristic(nxt, goal), tie, new_cost, nxt))
    return parent, cost, explored


def solve(maze, algorithm, model=None, weight=1, start=None, goal=None):
    if start is None:
        start = (0, 0)
    if goal is None:
        goal = (len(maze) - 1, len(maze[0]) - 1)
    begin = time.perf_counter()

    if algorithm == 'BFS':
        parent, cost, explored = bfs(maze, start, goal)
    else:
        model = model if algorithm.endswith(('Decision Tree', 'Random Forest')) else None
        factor = 0 if algorithm == 'UCS' else weight if algorithm.startswith('Weighted A*') else 1
        parent, cost, explored = best_first(maze, start, goal, factor, model)

    path, cell = [], goal if goal in parent else None
    while cell is not None:
        path.append(cell)
        cell = parent[cell]
    return path[::-1], explored, cost.get(goal), (time.perf_counter() - begin) * 1000


def make_group(seed, count, sizes=(8, 12, 16), mixed=False):
    rng = random.Random(seed)
    mazes = [create_maze(sizes[i % len(sizes)], [.10, .20, .30][(i // len(sizes)) % 3], rng)
             for i in range(count)]
    return [to_uniform(m) if mixed and i % 2 else m for i, m in enumerate(mazes)]


def evaluation_group(size, density, count=20, seed=30):
    # Unseen, solvable mazes of the chosen size / difficulty (the same rule the game uses).
    rng, mazes = random.Random(seed + size), []
    while len(mazes) < count:
        maze = create_maze(size, density, rng)
        if solve(maze, 'BFS')[0]:
            mazes.append(maze)
    return mazes


def exact_costs(maze, goal):
    # Reverse Dijkstra: exact remaining cost from every reachable cell to the goal.
    distance, heap = {goal: 0}, [(0, goal)]
    while heap:
        value, cell = heapq.heappop(heap)
        if value != distance[cell]:
            continue
        for prev in neighbors(maze, cell):
            new_value = value + maze[cell[0]][cell[1]]
            if new_value < distance.get(prev, float('inf')):
                distance[prev] = new_value
                heapq.heappush(heap, (new_value, prev))
    return distance


def labelled_cells(mazes, goals_per_maze, seed):
    # Yields (feature row, set of optimal directions) for EVERY reachable cell of every maze,
    # learned from the exact solution, for several goals per maze.
    rng = random.Random(seed)
    for maze in mazes:
        n, m = len(maze), len(maze[0])
        cells = [(r, c) for r in range(n) for c in range(m) if maze[r][c]]
        for goal in [(n - 1, m - 1)] + rng.sample(cells, min(goals_per_maze - 1, len(cells))):
            x, dist = features(maze, goal), exact_costs(maze, goal)
            for r, c in (cell for cell in dist if cell != goal):
                moves = [(maze[r + dr][c + dc] + dist[(r + dr, c + dc)], i)
                         for i, (dr, dc) in enumerate(DIRECTIONS) if (r + dr, c + dc) in dist]
                yield x[r * m + c], {i for cost, i in moves if cost == min(moves)[0]}


def dataset(mazes, goals_per_maze=3, seed=0):
    pairs = [(row, d) for row, best in labelled_cells(mazes, goals_per_maze, seed) for d in best]
    return np.asarray([row for row, _ in pairs]), np.asarray([d for _, d in pairs])


def hit_rate(predict, mazes):
    # Share of cells where the predicted direction is one of the optimal directions.
    cells = list(labelled_cells(mazes, 1, 0))
    if not cells:
        return 0.0
    guesses = predict(np.asarray([row for row, _ in cells]))
    return sum(g in best for g, (_, best) in zip(guesses, cells)) / len(cells)


def greedy_direction(x):
    # Baseline: step along the axis with the larger remaining distance to the goal.
    return [(1 if r > 0 else 0) if abs(r) >= abs(c) else (3 if c > 0 else 2) for r, c in x[:, :2]]


def objective_for(mazes):
    # UCS is calculated once; lower score means fewer explored cells and lower cost.
    base = []
    for maze in mazes:
        path, nodes, cost, _ = solve(maze, 'UCS')
        if path:
            base.append((maze, len(nodes), cost))
    cache = {}

    def objective(weight):
        if weight not in cache:
            scores = []
            for maze, old_nodes, old_cost in base:
                _, nodes, cost, _ = solve(maze, 'Weighted A*', weight=weight)
                scores.append(6 * cost / old_cost + len(nodes) / old_nodes)
            cache[weight] = sum(scores) / len(scores) if scores else float('inf')
        return cache[weight]
    return objective


def hill_climbing(objective):
    index = 0
    while True:
        choices = [i for i in (index - 1, index + 1) if 0 <= i < len(WEIGHTS)]
        best = min(choices, key=lambda i: objective(WEIGHTS[i]))
        if objective(WEIGHTS[best]) >= objective(WEIGHTS[index]):
            return WEIGHTS[index]
        index = best


def genetic_algorithm(objective, generations=8, size=8):
    rng = random.Random(42)
    population = [rng.choice(WEIGHTS) for _ in range(size)]
    for _ in range(generations):
        parents = sorted(population, key=objective)[:size // 2]
        population = parents[:]
        while len(population) < size:
            a, b = rng.sample(parents, 2)
            child = round((a + b) * 2) / 4 + rng.choice([-.25, 0, .25])
            population.append(max(1, min(5, child)))
    return min(population, key=objective)


def prepare():
    # Trains everything (needs scikit-learn, ~1-2 s). Returns
    # (models, [DT accuracy, RF accuracy, greedy-baseline accuracy], [HC, GA weights], test mazes)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    train = make_group(10, 120, (5, 8, 10, 12, 15, 16, 20), mixed=True)
    validation, test = make_group(20, 27), make_group(30, 45)
    x, y = dataset(train)
    models = [
        DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=42),
        RandomForestClassifier(n_estimators=25, max_depth=14, min_samples_leaf=5,
                               random_state=42, n_jobs=1)
    ]
    for model in models:
        model.fit(x, y)
    models = [Models.TreeEnsemble.from_sklearn(model) for model in models]
    scores = [hit_rate(model.predict, test) for model in models] + [hit_rate(greedy_direction, test)]
    objective = objective_for(validation)
    weights = [hill_climbing(objective), genetic_algorithm(objective)]
    return models, scores, weights, test


def get_models(path):
    # Fast start: load the ready-made models from `path`; train and save them only if missing.
    saved = Models.load(path)
    if saved is None:
        models, scores, weights, _ = prepare()
        saved = models, scores, weights
        try:
            Models.save(path, *saved)
        except OSError:
            pass
    return (*saved, make_group(30, 45))
