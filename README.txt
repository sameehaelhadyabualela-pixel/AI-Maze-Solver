AI Maze Solver - Split Version

Files:
1) Algorithm.py
   Contains maze generation, BFS, UCS, A*, Machine Learning guidance,
   Hill Climbing, Genetic Algorithm, and model preparation.
   This is the file to study and discuss.

2) GUI.py
   Contains the graphical interface only. The interface imports the
   algorithms from Algorithm.py. This is the file not required for
   the algorithm discussion.

3) Models.py and ai_models.npz
   The trained Decision Tree and Random Forest, the Hill Climbing and Genetic
   Algorithm weights and the model scores, saved as plain numpy arrays (no pickle).
   Models.py loads them without importing scikit-learn, so the game opens fast.
   Predictions are identical to scikit-learn's.

Run:
- Keep GUI.py, Algorithm.py, Models.py, ai_models.npz and the assets folder together.
- Install the required packages:
  pip install numpy pillow
  (scikit-learn is needed only to retrain: pip install scikit-learn)
- Run:
  python GUI.py

Editing the maze:
- Start a game.
- In the left panel, choose Edit Maze.
- Choose Set Start, Set Goal, Add Wall, or Remove Wall.
- Click a cell in the maze to apply the selected edit.
- Choose Off to stop editing.
- Start and goal cannot be placed on a wall.
- Generate Maze creates a new maze and restores the default start
  (top-left) and goal (bottom-right).

The visual design and the existing game screens are retained.

Fixes in this build:
- Added the missing random import used by maze generation.
- Solve now starts a fresh search without rebuilding/resetting the arena screen.
- The current maze and edited start/goal positions are preserved when solving.


Latest fixes:
- The solution route is drawn as separate neighboring-cell segments, preventing an incorrect diagonal line.
- Maze Editor now has Set Start, Set Goal, and Toggle Wall.
- In Toggle Wall mode, click an open cell to add a wall; click a wall to remove it.
- Start and Goal can be placed on any cell and that cell is made walkable.
- Editing cancels any running animation and clears the old search result.
- Algorithm.py was shortened and organized while keeping all seven algorithms:
  BFS, UCS, A*, A* + Decision Tree, A* + Random Forest,
  Weighted A* + HC, Weighted A* + GA.

Latest fixes:
- If the selected algorithm cannot reach the goal, the Live Statistics panel displays NO PATH.
- Button labels automatically shrink to fit their button rectangles, including the Maze Editor selector.

Startup speed improvement:
- ai_models.npz is included with the project, so the models are never trained when the
  game opens (see Models.py).


Review fixes (this build):
- A* + Decision Tree / Random Forest: the models now predict the remaining COST to the goal
  (regression) and that prediction is used as the A* heuristic (clipped from below by the
  Manhattan distance). Before, the model only broke ties. One batch prediction per search
  replaces one predict() call per node (about 30x faster). The learned heuristic is not
  guaranteed admissible, so these two algorithms can return a path slightly above the optimum.
- Training data now uses every reachable cell, several goals per maze, more maze sizes and both
  uniform and weighted costs (it used to see only cells on the optimal path, right/down moves).
- "ML accuracy" is now R2 of the cost prediction, shown next to the Manhattan baseline R2.
- Weighted A*: weight range is 1..5, the objective penalises non-optimal cost more, UCS baselines
  are computed once, and every weight is evaluated at most once.
- Genetic Algorithm: fitness is evaluated lazily instead of pre-computing a table of all weights.
  HC and GA can still end on the same weight when both find the best one.
- Explored counts show distinct cells (re-expansions are not counted twice).
- BFS has its own function; UCS / A* / Weighted A* share one search function.
- Compare / Performance screens evaluate uniform mazes when Movement Cost = Uniform.
- ai_models.npz is only reused while Algorithm.py is unchanged. If the file is missing,
  damaged, or Algorithm.py was edited, it is rebuilt automatically (needs scikit-learn).
- GUI: replaced the fake "stats label" hack with a real status method.

Algorithm update:
- All seven algorithms are retained.
- Decision Tree and Random Forest are direction classifiers: for every cell they predict
  which of the 4 moves is a promising one, learned from exactly solved mazes (all reachable
  cells, several goals per maze, uniform and weighted costs, sizes 5-20).
- The predicted probability is used only to order cells with the same A* score. Manhattan
  distance remains the heuristic, so both learned A* versions keep the optimal path cost.
- ML accuracy = share of cells where the predicted move is an optimal move, shown next to a
  simple greedy baseline (step along the axis with the larger remaining distance).
- Compare / Performance evaluate 20 unseen, solvable mazes of the size and obstacle density
  chosen in Game Setup (Easy / Medium / Hard or custom), with uniform or weighted costs.
- Weighted A* remains guided by the HC or GA selected weight.

Startup:
- The window and the "Loading AI models..." screen appear immediately; Algorithm.py is
  imported after the window is shown.
- Loading the ready-made models takes about 0.1 s (it used to take about 0.9 s, or 2+ s on
  a cold start, because scikit-learn had to be imported).
- Rebuilding the models (missing file or edited Algorithm.py) takes about 2 s once.
- Start Game / Generate Maze take a few milliseconds even at 20x20 with 45% obstacles.
