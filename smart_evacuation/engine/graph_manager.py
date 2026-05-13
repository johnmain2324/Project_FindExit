"""Core pathfinding engine for the Smart Evacuation System."""

import datetime
import json
import os

import networkx as nx
import numpy as np


class GraphManager:
    """
    Core pathfinding engine.

    State values stored in self.matrix:
        0 = Walkable
        1 = Obstacle  (wall / hard block)
        2 = Exit
        3 = Fire / Danger  (high-cost, not removed from graph)
    """

    FIRE_WEIGHT = 1000   # Cost assigned to edges adjacent to fire cells
    NORMAL_WEIGHT = 1

    def __init__(self, rows: int = 20, cols: int = 30):
        self.rows = rows
        self.cols = cols
        self._build_graph()

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build_graph(self):
        self.graph = nx.grid_2d_graph(self.rows, self.cols)
        for u, v in self.graph.edges():
            self.graph[u][v]['weight'] = self.NORMAL_WEIGHT
        self.matrix = np.zeros((self.rows, self.cols), dtype=np.int8)

    def reset(self):
        """Restore graph to a clean state (no obstacles, no fire)."""
        self._build_graph()

    # ------------------------------------------------------------------
    # Obstacle / fire management
    # ------------------------------------------------------------------

    def add_obstacle(self, r: int, c: int):
        """Hard-block a cell: remove it from the graph entirely."""
        if self._in_bounds(r, c) and (r, c) in self.graph:
            self.graph.remove_node((r, c))
            self.matrix[r][c] = 1

    def remove_obstacle(self, r: int, c: int):
        """Restore a previously blocked cell."""
        if self._in_bounds(r, c) and self.matrix[r][c] == 1:
            self.graph.add_node((r, c))
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if self._in_bounds(nr, nc) and (nr, nc) in self.graph:
                    self.graph.add_edge((r, c), (nr, nc), weight=self.NORMAL_WEIGHT)
            self.matrix[r][c] = 0

    def set_fire(self, r: int, c: int):
        """Mark a cell as fire: keep it in graph but make adjacent edges very costly."""
        if not self._in_bounds(r, c):
            return
        if (r, c) not in self.graph:
            return
        self.matrix[r][c] = 3
        for neighbor in list(self.graph.neighbors((r, c))):
            self.graph[(r, c)][neighbor]['weight'] = self.FIRE_WEIGHT

    def erase_cell(self, r: int, c: int):
        """Remove fire or obstacle from a cell, restoring it to walkable."""
        if not self._in_bounds(r, c):
            return
        state = self.matrix[r][c]
        if state == 1:
            self.remove_obstacle(r, c)
        elif state == 3:
            self.matrix[r][c] = 0
            if (r, c) in self.graph:
                for neighbor in list(self.graph.neighbors((r, c))):
                    self.graph[(r, c)][neighbor]['weight'] = self.NORMAL_WEIGHT

    def update_node_weight(self, r: int, c: int, state_type: int):
        """Legacy helper kept for compatibility."""
        if state_type == 3:
            self.set_fire(r, c)
        elif state_type == 1:
            self.add_obstacle(r, c)
        elif state_type == 0:
            self.erase_cell(r, c)

    # ------------------------------------------------------------------
    # Persistence  (JSON serialisation)
    # ------------------------------------------------------------------

    def save_to_file(self, grid_data: np.ndarray, filepath: str) -> bool:
        """
        Simplified save: convert 2D grid_data to JSON format.

        Args:
            grid_data: 2D numpy array representing the grid state
            filepath: Path to save the JSON file

        Returns:
            True on success, False on error
        """
        try:
            obstacles = []
            fires = []

            rows, cols = grid_data.shape
            for r in range(rows):
                for c in range(cols):
                    state = int(grid_data[r, c])
                    if state == 1:
                        obstacles.append([r, c])
                    elif state == 3:
                        fires.append([r, c])

            data = {
                "meta": {
                    "version": "1.0",
                    "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
                    "rows": rows,
                    "cols": cols,
                },
                "obstacles": obstacles,
                "fires": fires,
            }

            dir_name = os.path.dirname(filepath) or "."
            os.makedirs(dir_name, exist_ok=True)
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            print(f"[GraphManager] Map saved → {filepath}")
            return True
        except (OSError, ValueError, TypeError) as e:
            print(f"[GraphManager] Save failed: {e}")
            return False

    def load_from_file(self, filepath: str) -> "np.ndarray | None":
        """
        Simplified load: read JSON file and return 2D array.

        Args:
            filepath: Path to the JSON file

        Returns:
            2D numpy array if successful, or empty matrix if file doesn't exist
        """
        if not os.path.exists(filepath):
            print(f"[GraphManager] File not found: {filepath}, returning empty matrix")
            return np.zeros((self.rows, self.cols), dtype=np.int8)

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)

            meta = data.get("meta", {})
            rows = meta.get("rows", self.rows)
            cols = meta.get("cols", self.cols)

            if rows != self.rows or cols != self.cols:
                print(
                    f"[GraphManager] Grid size mismatch: "
                    f"file={rows}×{cols}, engine={self.rows}×{self.cols}"
                )
                return None

            matrix = np.zeros((rows, cols), dtype=np.int8)

            for r, c in data.get("obstacles", []):
                if 0 <= r < rows and 0 <= c < cols:
                    matrix[r][c] = 1

            for r, c in data.get("fires", []):
                if 0 <= r < rows and 0 <= c < cols:
                    matrix[r][c] = 3

            print(f"[GraphManager] Map loaded ← {filepath}")
            return matrix

        except (OSError, json.JSONDecodeError, KeyError, ValueError) as e:
            print(f"[GraphManager] Load failed: {e}")
            return None

    def save_map(self, path: str,
                 start_pos: tuple = (0, 0),
                 exit_pos: tuple = (0, 0),
                 algorithm: str = "A*",
                 blueprint_path: str = "") -> bool:
        """
        Serialise the current map state to a JSON file.

        Schema
        ------
        {
          "meta": {
            "version":    "1.0",
            "saved_at":   "<ISO-8601 timestamp>",
            "rows":       int,
            "cols":       int,
            "algorithm":  str,
            "blueprint":  str
          },
          "start":     [row, col],
          "exit":      [row, col],
          "obstacles": [[r, c], ...],
          "fires":     [[r, c], ...]
        }

        Returns True on success, False on error.
        """
        obstacles = []
        fires = []
        for r in range(self.rows):
            for c in range(self.cols):
                s = int(self.matrix[r][c])
                if s == 1:
                    obstacles.append([r, c])
                elif s == 3:
                    fires.append([r, c])

        data = {
            "meta": {
                "version": "1.0",
                "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "rows": self.rows,
                "cols": self.cols,
                "algorithm": algorithm,
                "blueprint": blueprint_path,
            },
            "start": list(start_pos),
            "exit": list(exit_pos),
            "obstacles": obstacles,
            "fires": fires,
        }

        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"[GraphManager] Map saved → {path}")
            return True
        except (OSError, ValueError, TypeError) as e:
            print(f"[GraphManager] Save failed: {e}")
            return False

    def load_map(self, path: str) -> "dict | None":
        """
        Load a map from a JSON file and restore the engine state.

        Returns a dict with keys:
            "start"     : (row, col)
            "exit"      : (row, col)
            "algorithm" : str
            "blueprint" : str
            "fire_count": int
        or None on error.
        """
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[GraphManager] Load failed: {e}")
            return None

        meta = data.get("meta", {})
        rows = meta.get("rows", self.rows)
        cols = meta.get("cols", self.cols)

        if rows != self.rows or cols != self.cols:
            print(
                f"[GraphManager] Grid mismatch: file={rows}×{cols}, "
                f"engine={self.rows}×{self.cols}. Skipping load."
            )
            return None

        self.reset()

        for r, c in data.get("obstacles", []):
            self.add_obstacle(r, c)

        fire_count = 0
        for r, c in data.get("fires", []):
            self.set_fire(r, c)
            fire_count += 1

        start = tuple(data.get("start", [0, 0]))
        exit_ = tuple(data.get("exit", [rows - 1, cols - 1]))

        print(
            f"[GraphManager] Map loaded ← {path}  "
            f"({len(data.get('obstacles', []))} walls, {fire_count} fires)"
        )

        return {
            "start": start,
            "exit": exit_,
            "algorithm": meta.get("algorithm", "A*"),
            "blueprint": meta.get("blueprint", ""),
            "fire_count": fire_count,
        }

    # ------------------------------------------------------------------
    # Pathfinding
    # ------------------------------------------------------------------

    def find_safe_path(self, start: tuple, end: tuple,
                       algorithm: str = "A*") -> "list | None":
        """
        Find the lowest-cost path from start to end.

        Args:
            algorithm: "A*" | "Dijkstra" | "BFS"
        Returns:
            List of (row, col) tuples, or None if no path exists.
        """
        if start not in self.graph or end not in self.graph:
            return None
        try:
            if algorithm == "A*":
                return nx.astar_path(
                    self.graph, start, end,
                    heuristic=self._manhattan_dist,
                    weight='weight',
                )
            if algorithm == "Dijkstra":
                return nx.dijkstra_path(self.graph, start, end, weight='weight')
            # BFS
            return nx.shortest_path(self.graph, start, end)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _manhattan_dist(self, a: tuple, b: tuple) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols

    def get_state(self, r: int, c: int) -> int:
        """Return the state value of cell (r, c), or -1 if out of bounds."""
        if self._in_bounds(r, c):
            return int(self.matrix[r][c])
        return -1
