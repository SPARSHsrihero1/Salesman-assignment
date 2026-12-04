"""
DAA Assignment — Travelling Salesman Problem (TSP) using Dynamic Programming
Interactive Held-Karp (Bitmask DP) Animation
Student: Sparsh Srivastava | SAP ID: 590022251 | Batch: B17 | Course: CSEG3053

Run: python animation.py
Controls:
  - Next / Prev / Reset buttons to step through the Held-Karp DP states
  - Preset radio buttons to switch between 4-City (Classic) and 5-City graphs
"""

import math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Button, RadioButtons

# -----------------------------------------------------------------------------
# COLOUR PALETTE
# -----------------------------------------------------------------------------
BG_DARK = "#141824"
BG_PANEL = "#1E2436"
COL_NODE = "#3B82F6"
COL_START = "#EF4444"
COL_ACTIVE = "#F59E0B"
COL_OPTIMAL = "#10B981"
COL_EDGE = "#475569"
COL_TEXT = "#F8FAFC"
COL_MUTED = "#94A3B8"

# -----------------------------------------------------------------------------
# SAMPLE GRAPH PRESETS
# -----------------------------------------------------------------------------
PRESETS = {
    "4-City (Classic)": {
        "n": 4,
        "coords": [(0.2, 0.8), (0.8, 0.8), (0.2, 0.2), (0.8, 0.2)],
        "dist": [
            [0, 10, 15, 20],
            [10, 0, 35, 25],
            [15, 35, 0, 30],
            [20, 25, 30, 0],
        ],
    },
    "5-City (Extended)": {
        "n": 5,
        "coords": [(0.5, 0.90), (0.88, 0.62), (0.74, 0.15), (0.26, 0.15), (0.12, 0.62)],
        "dist": [
            [0, 12, 29, 22, 13],
            [12, 0, 19, 28, 25],
            [29, 19, 0, 14, 31],
            [22, 28, 14, 0, 16],
            [13, 25, 31, 16, 0],
        ],
    },
}


def mask_to_str(mask, n):
    cities = [str(i) for i in range(n) if mask & (1 << i)]
    return "{" + ",".join(cities) + "}"


def generate_held_karp_steps(n, dist):
    """Precompute every step of Held-Karp DP for interactive stepping."""
    steps = []
    dp = {}
    parent = {}
    full_mask = (1 << n) - 1

    def snapshot(active_edges, active_nodes, optimal_edges, label, current_key=None, done=False):
        return {
            "dp": dict(dp),
            "active_edges": list(active_edges),
            "active_nodes": set(active_nodes),
            "optimal_edges": list(optimal_edges),
            "label": label,
            "current_key": current_key,
            "done": done,
        }

    # Initial state
    steps.append(snapshot(
        [], {0}, [],
        f"Initial state: {n} cities (0..{n-1}). Starting city is 0. Total DP states = 2^{n-1} * {n-1}."
    ))

    # Base cases: paths from 0 -> i
    for i in range(1, n):
        mask = 1 | (1 << i)
        dp[(mask, i)] = dist[0][i]
        parent[(mask, i)] = 0
        steps.append(snapshot(
            [(0, i)], {0, i}, [],
            f"Base case: dp[{mask_to_str(mask, n)}][{i}] = dist[0][{i}] = {dist[0][i]}",
            current_key=(mask, i),
        ))

    # Subsets of size 3 to n
    for size in range(3, n + 1):
        for mask in range(1, 1 << n):
            if not (mask & 1) or bin(mask).count("1") != size:
                continue
            for u in range(1, n):
                if not (mask & (1 << u)):
                    continue
                prev_mask = mask ^ (1 << u)
                best_cost = math.inf
                best_v = -1
                candidates_txt = []
                for v in range(1, n):
                    if not (prev_mask & (1 << v)):
                        continue
                    cost = dp[(prev_mask, v)] + dist[v][u]
                    candidates_txt.append(f"via {v}: {dp[(prev_mask, v)]}+{dist[v][u]}={cost}")
                    if cost < best_cost:
                        best_cost = cost
                        best_v = v
                dp[(mask, u)] = best_cost
                parent[(mask, u)] = best_v

                # Reconstruct partial path for visual clarity
                partial_edges = []
                cur_m, cur_u = mask, u
                while cur_u != 0:
                    pv = parent[(cur_m, cur_u)]
                    partial_edges.append((pv, cur_u))
                    cur_m ^= (1 << cur_u)
                    cur_u = pv

                steps.append(snapshot(
                    partial_edges,
                    {i for i in range(n) if mask & (1 << i)},
                    [],
                    f"dp[{mask_to_str(mask, n)}][{u}] = min({', '.join(candidates_txt)}) = {best_cost} (best prev={best_v})",
                    current_key=(mask, u),
                ))

    # Final tour closing step: return to 0
    best_total = math.inf
    best_last = -1
    close_txt = []
    for u in range(1, n):
        total = dp[(full_mask, u)] + dist[u][0]
        close_txt.append(f"end {u}: {dp[(full_mask, u)]}+{dist[u][0]}={total}")
        if total < best_total:
            best_total = total
            best_last = u

    # Reconstruct optimal tour
    tour = [0]
    cur_m, cur_u = full_mask, best_last
    rev_part = []
    while cur_u != 0:
        rev_part.append(cur_u)
        pv = parent[(cur_m, cur_u)]
        cur_m ^= (1 << cur_u)
        cur_u = pv
    tour.extend(reversed(rev_part))
    tour.append(0)
    opt_edges = [(tour[i], tour[i + 1]) for i in range(len(tour) - 1)]

    steps.append(snapshot(
        [], set(range(n)), opt_edges,
        f"OPTIMAL TOUR FOUND: {' -> '.join(map(str, tour))} | Minimum Cost = {best_total} ({', '.join(close_txt)})",
        done=True,
    ))
    return steps


class TSPAnimation:
    def __init__(self):
        self.preset_name = "4-City (Classic)"
        self.steps = []
        self.step_idx = 0

        self.fig = plt.figure(figsize=(14, 8))
        self.fig.patch.set_facecolor(BG_DARK)

        self.ax_title = self.fig.add_axes([0.04, 0.88, 0.92, 0.08])
        self.ax_graph = self.fig.add_axes([0.04, 0.24, 0.48, 0.62])
        self.ax_table = self.fig.add_axes([0.55, 0.24, 0.41, 0.62])
        self.ax_label = self.fig.add_axes([0.04, 0.13, 0.92, 0.08])

        ax_prev = self.fig.add_axes([0.04, 0.04, 0.11, 0.06])
        ax_next = self.fig.add_axes([0.17, 0.04, 0.11, 0.06])
        ax_reset = self.fig.add_axes([0.30, 0.04, 0.11, 0.06])
        ax_radio = self.fig.add_axes([0.46, 0.02, 0.26, 0.09])
        ax_radio.set_facecolor(BG_PANEL)

        self.btn_prev = Button(ax_prev, "Prev", color="#2B3550", hovercolor="#3B496E")
        self.btn_next = Button(ax_next, "Next", color="#2B3550", hovercolor="#3B496E")
        self.btn_reset = Button(ax_reset, "Reset", color="#2B3550", hovercolor="#3B496E")
        for b in (self.btn_prev, self.btn_next, self.btn_reset):
            b.label.set_color(COL_TEXT)
            b.label.set_fontsize(11)

        self.radio = RadioButtons(ax_radio, list(PRESETS.keys()), active=0, activecolor=COL_OPTIMAL)
        for lbl in self.radio.labels:
            lbl.set_color(COL_TEXT)
            lbl.set_fontsize(10)

        self.btn_prev.on_clicked(self._prev)
        self.btn_next.on_clicked(self._next)
        self.btn_reset.on_clicked(self._reset)
        self.radio.on_clicked(self._on_preset)

        self._load_preset()
        self._render()

    def _load_preset(self):
        p = PRESETS[self.preset_name]
        self.n = p["n"]
        self.coords = p["coords"]
        self.dist = p["dist"]
        self.steps = generate_held_karp_steps(self.n, self.dist)
        self.step_idx = 0

    def _next(self, _):
        if self.step_idx < len(self.steps) - 1:
            self.step_idx += 1
        self._render()

    def _prev(self, _):
        if self.step_idx > 0:
            self.step_idx -= 1
        self._render()

    def _reset(self, _):
        self.step_idx = 0
        self._render()

    def _on_preset(self, label):
        self.preset_name = label
        self._load_preset()
        self._render()

    def _render(self):
        st = self.steps[self.step_idx]

        for ax in (self.ax_title, self.ax_graph, self.ax_table, self.ax_label):
            ax.cla()
            ax.axis("off")

        self.ax_graph.set_facecolor(BG_PANEL)
        self.ax_table.set_facecolor(BG_PANEL)

        # Title
        self.ax_title.text(
            0.5, 0.5,
            f"Held-Karp DP for TSP  |  {self.preset_name}  |  Step {self.step_idx + 1} / {len(self.steps)}",
            ha="center", va="center", fontsize=14, fontweight="bold", color=COL_TEXT,
            transform=self.ax_title.transAxes,
        )

        # Draw Graph
        self.ax_graph.set_xlim(0, 1)
        self.ax_graph.set_ylim(0, 1)
        active_set = set(st["active_edges"]) | {(v, u) for (u, v) in st["active_edges"]}
        opt_set = set(st["optimal_edges"]) | {(v, u) for (u, v) in st["optimal_edges"]}

        for i in range(self.n):
            for j in range(i + 1, self.n):
                x1, y1 = self.coords[i]
                x2, y2 = self.coords[j]
                if (i, j) in opt_set:
                    col, lw, alpha = COL_OPTIMAL, 3.5, 1.0
                elif (i, j) in active_set:
                    col, lw, alpha = COL_ACTIVE, 3.0, 0.95
                else:
                    col, lw, alpha = COL_EDGE, 1.2, 0.45
                self.ax_graph.plot([x1, x2], [y1, y2], color=col, lw=lw, alpha=alpha, zorder=1)
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                # slight offset for overlapping diagonals
                if abs(x1 - x2) > 0.3 and abs(y1 - y2) > 0.3 and self.n == 4:
                    mx += 0.04 if i == 0 else -0.04
                    my += 0.03 if i == 0 else -0.03
                self.ax_graph.text(
                    mx, my, str(self.dist[i][j]),
                    ha="center", va="center", fontsize=9, fontweight="bold",
                    color=COL_TEXT if col != COL_EDGE else COL_MUTED,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=BG_DARK, edgecolor=col, lw=0.8),
                    zorder=2,
                )

        # Draw Nodes
        for i, (x, y) in enumerate(self.coords):
            if i == 0:
                ncol = COL_START
            elif st["done"]:
                ncol = COL_OPTIMAL
            elif i in st["active_nodes"]:
                ncol = COL_ACTIVE
            else:
                ncol = COL_NODE
            circ = mpatches.Circle((x, y), 0.055, facecolor=ncol, edgecolor="white", lw=1.8, zorder=3)
            self.ax_graph.add_patch(circ)
            self.ax_graph.text(x, y, str(i), ha="center", va="center",
                               fontsize=12, fontweight="bold", color="white", zorder=4)

        legend_items = [
            mpatches.Patch(color=COL_START, label="Start (0)"),
            mpatches.Patch(color=COL_ACTIVE, label="Current Subset"),
            mpatches.Patch(color=COL_OPTIMAL, label="Optimal Tour"),
        ]
        self.ax_graph.legend(handles=legend_items, loc="upper left", fontsize=8,
                             facecolor=BG_DARK, edgecolor="gray", labelcolor="white")

        # Draw DP Table
        self.ax_table.text(0.5, 0.96, "Held-Karp DP Table: dp[Subset][Last]",
                           ha="center", va="top", fontsize=11, fontweight="bold", color="#60A5FA",
                           transform=self.ax_table.transAxes)
        dp_items = list(st["dp"].items())
        max_rows = 16
        shown = dp_items[-max_rows:] if len(dp_items) > max_rows else dp_items
        y = 0.88
        dy = 0.052
        for key, val in shown:
            mask, last = key
            is_cur = (key == st["current_key"])
            bg = "#1E3A8A" if is_cur else BG_DARK
            fg = "#FDE047" if is_cur else COL_TEXT
            row_txt = f"dp[{mask_to_str(mask, self.n)}][{last}]  =  {val}"
            self.ax_table.text(
                0.06, y, row_txt, ha="left", va="top", fontsize=9.5, fontfamily="monospace",
                color=fg, transform=self.ax_table.transAxes,
                bbox=dict(boxstyle="round,pad=0.2", facecolor=bg, edgecolor="#334155", lw=0.6),
            )
            y -= dy

        if not shown:
            self.ax_table.text(0.5, 0.5, "Click 'Next' to populate DP states...",
                               ha="center", va="center", fontsize=10, color=COL_MUTED,
                               transform=self.ax_table.transAxes)

        # Bottom Step Label
        self.ax_label.text(
            0.5, 0.5, st["label"], ha="center", va="center", fontsize=11,
            color="#E2E8F0", transform=self.ax_label.transAxes,
            bbox=dict(boxstyle="round,pad=0.4", facecolor=BG_PANEL, edgecolor="#3B82F6", lw=1.0),
        )

        self.fig.canvas.draw_idle()

    def show(self):
        plt.show()


if __name__ == "__main__":
    TSPAnimation().show()
