import heapq, random, math, time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import MultipleLocator
import numpy as np

# ── Palette ────────────────────────────────────────────────────────────────────
BG        = '#0D1117'
PANEL     = '#161B22'
BORDER    = '#30363D'
FREE      = '#1C2128'
OBSTACLE  = '#3D444D'
EXPLORED  = '#1A3A5C'
PATH      = '#F0A500'
START_C   = '#238636'
GOAL_C    = '#DA3633'
TEXT_PRI  = '#E6EDF3'
TEXT_MUT  = '#7D8590'
ACCENT    = '#58A6FF'

# ── Grid & A* ─────────────────────────────────────────────────────────────────

def create_grid(rows, cols, density):
    grid = [[0]*cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            if random.random() < density:
                grid[r][c] = 1
    return grid

def heuristic(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

def astar(grid, start, goal):
    rows, cols = len(grid), len(grid[0])
    dirs = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    open_heap, g_score, came_from, closed_set, explored = [], {start:0}, {}, set(), []
    heapq.heappush(open_heap, (heuristic(start,goal), 0, start))
    t0 = time.perf_counter()

    while open_heap:
        f, g, cur = heapq.heappop(open_heap)
        if cur in closed_set: continue
        closed_set.add(cur)
        if cur != start and cur != goal:
            explored.append(cur)
        if cur == goal:
            path, node = [], goal
            while node in came_from:
                path.append(node); node = came_from[node]
            path.append(start); path.reverse()
            return path, explored, len(closed_set), (time.perf_counter()-t0)*1000
        for dr,dc in dirs:
            nb = (cur[0]+dr, cur[1]+dc)
            if not (0<=nb[0]<rows and 0<=nb[1]<cols): continue
            if grid[nb[0]][nb[1]]==1 or nb in closed_set: continue
            tg = g_score[cur] + (math.sqrt(2) if dr and dc else 1.0)
            if tg < g_score.get(nb, 1e18):
                came_from[nb]=cur; g_score[nb]=tg
                heapq.heappush(open_heap,(tg+heuristic(nb,goal),tg,nb))

    return None, explored, len(closed_set), (time.perf_counter()-t0)*1000

# ── Visualizer ────────────────────────────────────────────────────────────────

def visualize(grid, path, explored, start, goal, density):
    rows, cols = len(grid), len(grid[0])

    # ── build image matrix ──
    img = np.zeros((rows, cols), dtype=int)
    for r in range(rows):
        for c in range(cols):
            if grid[r][c]: img[r][c] = 1
    for r,c in explored: img[r][c] = 2
    if path:
        for r,c in path: img[r][c] = 3
    img[start[0]][start[1]] = 4
    img[goal[0]][goal[1]]   = 5

    cmap  = ListedColormap([FREE, OBSTACLE, EXPLORED, PATH, START_C, GOAL_C])
    norm  = BoundaryNorm([0,1,2,3,4,5,6], cmap.N)

    # ── MoE values ──
    eucl = heuristic(start, goal)
    if path:
        plen     = sum(heuristic(path[i],path[i+1]) for i in range(len(path)-1))
        opt      = eucl/plen*100
        found    = True
    else:
        plen, opt, found = 0, 0, False

    _, _, nodes_exp, ms = astar(grid, start, goal)   # re-run for timing (already fast)

    # ─────────────────────────────────────────────────────────────────────────
    # Figure layout: left = grid, right = MoE panel
    # ─────────────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 8), facecolor=BG)
    gs  = gridspec.GridSpec(1, 2, width_ratios=[3, 1.1],
                            left=0.03, right=0.97,
                            top=0.88, bottom=0.06, wspace=0.06)

    # ── left: grid ──────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(BG)
    ax.imshow(img, cmap=cmap, norm=norm, interpolation='nearest', aspect='equal')

    # path line overlay
    if path:
        py = [p[1] for p in path]
        px = [p[0] for p in path]
        ax.plot(py, px, color=PATH, linewidth=1.2, alpha=0.6, zorder=3)

    # start / goal markers
    ax.plot(start[1], start[0], 's', color=START_C,
            markersize=9, markeredgecolor='white', markeredgewidth=1.2, zorder=5)
    ax.plot(goal[1],  goal[0],  's', color=GOAL_C,
            markersize=9, markeredgecolor='white', markeredgewidth=1.2, zorder=5)
    ax.text(start[1], start[0], 'S', ha='center', va='center',
            fontsize=6, fontweight='bold', color='white', zorder=6)
    ax.text(goal[1],  goal[0],  'G', ha='center', va='center',
            fontsize=6, fontweight='bold', color='white', zorder=6)

    # grid minor lines
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.tick_params(which='minor', length=0)
    ax.grid(which='minor', color=BG, linewidth=0.3, alpha=0.4)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER); spine.set_linewidth(1)

    # legend
    legend_items = [
        mpatches.Patch(color=FREE,     label='Free cell'),
        mpatches.Patch(color=OBSTACLE, label='Obstacle'),
        mpatches.Patch(color=EXPLORED, label='Explored'),
        mpatches.Patch(color=PATH,     label='Shortest path'),
        mpatches.Patch(color=START_C,  label='Start'),
        mpatches.Patch(color=GOAL_C,   label='Goal'),
    ]
    leg = ax.legend(handles=legend_items, loc='lower left',
                    framealpha=0.85, facecolor=PANEL,
                    edgecolor=BORDER, fontsize=8.5, labelcolor=TEXT_PRI,
                    handlelength=1.2, handleheight=1.0, borderpad=0.8)

    # ── right: MoE panel ────────────────────────────────────────────────────
    axr = fig.add_subplot(gs[1])
    axr.set_facecolor(PANEL)
    axr.set_xlim(0,1); axr.set_ylim(0,1)
    axr.axis('off')
    for spine in axr.spines.values():
        spine.set_edgecolor(BORDER)

    # panel border rect
    rect = mpatches.FancyBboxPatch((0,0),1,1, boxstyle='square,pad=0',
                                    linewidth=1, edgecolor=BORDER,
                                    facecolor=PANEL, zorder=0)
    axr.add_patch(rect)

    # section header
    axr.text(0.5, 0.96, 'MEASURES OF', ha='center', va='top',
             fontsize=8, color=TEXT_MUT, fontfamily='monospace', zorder=2)
    axr.text(0.5, 0.91, 'EFFECTIVENESS', ha='center', va='top',
             fontsize=10, fontweight='bold', color=ACCENT,
             fontfamily='monospace', zorder=2)

    # divider
    axr.axhline(0.875, color=BORDER, linewidth=0.8)

    # MoE cards
    status_color = START_C if found else GOAL_C
    status_text  = 'PATH FOUND' if found else 'NO PATH'

    cards = [
        ('STATUS',          status_text,              status_color),
        ('PATH LENGTH',     f'{plen:.2f} units'       if found else '—', TEXT_PRI),
        ('EUCLIDEAN DIST',  f'{eucl:.2f} units',      TEXT_PRI),
        ('OPTIMALITY',      f'{opt:.1f}%'             if found else '—', PATH),
        ('NODES EXPLORED',  f'{nodes_exp:,}',         TEXT_PRI),
        ('COMPUTE TIME',    f'{ms:.3f} ms',           TEXT_PRI),
        ('GRID SIZE',       f'{rows} × {cols}',       TEXT_PRI),
        ('DENSITY',         f'{int(density*100)}%',   TEXT_PRI),
    ]

    card_h = 0.095
    start_y = 0.84

    for i, (label, value, val_color) in enumerate(cards):
        y = start_y - i * (card_h + 0.012)

        # card bg
        card = mpatches.FancyBboxPatch((0.05, y - card_h + 0.01), 0.9, card_h,
                                        boxstyle='round,pad=0.01',
                                        linewidth=0.5, edgecolor=BORDER,
                                        facecolor=FREE, zorder=1)
        axr.add_patch(card)

        # label
        axr.text(0.12, y - 0.015, label, ha='left', va='top',
                 fontsize=6.5, color=TEXT_MUT, fontfamily='monospace', zorder=2)
        # value
        axr.text(0.12, y - 0.048, value, ha='left', va='top',
                 fontsize=11, fontweight='bold', color=val_color, zorder=2)

    # ── suptitle ─────────────────────────────────────────────────────────────
    fig.text(0.5, 0.95, 'UGV PATHFINDING  ·  A* ALGORITHM',
             ha='center', va='bottom', fontsize=15, fontweight='bold',
             color=TEXT_PRI, fontfamily='monospace')
    fig.text(0.5, 0.91, f'{rows}×{cols} battlefield grid  ·  {int(density*100)}% obstacle density  ·  8-directional movement',
             ha='center', va='bottom', fontsize=9, color=TEXT_MUT)

    plt.savefig(f'ugv_pathfinding_{int(density*100)}pct.png',
                dpi=150, bbox_inches='tight', facecolor=BG)
    plt.show()

# ── Main ──────────────────────────────────────────────────────────────────────

def run(rows=70, cols=70, density=0.3, start=(2,2), goal=(67,67)):
    grid = create_grid(rows, cols, density)
    grid[start[0]][start[1]] = 0
    grid[goal[0]][goal[1]]   = 0
    path, explored, nodes_exp, ms = astar(grid, start, goal)
    visualize(grid, path, explored, start, goal, density)

if __name__ == '__main__':
    run(density=0.10)
    run(density=0.30)
    run(density=0.50)