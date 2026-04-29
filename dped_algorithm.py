import random
import math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import heapq

# Algorithm
def greedy_dped(n, C, d, gamma_prime, eta):
    steps = []

    # Compute s and t from the gap in the precoloring
    precolored = set(gamma_prime.keys())
    sorted_pre = sorted(precolored)
    if sorted_pre:
        s, t = 0, n
        for idx in range(len(sorted_pre) - 1):
            if sorted_pre[idx + 1] - sorted_pre[idx] > 1:
                s = sorted_pre[idx] + 1
                t = sorted_pre[idx + 1]
                break
        if s == 0 and t == n:  # no gap found
            s = max(sorted_pre) + 1 if sorted_pre else 0
            t = n
    else:
        s, t = 0, n

    # Compute tie breaker
    pos = {}
    for a in C:
        found = math.inf
        for j in range(t, n):
            if gamma_prime.get(j) == a:
                found = j
                break
        pos[a] = found

    steps.append({
        'type': 'init',
        'pos': dict(pos),
        's': s, 't': t,
        'gamma_prime': dict(gamma_prime),
        'eta': dict(eta),
        'msg': f"Initialised. Precolored: v1..v{s} and v{t+1}..v{n}. "
               f"Tie-breakers pos: { {chr(65+a): (p+1 if p != math.inf else '∞') for a,p in pos.items()} }"
    })

    gamma = dict(gamma_prime)
    eta   = dict(eta)

    # Build a max heap (-eta[a], pos_key, a, version)
    version   = {a: 0 for a in C}   # current version of each color
    heap_ver  = {}                  # version tag stored in each heap entry
    def heap_key(a):
        p = pos[a] if pos[a] != math.inf else float('inf')
        return (-eta[a], p)

    heap = []
    for a in C:
        neg_eta, p = heap_key(a)
        entry = (neg_eta, p, a, version[a])
        heap.append(entry)
        heap_ver[a] = version[a]
    heapq.heapify(heap)

    # Loop
    for i in range(s, t):
        # Collect neighbor colors within dist
        neighbor_colors = set()
        for k in range(max(0, i - d), min(n, i + d + 1)):
            if k != i and k in gamma:
                neighbor_colors.add(gamma[k])

        # Cf for step logging
        Cf = [a for a in C if a not in neighbor_colors]

        # Use heap to find the best color
        chosen = None
        reinsert = []

        while heap:
            neg_eta, p, a, ver = heapq.heappop(heap)
            if ver != version[a]:
                continue                    # stale => drop 
            if eta[a] == 0:
                continue                    # exhausted=> drop  
            if a in neighbor_colors:
                reinsert.append((neg_eta, p, a, ver))  # only forbidden here
                continue
            chosen = a
            break

        # Put back entries we skipped
        for entry in reinsert:
            heapq.heappush(heap, entry)

        if chosen is None:
            steps.append({
                'type': 'fail',
                'vertex': i,
                'Cf': Cf,
                'eta': dict(eta),
                'gamma': dict(gamma),
                'msg': f"v{i+1}: Cf={fmt_set(Cf)} — no feasible color with positive demand"
            })
            return None, steps

        # Assign and update demand
        gamma[i] = chosen
        eta[chosen] -= 1

        # Re-push color with updated demand and tag
        version[chosen] += 1
        new_entry = (*heap_key(chosen), chosen, version[chosen])
        heapq.heappush(heap, new_entry)

        steps.append({
            'type': 'assign',
            'vertex': i,
            'color': chosen,
            'Cf': Cf,
            'eta': dict(eta),
            'gamma': dict(gamma),
            'msg': f"v{i+1}: Cf={fmt_set(Cf)} → assign {color_name(chosen)} "
                   f"(η={eta[chosen]+1}→{eta[chosen]}, pos={pos[chosen]+1 if pos[chosen]!=math.inf else 'inf'})"
        })

    steps.append({
        'type': 'done',
        'gamma': dict(gamma),
        'eta': dict(eta),
        'msg': "coloring complete"
    })
    return gamma, steps

def greedy_dped_fast(n, C, d, gamma_prime, eta):
    # Compute s and t from the gap in the precoloring
    precolored = set(gamma_prime.keys())
    sorted_pre = sorted(precolored)
    if sorted_pre:
        s, t = 0, n
        for idx in range(len(sorted_pre) - 1):
            if sorted_pre[idx + 1] - sorted_pre[idx] > 1:
                s = sorted_pre[idx] + 1
                t = sorted_pre[idx + 1]
                break
        if s == 0 and t == n:
            s = max(sorted_pre) + 1
            t = n
    else:
        s, t = 0, n

    # Compute tie breakers
    pos = {}
    for a in C:
        found = math.inf
        for j in range(t, n):
            if gamma_prime.get(j) == a:
                found = j
                break
        pos[a] = found

    gamma = dict(gamma_prime)
    eta = dict(eta)

    # Build a max heap (-eta[a], pos_key, a, version)
    version = {a: 0 for a in C}

    def heap_key(a):
        return (-eta[a], pos[a] if pos[a] != math.inf else float('inf'))

    heap = [(*heap_key(a), a, version[a]) for a in C]
    heapq.heapify(heap)

    for i in range(s, t - 1):
        neighbor_colors = set()
        for k in range(max(0, i - d), min(n, i + d + 1)):
            if k != i and k in gamma:
                neighbor_colors.add(gamma[k])

        chosen = None
        reinsert = []

        while heap:
            neg_eta, p, a, ver = heapq.heappop(heap)
            if ver != version[a] or eta[a] == 0:
                continue                          # stale or exhausted => drop
            if a in neighbor_colors:
                reinsert.append((neg_eta, p, a, ver))
                continue
            chosen = a
            break

        for entry in reinsert:
            heapq.heappush(heap, entry)

        if chosen is None:
            return None

        gamma[i] = chosen
        eta[chosen] -= 1
        version[chosen] += 1
        heapq.heappush(heap, (*heap_key(chosen), chosen, version[chosen]))

    return gamma

def color_name(a):
    return chr(65 + a)

def fmt_set(lst):
    return '{' + ', '.join(color_name(a) for a in lst) + '}'


# Visualization

PALETTE = [
    '#E46060', '#5B9BD5', '#6EC98E', '#E8C46E',
    '#B88FE0', '#E89B6E', '#4DBFBF', '#E86EA0',
]

def visualize(n, C, d, gamma_prime, gamma_final, steps, s, t):
    fig = plt.figure(figsize=(10, 8), facecolor='#1a1a1a')
    fig.suptitle(
        f"Greedy DPED — n={n}, d={d}, |C|={len(C)}  "
        f"  Precolored: v1…v{s}  and  v{t+1}…v{n}",
        fontsize=13, color='#e8e6de', fontweight='bold', y=0.98
    )

    gs = fig.add_gridspec(2, 1, hspace=0.25,
                           height_ratios=[2.2, 2.5],
                           left=0.06, right=0.97, top=0.93, bottom=0.05)

    ax_graph  = fig.add_subplot(gs[0])
    ax_steps  = fig.add_subplot(gs[1])

    for ax in [ax_graph, ax_steps]:
        ax.set_facecolor('#1a1a1a')

    _draw_graph(ax_graph, n, d, gamma_prime, gamma_final, steps, s, t, C)
    _draw_steps(ax_steps, steps, n, C, s, t)

    plt.savefig('dped_result.pdf', dpi=130, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.show()


def _draw_graph(ax, n, d, gamma_prime, gamma_final, steps, s, t, C):
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-1.0, 1.5)
    ax.axis('off')

    xs = list(range(n))
    cy = 0.5

    # edges
    for i in range(n - 1):
        ax.plot([xs[i], xs[i+1]], [cy, cy], color='#444441', lw=1.5, zorder=1)

    # segment brackets
    def bracket(lo, hi, label, col):
        y0 = cy - 0.45
        ax.annotate('', xy=(hi - 0.5, y0), xytext=(lo - 0.5, y0),
                    arrowprops=dict(arrowstyle='-', color=col, lw=1.2))
        ax.plot([lo - 0.5, lo - 0.5], [y0, y0 - 0.08], color=col, lw=1.2)
        ax.plot([hi - 0.5, hi - 0.5], [y0, y0 - 0.08], color=col, lw=1.2)
        ax.text((lo + hi - 1) / 2, y0 - 0.2, label,
                ha='center', va='top', fontsize=8, color=col)

    if s > 0:
        bracket(0, s, f"precolored  v1…v{s}", '#3A9B5E')
    if t < n:
        bracket(t, n, f"precolored  v{t+1}…v{n}", '#3A9B5E')
    if s < t:
        bracket(s, t, f"colored by algorithm  v{s+1}…v{t}", '#185FA5')

    # vertices
    for i in range(n):
        color = gamma_final.get(i) if gamma_final else gamma_prime.get(i)
        face = PALETTE[color % len(PALETTE)] if color is not None else '#2c2c2a'
        edge = '#5DCAA5' if i in gamma_prime else '#888780'
        lw   = 2.0 if i in gamma_prime else 1.0

        circle = plt.Circle((xs[i], cy), 0.32, color=face,
                             ec=edge, lw=lw, zorder=3)
        ax.add_patch(circle)

        label = color_name(color) if color is not None else f"v{i+1}"
        fc = 'white' if color is not None else '#888780'
        ax.text(xs[i], cy, label, ha='center', va='center',
                fontsize=9, fontweight='bold', color=fc, zorder=4)

        ax.text(xs[i], cy + 0.48, f"v{i+1}", ha='center', va='bottom',
                fontsize=7.5, color='#73726c')

    # result banner
    final_step = steps[-1]
    if final_step['type'] == 'done':
        banner = "Coloring found"
        bc = '#1D9E75'
    else:
        banner = "No valid coloring"
        bc = '#E24B4A'
    ax.text(n / 2 - 0.5, 1.25, banner, ha='center', va='center',
            fontsize=11, fontweight='bold', color=bc,
            bbox=dict(boxstyle='round,pad=0.3', fc='#2c2c2a', ec=bc, lw=1.2))


def _draw_steps(ax, steps, n, C, s, t):
    ax.set_title("Step-by-step algorithm trace", color='#c2c0b6', fontsize=11, pad=8)
    ax.axis('off')

    assign_steps = [st for st in steps if st['type'] in ('assign', 'fail')]
    if not assign_steps:
        ax.text(0.5, 0.5, "(no coloring steps)", ha='center', va='center',
                color='#73726c', fontsize=10, transform=ax.transAxes)
        return

    cols = ['Vertex', 'Feasible set Cf', 'Chosen', 'η after', 'Status']
    rows = []
    for st in assign_steps:
        v = f"v{st['vertex']+1}"
        cf = fmt_set(st['Cf']) if st['Cf'] else '∅'
        if st['type'] == 'assign':
            chosen = color_name(st['color'])
            eta_str = ', '.join(f"{color_name(a)}:{st['eta'][a]}" for a in C)
            status = 'assigned'
        else:
            chosen = '—'
            eta_str = ', '.join(f"{color_name(a)}:{st['eta'][a]}" for a in C)
            status = 'FAIL → null'
        rows.append([v, cf, chosen, eta_str, status])

    # clip to fit
    max_rows = 12
    if len(rows) > max_rows:
        rows = rows[:max_rows]
        rows.append(['…', '…', '…', '…', '…'])

    table = ax.table(cellText=rows, colLabels=cols,
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.5)

    for (r, c), cell in table.get_celld().items():
        cell.set_facecolor('#2c2c2a' if r % 2 == 0 else '#222220')
        cell.set_edgecolor('#444441')
        if r == 0:
            cell.set_facecolor('#185FA5')
            cell.set_text_props(color='white', fontweight='bold')
        else:
            row_data = rows[r - 1]
            if row_data[4] == 'FAIL → null':
                cell.set_facecolor('#501313')
                cell.set_text_props(color='#F09595')
            else:
                # color the chosen column
                if c == 2 and row_data[2] != '—':
                    color_idx = ord(row_data[2]) - 65
                    cell.set_facecolor(PALETTE[color_idx % len(PALETTE)])
                    cell.set_text_props(color='white', fontweight='bold')
                else:
                    cell.set_text_props(color='#c2c0b6')

# Generate graph
def random_instance(n=10, d=2, num_colors=4, seed=None):
    rng = random.Random(seed)
    C = list(range(num_colors))

    s = max(1, n // 4)
    t = min(n - 1, 3 * n // 4)

    gamma_prime = {}
    def assign_seg(lo, hi):
        for i in range(lo, hi):
            forbidden = {gamma_prime[k] for k in range(max(lo, i - d), i) if k in gamma_prime}
            avail = [c for c in C if c not in forbidden]
            gamma_prime[i] = rng.choice(avail if avail else C)

    assign_seg(0, s)
    assign_seg(t, n)

    eta = {a: rng.randint(1, 3) for a in C}
    return n, C, d, gamma_prime, eta, s, t

# Run the algorithm
if __name__ == '__main__':
    n, C, d, gamma_prime, eta, s, t = random_instance(n=10, d=2, num_colors=5, seed=42)
    gamma_final, steps = greedy_dped(n, C, d, gamma_prime, dict(eta))
    #gamma_final = greedy_dped_fast(n, C, d, gamma_prime, dict(eta))
    
    if gamma_final:
        for i in range(n):
            mark = " ← algorithm" if s <= i < t else " (precolored)"
        # Verify d-distance property
        ok = all(
            gamma_final.get(i) != gamma_final.get(j)
            for i in range(n) for j in range(i+1, min(n, i+d+1))
            if gamma_final.get(i) is not None and gamma_final.get(j) is not None
        )
    else:
        print("no valid coloring exists")

    visualize(n, C, d, gamma_prime, gamma_final, steps, s, t)


