"""Run the collection mission on a simulated field (no ROS, no robot) and plot the result.

  ros2 run golf_bot_collect collect_sim
  ros2 run golf_bot_collect collect_sim --size 30x20 --balls 400 --order tour --plot run.png
  ros2 run golf_bot_collect collect_sim --obstacles 0 --fence "0,0 25,0 25,15 0,15" --time 2400
"""

import argparse
import math
import time

from golf_bot_collect.core import CollectCore, CoreParams
from golf_bot_collect.geometry import inset
from golf_bot_collect.planner import PlanParams
from golf_bot_collect.sim import SimParams, SimWorld


def run(fence, sim_params=None, plan_params=None, core_params=None, duration=1800.0, dt=0.05,
        camera_period=0.1, start=None, log=None, quiet=False):
    world = SimWorld(fence, sim_params or SimParams())
    pp = plan_params or PlanParams()
    cp = core_params or CoreParams()
    messages = []

    def _log(msg):
        messages.append((t, msg))
        if not quiet:
            print(f'[{t:7.1f}s] {msg}')

    t = 0.0
    core = CollectCore(fence, pp, cp, log=log or _log)
    if start is None:
        drive = inset(fence, pp.drive_margin)
        cx = sum(p[0] for p in drive) / len(drive)
        cy = sum(p[1] for p in drive) / len(drive)
        start = (drive[0][0] * 0.8 + cx * 0.2, drive[0][1] * 0.8 + cy * 0.2, math.atan2(cy - drive[0][1], cx - drive[0][0]))
    world.reset(start)
    core.start()
    next_cam = 0.0
    while t < duration and core.state != 'DONE':
        if t >= next_cam:
            fov, dets = world.camera()
            core.observe(dets, fov, t)
            if world.obstacles:
                core.observe_obstacles(world.depth_obstacles(fov), fov)
            next_cam += camera_period
        v, w = core.step(tuple(world.pose), t)
        world.step(v, w, dt)
        t += dt
    return world, core, t, messages


def summary(world, core, t):
    n0 = len(world.initial)
    got = len(world.collected)
    ct = world.collect_times
    def when(frac):
        k = int(math.ceil(frac * n0)) - 1
        return round(ct[k] / 60, 1) if 0 <= k < len(ct) else None
    return {
        'time_s': round(t, 1),
        'min_to_50pct': when(0.5),
        'min_to_80pct': when(0.8),
        'min_to_90pct': when(0.9),
        'balls': n0,
        'collected': got,
        'collected_pct': round(100.0 * got / max(1, n0), 1),
        'left': len(world.balls),
        'map_collected': core.map.collected_count,
        'final_state': core.state,
        'min_fence_robot_m': round(world.min_fence, 3),
        'min_fence_roller_m': round(world.min_fence_roller, 3),
        'min_obstacle_m': round(world.min_obstacle, 3) if world.obstacles else None,
        'distance_m': round(sum(math.hypot(b[0] - a[0], b[1] - a[1])
                                for a, b in zip(world.path, world.path[1:])), 1),
    }


def plot(world, core, fence, path, drive_margin):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 8))
    f = fence + fence[:1]
    ax.plot([p[0] for p in f], [p[1] for p in f], 'k-', lw=2, label='fence')
    d = inset(fence, drive_margin)
    d = d + d[:1]
    ax.plot([p[0] for p in d], [p[1] for p in d], 'k--', lw=1, label='robot center limit')
    if world.collected:
        ax.scatter(*zip(*world.collected), s=8, c='#2a9d8f', label=f'collected ({len(world.collected)})')
    if world.balls:
        ax.scatter(*zip(*world.balls), s=14, c='#e63946', label=f'left ({len(world.balls)})')
    ax.plot([p[0] for p in world.path], [p[1] for p in world.path], '-', c='#457b9d', lw=0.8,
            label='robot center')
    ax.plot([p[0] for p in world.roller_path], [p[1] for p in world.roller_path], '-', c='#f4a261',
            lw=0.6, alpha=0.7, label='roller')
    for ox, oy, r in world.obstacles:
        ax.add_patch(plt.Circle((ox, oy), r, color='#333333'))
    for c in world.patches:
        ax.add_patch(plt.Circle(c, world.p.patch_radius, fill=False, ls=':', color='gray'))
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=8)
    s = summary(world, core, 0)
    ax.set_title(f"collected {s['collected']}/{s['balls']} ({s['collected_pct']}%), "
                 f"closest to fence: robot {s['min_fence_robot_m']} m, roller {s['min_fence_roller_m']} m")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print('plot:', path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--size', default='45.72x45.72', help='rectangular field WxH (m), ignored with --fence')
    ap.add_argument('--fence', default=None, help='"x,y x,y ..." corners (m)')
    ap.add_argument('--balls', type=int, default=1000)
    ap.add_argument('--patches', type=int, default=6)
    ap.add_argument('--order', default='rate', choices=['rate', 'tour'])
    ap.add_argument('--explore_first', action='store_true', help='sweep unseen areas before collecting')
    ap.add_argument('--capacity', type=int, default=100000, help='basket size (balls)')
    ap.add_argument('--time', type=float, default=14400.0, help='max simulated seconds')
    ap.add_argument('--obstacles', type=int, default=8, help='round obstacles in the field')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--plot', default='collect_sim.png')
    a = ap.parse_args()
    if a.fence:
        fence = [tuple(map(float, p.split(','))) for p in a.fence.split()]
    else:
        w, h = map(float, a.size.lower().split('x'))
        fence = [(0, 0), (w, 0), (w, h), (0, h)]
    pp = PlanParams(region_order=a.order)
    cp = CoreParams(explore_first=a.explore_first, capacity=a.capacity)
    sp = SimParams(n_balls=a.balls, empty_patches=a.patches, n_obstacles=a.obstacles, seed=a.seed)
    t0 = time.time()
    world, core, t, _ = run(fence, sp, pp, cp, duration=a.time)
    s = summary(world, core, t)
    s['compute_s'] = round(time.time() - t0, 1)
    for k, v in s.items():
        print(f'{k:20s} {v}')
    if a.plot:
        plot(world, core, fence, a.plot, pp.drive_margin)


if __name__ == '__main__':
    main()
