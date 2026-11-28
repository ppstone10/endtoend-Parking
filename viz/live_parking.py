"""Matplotlib views updated directly by a running parking experiment."""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
import numpy as np

from .style import COLORS, LINESTYLES, setup_style
from .world_render import draw_goal, render_world


class ParkingWindowClosed(Exception):
    """The operator closed the plot during the experiment."""


class LiveParkingPlot:
    def __init__(self, task, vehicle, *, interactive: bool):
        setup_style()
        self.task = task
        self.interactive = interactive
        self.closed = False
        self.step = 0
        self.path = [(task.start.x, task.start.y)]
        self.reverse_segments = []
        self.last_update = time.monotonic()
        self.figure, (self.world, self.local) = plt.subplots(1, 2, figsize=(11, 5.8), layout='constrained')
        self.figure.canvas.manager.set_window_title('Live parking experiment | S4 | A')
        self.figure.canvas.mpl_connect('close_event', self._on_close)
        self.figure.suptitle(f'A mainline | {task.task_id}', fontsize=12)
        self.local.set_aspect('equal')
        self.local.set_xlabel('Lateral position [m]  (right +)')
        self.local.set_ylabel('Forward position [m]')
        self.local.set_title('Sensor BEV | waiting for network input')
        self.bev_artist = None

        view_x = (min(task.goal.x - 14, task.start.x - 7), max(task.goal.x + 14, task.start.x + 7))
        nearby_spots = [spot for spot in task.scene.spots if view_x[0] <= spot.pose.x <= view_x[1]]
        render_world(self.world, task.scene.env, nearby_spots)
        draw_goal(self.world, task.goal.as_goal_pose(), task.goal.tol_pos)
        self.world.set_title('Closed-loop execution')
        self.world.set_xlim(*view_x)
        self.world.set_ylim(-14.8, 14.5)
        self.world.grid(alpha=0.2)
        self.world.plot(task.start.x, task.start.y, 'ks', label='Start', markersize=4)
        self.world.quiver(task.start.x, task.start.y, 2*np.cos(task.start.yaw), 2*np.sin(task.start.yaw),
                          angles='xy', scale_units='xy', scale=1, color='#31363c', zorder=4)
        self.driven, = self.world.plot([], [], color=COLORS['actual'], lw=2, label='Executed')
        self.reverse = LineCollection([], colors='#8252a2', linewidths=2.5, label='Reversing', zorder=3)
        self.world.add_collection(self.reverse)
        self.reference, = self.world.plot([], [], color=COLORS['plan'], lw=1.4,
                                         ls=LINESTYLES['plan'], label='Network reference')
        self.body = Polygon(np.zeros((4, 2)), closed=True, fc=COLORS['vehicle'],
                            ec='#20454d', alpha=0.8, zorder=5)
        self.world.add_patch(self.body)
        self.nose, = self.world.plot([], [], color='#154049', lw=2, zorder=6)
        self.outline = np.array([[vehicle.length/2, vehicle.width/2], [vehicle.length/2, -vehicle.width/2],
                                 [-vehicle.length/2, -vehicle.width/2], [-vehicle.length/2, vehicle.width/2]])
        self.world.legend(loc='upper right')
        self._place_vehicle(task.start)
        if interactive:
            self.figure.show()
            self.figure.canvas.draw()
            self.figure.canvas.flush_events()

    def _on_close(self, _event):
        self.closed = True

    def _place_vehicle(self, state):
        c, s = np.cos(state.yaw), np.sin(state.yaw)
        self.body.set_xy(self.outline @ np.array([[c, s], [-s, c]]) + [state.x, state.y])
        front = self.outline[0, 0] * 0.86
        self.nose.set_data([state.x, state.x + c*front], [state.y, state.y + s*front])

    def show_reference(self, points, bev, dt):
        self.reference.set_data(points[:, 0], points[:, 1])
        occupied, target, vehicle = (bev.data[bev.channels.index(name), :, ::-1] > 0
                                     for name in ('occupancy', 'target', 'vehicle'))
        rgb = np.full((*occupied.shape, 3), 249, dtype=np.uint8)
        rgb[occupied] = (80, 91, 98)
        rgb[target] = (230, 159, 49)
        rgb[vehicle] = (36, 151, 161)
        if self.bev_artist is None:
            front, back, left, right = bev.extent
            self.bev_artist = self.local.imshow(rgb, extent=(-left, right, -back, front),
                                                interpolation='nearest', origin='upper')
        else:
            self.bev_artist.set_data(rgb)
        self.local.set_title(f'Sensor BEV | sampled at {self.step*dt:.1f} s')
        self.local.set_xlabel('Lateral [m]  |  Gray: occupied  ·  Amber: target  ·  Teal: ego')
        self._refresh()

    def advance(self, state, dt, collision, holding):
        self.step += 1
        point = (state.x, state.y)
        if state.v < -0.01:
            self.reverse_segments.append((self.path[-1], point))
            self.reverse.set_segments(self.reverse_segments)
        self.path.append(point)
        self.driven.set_data(*zip(*self.path, strict=True))
        self._place_vehicle(state)
        error = np.hypot(state.x-self.task.goal.x, state.y-self.task.goal.y)
        phase = 'Collision' if collision else 'Zero-speed hold' if holding else 'MPC tracking'
        if holding:
            self.reference.set_visible(False)
        self.world.set_title(f'{phase} | step {self.step} | {self.step*dt:.1f} s\n'
                             f'v {state.v:+.2f} m/s   yaw rate {state.omega:+.2f} rad/s   error {error:.2f} m')
        self._refresh()
        if self.interactive:
            # Keep 0.1 s simulation transitions visible without inventing intermediate states.
            time.sleep(max(0., dt - (time.monotonic() - self.last_update)))
            self.last_update = time.monotonic()

    def _refresh(self):
        if self.interactive:
            self.figure.canvas.draw_idle()
            self.figure.canvas.flush_events()
        if self.closed:
            raise ParkingWindowClosed

    def finish(self, result, path):
        evidence = result.meta['parking_completion']
        end = 'Parking complete' if result.success else f'Ended: {result.failure}'
        if len(self.reference.get_xdata()):
            self.reference.set_visible(True)
            self.reference.set_label('Last network reference')
            self.world.legend(loc='upper right')
        self.world.set_title(f'{end} | {self.step} steps | {result.parking_time:.1f} s\n'
                             f'Position {result.final_pos_err:.2f} m   '
                             f'heading {np.degrees(result.final_yaw_err):.2f}°   '
                             f'hold {evidence["held_seconds"]:.1f} s')
        if self.interactive:
            self.figure.canvas.draw()
        self.figure.savefig(path, dpi=140)

    def wait_until_closed(self):
        if self.interactive:
            plt.show(block=True)
        else:
            plt.close(self.figure)
