"""tilted-valley: plain SGD, diagonal EWC, full-Fisher EWC and null-space projection on a 45-degree Task A valley.

Same numbers as cell 6 of the post: H_A = R diag(1, 100) R^T, Task B bowl at b = (2, 1),
gradient descent with lr 0.009 for 3000 steps; diagonal EWC lambda = 0.026, full EWC lambda = 1.
"""
from manim import *
import numpy as np

BG = "#0f1117"
c45 = np.cos(np.pi / 4)
R = np.array([[c45, -c45], [c45, c45]])
H_A = R @ np.diag([1.0, 100.0]) @ R.T
U_FLAT, U_STIFF = R[:, 0], R[:, 1]
B = np.array([2.0, 1.0])


def loss_A(th: np.ndarray) -> float:
    return 0.5 * th @ H_A @ th


def descend(grad) -> np.ndarray:
    th, path = np.zeros(2), [np.zeros(2)]
    for _ in range(3000):
        th = th - 0.009 * grad(th)
        path.append(th.copy())
    return np.array(path)


def by_arclength(path: np.ndarray, n: int = 400) -> np.ndarray:
    """Resample a path so equal steps of the tracker move the dot equal distances."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    s /= s[-1]
    grid = np.linspace(0, 1, n)
    return np.stack([np.interp(grid, s, path[:, 0]), np.interp(grid, s, path[:, 1])], 1)


METHODS = [
    ("plain SGD", BLUE, lambda th: th - B),
    ("diagonal EWC", ORANGE, lambda th: th - B + 0.026 * np.diag(H_A) * th),
    ("full-Fisher EWC", GREEN, lambda th: th - B + 1.0 * H_A @ th),
    ("null-space proj.", RED, lambda th: U_FLAT * (U_FLAT @ (th - B))),
]


class TiltedValley(Scene):
    def construct(self):
        self.camera.background_color = BG
        axes = Axes(
            x_range=[-0.5, 2.5, 0.5], y_range=[-0.75, 1.75, 0.5], x_length=7.5, y_length=6.25,
            axis_config={"color": GREY_B, "stroke_width": 2, "include_ticks": True},
            tips=False,
        ).to_edge(LEFT, buff=0.35).shift(DOWN * 0.15)
        labels = VGroup(
            MathTex(r"\theta_1", font_size=30).next_to(axes.x_axis.get_end(), DOWN, buff=0.15),
            MathTex(r"\theta_2", font_size=30).next_to(axes.y_axis.get_end(), LEFT, buff=0.15),
        )

        def clipped(points: np.ndarray, **kw) -> VGroup:
            """Polyline through data-space points, cut wherever it leaves the axes window."""
            inside = ((points[:, 0] >= -0.5) & (points[:, 0] <= 2.5)
                      & (points[:, 1] >= -0.75) & (points[:, 1] <= 1.75))
            runs, cur = VGroup(), []
            for q, ok in zip(points, inside):
                if ok:
                    cur.append(axes.c2p(*q))
                elif cur:
                    if len(cur) > 1:
                        runs.add(VMobject(**kw).set_points_as_corners(cur))
                    cur = []
            if len(cur) > 1:
                runs.add(VMobject(**kw).set_points_as_corners(cur))
            return runs

        t_grid = np.linspace(0, TAU, 600)

        def ellipse(level: float, **kw) -> VGroup:
            r = np.sqrt(2 * level)
            pts = r * (np.cos(t_grid)[:, None] * U_FLAT + np.sin(t_grid)[:, None] * U_STIFF / 10.0)
            return clipped(pts, **kw)

        red_contours = VGroup(*[ellipse(c, color=RED_E, stroke_width=2.5, stroke_opacity=0.85)
                                for c in (0.1, 0.5, 1.2, 3.0)])
        blue_contours = VGroup(*[
            clipped(B + r * np.stack([np.cos(t_grid), np.sin(t_grid)], 1),
                    color=BLUE_D, stroke_width=2, stroke_opacity=0.6)
            for r in (0.45, 1.0, 1.4)])
        star_A = Star(5, outer_radius=0.14, color=RED, fill_opacity=1).move_to(axes.c2p(0, 0))
        star_B = Star(5, outer_radius=0.14, color=BLUE, fill_opacity=1).move_to(axes.c2p(*B))
        tag_A = Text("Task A optimum", font_size=18, color=RED_B).next_to(star_A, DR, buff=0.08)
        tag_B = Text("Task B optimum", font_size=18, color=BLUE_B).next_to(star_B, UP, buff=0.12)

        # right-hand panel: the Fisher, its diagonal, and a live forgetting table
        F_tex = MathTex(r"F = \begin{pmatrix} 50.5 & -49.5 \\ -49.5 & 50.5 \end{pmatrix}", font_size=34)
        diag_tex = MathTex(r"\operatorname{diag}(F) = (50.5,\ 50.5)", font_size=30, color=GREY_A)
        head = MathTex(r"\mathcal{L}_A \text{ (forgetting)}", font_size=30)
        rows, values = VGroup(), []
        paths = [by_arclength(descend(g)) for _, _, g in METHODS]
        s = ValueTracker(0.0)

        def point_at(p: np.ndarray) -> np.ndarray:
            x = s.get_value() * (len(p) - 1)
            i = min(int(x), len(p) - 2)
            return p[i] + (x - i) * (p[i + 1] - p[i])

        for (name, col, _), p in zip(METHODS, paths):
            num = DecimalNumber(0, num_decimal_places=2, font_size=30, color=col)
            num.add_updater(lambda m, p=p: m.set_value(loss_A(point_at(p))))
            values.append(num)
            rows.add(Text(name, font_size=24, color=col))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        panel = VGroup(F_tex, diag_tex, head, rows).arrange(DOWN, buff=0.38, aligned_edge=LEFT)
        panel.to_edge(RIGHT, buff=1.6).shift(UP * 0.2)
        for name_txt, num in zip(rows, values):          # numbers in their own column
            num.move_to([panel.get_right()[0] + 0.25, name_txt.get_y(), 0], aligned_edge=LEFT)

        trails, dots = VGroup(), VGroup()
        for (_, col, _), p in zip(METHODS, paths):
            trails.add(always_redraw(lambda p=p, col=col: self._trail(axes, p, point_at, s, col)))
            dots.add(always_redraw(lambda p=p, col=col: Dot(axes.c2p(*point_at(p)), radius=0.08, color=col)))

        # the diagonal's view of the valley: same level-2 set, but drawn as a circle
        r_diag = np.sqrt(2 * 2.0 / 50.5)
        diag_circle = DashedVMobject(axes.plot_parametric_curve(
            lambda t: r_diag * np.array([np.cos(t), np.sin(t)]), t_range=[0, TAU],
            color=GREY_A, stroke_width=3), num_dashes=24)
        level2 = ellipse(2.0, color=YELLOW, stroke_width=4)
        circle_tag = Text("what diagonal EWC sees", font_size=20, color=GREY_A)
        circle_tag.add_background_rectangle(color=BG, opacity=0.85)
        circle_tag.next_to(axes.c2p(0.2, -0.45), RIGHT, buff=0.05)

        self.add(axes, labels, blue_contours, red_contours, star_A, star_B, tag_A, tag_B,
                 panel, *values, trails, dots)
        self.wait(0.3)
        # phase 1: the diagonal sees a round bowl where the true valley is a tilted needle
        self.play(Create(level2), FadeIn(diag_circle), FadeIn(circle_tag),
                  Indicate(diag_tex, color=ORANGE), run_time=1.2)
        self.wait(0.8)
        self.play(FadeOut(level2), FadeOut(diag_circle), FadeOut(circle_tag), run_time=0.6)
        # phase 2: four optimisers leave the Task A optimum
        self.play(s.animate.set_value(1.0), run_time=5, rate_func=smooth)
        self.wait(1.0)
        # loop: trails retract back to the start
        self.play(s.animate.set_value(0.0), run_time=1.2, rate_func=smooth)
        self.wait(0.2)

    @staticmethod
    def _trail(axes, p, point_at, s, col) -> VMobject:
        k = int(s.get_value() * (len(p) - 1))
        pts = [axes.c2p(*q) for q in p[: k + 1]] + [axes.c2p(*point_at(p))]
        line = VMobject(color=col, stroke_width=4)
        if len(pts) >= 2:
            line.set_points_as_corners(pts)
        else:
            line.set_points_as_corners([pts[0], pts[0] + 1e-4 * RIGHT])
        return line
