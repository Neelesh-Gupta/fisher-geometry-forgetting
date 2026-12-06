"""fisher-projection: decompose an update along the Fisher eigenvectors and drop the stiff component.

Same 45-degree valley as the post: F = R diag(1, 100) R^T, stiff u_1 = (-1, 1)/sqrt(2) with lambda_1 = 100,
flat u_2 = (1, 1)/sqrt(2) with lambda_2 = 1. Update dtheta = (1.2, 0.3):
c_1 = -0.636, c_2 = 1.061, forgetting 1/2 (lambda_1 c_1^2 + lambda_2 c_2^2) = 20.81 -> 0.56 after projection.
"""
from manim import *
import numpy as np

BG = "#0f1117"
U1 = np.array([-1.0, 1.0]) / np.sqrt(2)    # stiff, lambda_1 = 100
U2 = np.array([1.0, 1.0]) / np.sqrt(2)     # flat,  lambda_2 = 1
L1, L2 = 100.0, 1.0
DELTA = np.array([1.2, 0.3])
C1, C2 = DELTA @ U1, DELTA @ U2


class FisherProjection(Scene):
    def construct(self):
        self.camera.background_color = BG
        axes = Axes(x_range=[-1.5, 1.8, 0.5], y_range=[-1.2, 1.8, 0.5], x_length=6.3, y_length=5.7,
                    axis_config={"color": GREY_C, "stroke_width": 1.5}, tips=False).to_edge(LEFT, buff=0.4)
        P = lambda v: axes.c2p(*v)
        t = np.linspace(0, TAU, 400)
        ellipses = VGroup()
        for level in (0.1, 0.5, 1.2):
            r = np.sqrt(2 * level)
            pts = r * (np.cos(t)[:, None] * U2 / np.sqrt(L2) + np.sin(t)[:, None] * U1 / np.sqrt(L1))
            ellipses.add(VMobject(color=RED_E, stroke_width=2.5).set_points_as_corners([P(q) for q in pts]))
        stiff_axis = DashedLine(P(-1.1 * U1), P(1.1 * U1), color=RED_B, stroke_width=2, dash_length=0.1)
        flat_axis = DashedLine(P(-1.1 * U2), P(1.55 * U2), color=GREEN_B, stroke_width=2, dash_length=0.1)
        lab1 = MathTex(r"u_1,\ \lambda_1 = 100", font_size=26, color=RED_B).next_to(P(1.1 * U1), UP, buff=0.08)
        lab2 = MathTex(r"u_2,\ \lambda_2 = 1", font_size=26, color=GREEN_B).next_to(P(1.55 * U2), RIGHT, buff=0.08)

        s = ValueTracker(0.0)        # 0: raw update, 1: split into eigen-components
        keep1 = ValueTracker(1.0)    # 1: stiff component present, 0: projected away

        def arrow(end, color, opacity, start=ORIGIN):
            return Arrow(P(start), P(end), buff=0, color=color, stroke_width=6,
                         max_tip_length_to_length_ratio=0.12).set_opacity(max(opacity, 0.0))

        raw = always_redraw(lambda: arrow(DELTA, YELLOW, 1 - s.get_value()))
        comp1 = always_redraw(lambda: arrow(DELTA + s.get_value() * (C1 * U1 - DELTA), RED,
                                            s.get_value() * keep1.get_value()))
        comp2 = always_redraw(lambda: arrow(DELTA + s.get_value() * (C2 * U2 - DELTA), GREEN, s.get_value()))
        result = always_redraw(lambda: arrow(C2 * U2 + keep1.get_value() * C1 * U1, YELLOW,
                                             s.get_value() * 0.9))

        eq_form = MathTex(r"\tfrac12\,\Delta\theta^\top F\,\Delta\theta = \tfrac12\big(\lambda_1 c_1^2 + \lambda_2 c_2^2\big)",
                          font_size=32)
        eq_proj = MathTex(r"\Delta\theta_{\text{proj}} = \big(I - u_1 u_1^\top\big)\,\Delta\theta", font_size=32)
        eq_bound = MathTex(r"\tfrac12\,\Delta\theta_{\text{proj}}^\top F\,\Delta\theta_{\text{proj}} \le \tfrac12\,\lambda_{k+1}\,\lVert\Delta\theta\rVert^2",
                           font_size=28, color=GREY_A)
        cost_label = Text("predicted forgetting", font_size=24)
        cost = DecimalNumber(0.5 * (L1 * C1**2 + L2 * C2**2), num_decimal_places=2, font_size=44, color=YELLOW)
        cost.add_updater(lambda m: m.set_value(0.5 * (L1 * (keep1.get_value() * C1) ** 2 + L2 * C2**2)).set_color(interpolate_color(GREEN, YELLOW, keep1.get_value())))
        cost_row = VGroup(cost_label, cost).arrange(RIGHT, buff=0.35)
        panel = VGroup(eq_form, eq_proj, eq_bound, cost_row).arrange(DOWN, buff=0.45, aligned_edge=LEFT)
        panel.to_edge(RIGHT, buff=0.4).shift(UP * 0.3)
        eq_proj.set_opacity(0.35)

        self.add(axes, ellipses, stiff_axis, flat_axis, lab1, lab2, raw, comp1, comp2, result, panel, cost)
        self.wait(0.6)
        # split the update along the Fisher eigenvectors
        self.play(s.animate.set_value(1.0), run_time=2.0, rate_func=smooth)
        self.wait(0.5)
        # project: delete the stiff component; the forgetting estimate collapses
        self.play(keep1.animate.set_value(0.0), eq_proj.animate.set_opacity(1.0),
                  run_time=2.2, rate_func=smooth)
        self.wait(1.6)
        # loop back to the raw update
        self.play(keep1.animate.set_value(1.0), eq_proj.animate.set_opacity(0.35), run_time=1.0)
        self.play(s.animate.set_value(0.0), run_time=1.3, rate_func=smooth)
        self.wait(0.3)
