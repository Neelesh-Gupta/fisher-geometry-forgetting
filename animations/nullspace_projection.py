"""nullspace-projection: a row of a Task B update splits into the part Task A's inputs can see
(inside span(U_A), removed) and the part they can't (orthogonal, kept): dW_proj = dW (I - U_A U_A^T)."""
from manim import *
import numpy as np

BG = "#0f1117"
FULL = np.array([1.3, 0.9, 1.7])           # one row of Delta W, in the layer's input space
IN_PLANE = np.array([1.3, 0.9, 0.0])       # Delta W U_A U_A^T (span(U_A) = the xy-plane here)
NORMAL = FULL - IN_PLANE                   # Delta W_proj


class NullspaceProjection(ThreeDScene):
    def construct(self):
        self.camera.background_color = BG
        self.set_camera_orientation(phi=66 * DEGREES, theta=-52 * DEGREES, zoom=1.05)

        axes = ThreeDAxes(x_range=[-2.5, 2.5, 1], y_range=[-2.5, 2.5, 1], z_range=[-0.5, 2.5, 1],
                          x_length=5, y_length=5, z_length=3,
                          axis_config={"color": GREY_C, "stroke_width": 1.5})
        plane = Square(side_length=4.4, stroke_color=RED_C, stroke_width=2,
                       fill_color=RED_E, fill_opacity=0.28)
        rng = np.random.default_rng(3)
        xa = rng.uniform(-1.9, 1.9, size=(30, 2))
        dots = VGroup(*[Dot3D([x, y, 0], radius=0.045, color=GREY_A) for x, y in xa])

        s = ValueTracker(0.0)        # 0: one yellow update, 1: split into red + green parts
        red_on = ValueTracker(1.0)   # phase 3 removes the in-plane part

        def arrow(end: np.ndarray, color, opacity: float) -> Mobject:
            a = Arrow3D(ORIGIN, end, color=color, thickness=0.03, height=0.22, base_radius=0.07)
            return a.set_opacity(max(opacity, 0.0))

        raw = always_redraw(lambda: arrow(FULL, YELLOW, 1 - s.get_value()))
        red = always_redraw(lambda: arrow(FULL + s.get_value() * (IN_PLANE - FULL), RED,
                                          s.get_value() * red_on.get_value()))
        green = always_redraw(lambda: arrow(FULL + s.get_value() * (NORMAL - FULL), GREEN, s.get_value()))
        guide = always_redraw(lambda: DashedLine(
            FULL + s.get_value() * (IN_PLANE - FULL), FULL, color=GREY_B, stroke_width=2,
            dash_length=0.08).set_opacity(0.8 * s.get_value()))

        eq = MathTex(r"\Delta W_{\text{proj}} = \Delta W\,(I - U_A U_A^\top)", font_size=36).to_corner(UL, buff=0.35)
        legend = VGroup(
            Text("red plane: span(U_A), where Task A inputs live", font_size=18, color=RED_B),
            Text("yellow: one row of a raw Task B update", font_size=18, color=YELLOW),
            Text("red: in-plane part, changes Task A outputs", font_size=18, color=RED),
            Text("green: orthogonal part, invisible to Task A", font_size=18, color=GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).to_corner(DL, buff=0.35)
        check = MathTex(r"\Delta W_{\text{proj}}\, x_A = 0", font_size=40, color=GREEN).to_corner(UR, buff=0.5)
        check_sub = Text("for every x_A in the plane", font_size=20, color=GREEN_B).next_to(check, DOWN, buff=0.12)
        for m in (legend[2], legend[3], check, check_sub):
            m.set_opacity(0)
        self.add_fixed_in_frame_mobjects(eq, legend, check, check_sub)

        self.add(axes, plane, dots, raw, red, green, guide)
        self.wait(0.3)
        # phase 1: turn the view so the update visibly leaves the plane
        self.move_camera(theta=-28 * DEGREES, run_time=2.2, rate_func=smooth)
        # phase 2: split the update into its in-plane and orthogonal parts
        self.play(s.animate.set_value(1.0), legend[2].animate.set_opacity(1),
                  legend[3].animate.set_opacity(1), run_time=2.4, rate_func=smooth)
        # phase 3: the projection deletes the in-plane part; Task A's points are untouched
        self.play(red_on.animate.set_value(0.0), check.animate.set_opacity(1),
                  check_sub.animate.set_opacity(1), run_time=1.3)
        self.wait(1.2)
        # loop back: restore the red part, merge, rotate home
        self.play(red_on.animate.set_value(1.0), check.animate.set_opacity(0),
                  check_sub.animate.set_opacity(0), run_time=0.7)
        self.move_camera(theta=-52 * DEGREES, run_time=1.8, rate_func=smooth,
                         added_anims=[s.animate.set_value(0.0), legend[2].animate.set_opacity(0),
                                      legend[3].animate.set_opacity(0)])
        self.wait(0.2)
