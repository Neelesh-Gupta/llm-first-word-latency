"""Roofline (H100): prefill climbs the memory slope as N grows and hits the compute roof; decode stays at AI ~ 1."""
from manim import *

BG = "#0f1117"
BW = 3.35          # TB/s  -> memory roof y = BW * AI  (TFLOP/s)
PEAK = 989.0       # TFLOP/s dense FP16
RIDGE = PEAK / BW  # ~295 FLOP/byte
LOG_BW, LOG_PEAK, LOG_RIDGE = np.log10(BW), np.log10(PEAK), np.log10(RIDGE)
X_MIN, X_MAX, Y_MIN, Y_MAX = -1, 4, -1, 3.4   # log10 ranges


def perf_log(log_ai):
    return min(log_ai + LOG_BW, LOG_PEAK)


class RooflineSlide(Scene):
    def construct(self):
        self.camera.background_color = BG

        # Axes in shifted log units (0 = 10^-1) so the axis lines sit on the left/bottom edges
        ax = Axes(x_range=[0, X_MAX - X_MIN, 1], y_range=[0, Y_MAX - Y_MIN, 1],
                  x_length=10.2, y_length=5.0, tips=False,
                  axis_config={"stroke_color": GREY_B, "stroke_width": 2})
        ax.move_to([0.75, -0.55, 0])

        def P(lx, ly):
            return ax.c2p(lx - X_MIN, ly - Y_MIN)

        xt = VGroup(*[MathTex(f"10^{{{k}}}", font_size=26).next_to(P(k, Y_MIN), DOWN, buff=0.15)
                      for k in range(-1, 5)])
        yt = VGroup(*[MathTex(f"10^{{{k}}}", font_size=26).next_to(P(X_MIN, k), LEFT, buff=0.15)
                      for k in range(0, 4)])
        xlab = Text("arithmetic intensity (FLOP/byte)", font_size=22, color=GREY_B)\
            .next_to(xt, DOWN, buff=0.12)
        ylab = Text("performance (TFLOP/s)", font_size=22, color=GREY_B).rotate(PI / 2)\
            .next_to(yt, LEFT, buff=0.15)

        mem = Line(P(-1, -1 + LOG_BW), P(LOG_RIDGE, LOG_PEAK), color=TEAL, stroke_width=5)
        comp = Line(P(LOG_RIDGE, LOG_PEAK), P(4, LOG_PEAK), color=RED, stroke_width=5)
        mem_lbl = Text("memory roof: 3.35 TB/s", font_size=22, color=TEAL)
        mem_lbl.rotate(mem.get_angle()).move_to(P(1.3, 1.3 + LOG_BW)).shift(UL * 0.42)
        comp_lbl = Text("compute roof: 989 TFLOP/s", font_size=22, color=RED)\
            .next_to(P(3.2, LOG_PEAK), UP, buff=0.15)
        ridge = DashedLine(P(LOG_RIDGE, Y_MIN), P(LOG_RIDGE, LOG_PEAK),
                           color=GREY_B, dash_length=0.1)
        ridge_lbl = Text("ridge ≈ 295", font_size=22, color=GREY_B)\
            .next_to(P(LOG_RIDGE, -0.55), RIGHT, buff=0.12)

        eq = MathTex(r"\text{AI} = \frac{\text{FLOPs}}{\text{bytes moved}}", font_size=36)\
            .to_corner(UL, buff=0.3)

        dec = Dot(P(0, LOG_BW), radius=0.11, color=ORANGE)
        dec_lbl = Text("decode (batch 1): AI ≈ 1", font_size=22, color=ORANGE)\
            .next_to(dec, RIGHT, buff=0.18).shift(DOWN * 0.22)

        u = ValueTracker(0.0)   # log10 N
        pre = always_redraw(lambda: Dot(P(u.get_value(), perf_log(u.get_value())),
                                        radius=0.12, color=BLUE))

        # fixed read-out, so the moving dot never drags text across the roofs
        def readout():
            n = int(round(10 ** u.get_value()))
            word = "token" if n == 1 else "tokens"
            return Text(f"prefill\nN = {n:,} {word}", font_size=24, color=BLUE, line_spacing=0.8)\
                .move_to(P(2.6, 1.7), aligned_edge=LEFT)

        pre_lbl = always_redraw(readout)

        self.add(ax, xt, yt, xlab, ylab, mem, comp, mem_lbl, comp_lbl, ridge, ridge_lbl, eq,
                 dec, dec_lbl, pre, pre_lbl)
        self.wait(0.4)
        self.play(u.animate.set_value(np.log10(4000)), run_time=6, rate_func=smooth)
        self.wait(0.5)
        self.play(u.animate.set_value(0.0), run_time=2, rate_func=smooth)
        self.wait(0.2)
