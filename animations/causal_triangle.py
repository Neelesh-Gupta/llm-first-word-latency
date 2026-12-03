"""Prefill fills the whole causal N x N attention triangle at once; decode adds one row per token."""
from manim import *

BG = "#0f1117"
N0, NMAX = 8, 11          # prefill tokens, final size after 3 decode steps
S = 0.46                  # cell side
TOP_LEFT = np.array([-5.6, 2.35, 0])


class CausalTriangle(Scene):
    def construct(self):
        self.camera.background_color = BG

        eq = MathTex(r"\text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V", font_size=40)
        eq.to_edge(UP, buff=0.3)

        # every cell of the final 11x11 grid exists from frame 0; cells outside 8x8 start invisible
        cells = {}
        for i in range(NMAX):
            for j in range(NMAX):
                sq = Square(side_length=S)
                sq.move_to(TOP_LEFT + np.array([(j + 0.5) * S, -(i + 0.5) * S, 0]))
                masked = j > i
                visible = i < N0 and j < N0
                if masked:
                    sq.set_stroke(GREY, width=1.5, opacity=0.35 if visible else 0)
                else:
                    sq.set_stroke(WHITE, width=1.5, opacity=0.55 if visible else 0)
                sq.set_fill(BLUE, opacity=0)
                cells[(i, j)] = sq
        grid = VGroup(*cells.values())

        masked_lbl = Text("masked", font_size=22, color=GREY).move_to(
            TOP_LEFT + np.array([5.6 * S, -1.6 * S, 0]))
        keys_lbl = Text("keys →", font_size=22, color=GREY_B).next_to(
            cells[(0, 0)], UP, buff=0.12, aligned_edge=LEFT)
        q_lbl = Text("queries →", font_size=22, color=GREY_B).rotate(-PI / 2).next_to(
            cells[(0, 0)], LEFT, buff=0.12, aligned_edge=UP)

        self.add(eq, grid, masked_lbl, keys_lbl, q_lbl)
        self.wait(0.5)

        # ---- Phase 1: prefill fills all 36 lower-triangle cells at once ----
        cap1 = Text("Prefill: the whole N × N triangle\nin one pass", font_size=28,
                    color=BLUE, line_spacing=0.9).move_to([3.3, 0.9, 0])
        prefill_cells = [cells[(i, j)] for i in range(N0) for j in range(i + 1)]
        self.play(FadeIn(cap1),
                  *[c.animate.set_fill(BLUE, opacity=0.85) for c in prefill_cells],
                  run_time=1.0, rate_func=smooth)
        self.wait(1.5)

        # ---- Phase 2: decode adds one row per token ----
        cap2 = Text("Decode: one new row per token", font_size=28,
                    color=ORANGE).move_to([3.3, -0.6, 0])
        counter = Text("decode step t = 9", font_size=26).move_to([3.3, -1.4, 0])
        self.play(FadeIn(cap2), FadeIn(counter), run_time=0.4)
        new_cells = []
        for r in range(N0, NMAX):           # rows 8, 9, 10 -> tokens t = 9, 10, 11
            row = [cells[(r, j)] for j in range(r + 1)]
            col = [cells[(i, r)] for i in range(r)]  # new masked column
            new_cells += row + col
            new_counter = Text(f"decode step t = {r + 1}", font_size=26).move_to(counter)
            self.play(*[c.animate.set_stroke(opacity=0.55) for c in row],
                      *[c.animate.set_stroke(opacity=0.35) for c in col],
                      Transform(counter, new_counter), run_time=0.35)
            self.play(LaggedStart(*[c.animate.set_fill(ORANGE, opacity=0.9) for c in row],
                                  lag_ratio=0.12), run_time=0.95)
        self.wait(0.6)

        # ---- Loop back to the empty 8x8 grid ----
        self.play(*[c.animate.set_stroke(opacity=0).set_fill(opacity=0) for c in new_cells],
                  *[c.animate.set_fill(opacity=0) for c in prefill_cells],
                  FadeOut(cap1), FadeOut(cap2), FadeOut(counter),
                  run_time=1.2, rate_func=smooth)
        self.wait(0.3)
