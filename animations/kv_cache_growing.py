"""Decode with a KV cache: each step appends one k/v row and one query sweeps the cached rows."""
from manim import *

BG = "#0f1117"
CW = 0.22            # cell width
ROW_GAP = 0.34       # vertical spacing between cached rows
K_X, V_X = -1.6, 1.4
TOP_Y = 1.55
N_START, STEPS = 5, 4


def make_bar(color, n=8):
    bar = VGroup(*[Square(side_length=CW) for _ in range(n)]).arrange(RIGHT, buff=0.03)
    bar.set_stroke(WHITE, width=1, opacity=0.6).set_fill(color, opacity=0.85)
    return bar


def row_pos(x, i):
    return np.array([x, TOP_Y - i * ROW_GAP, 0])


class KvCacheGrowing(Scene):
    def construct(self):
        self.camera.background_color = BG
        rng = np.random.default_rng(3)

        eq = MathTex(r"o_t = \text{softmax}\left(\frac{q_t K_{1:t}^\top}{\sqrt{d_k}}\right)V_{1:t}",
                     font_size=38).to_edge(UP, buff=0.3)

        k_rows = [make_bar(BLUE).move_to(row_pos(K_X, i)) for i in range(N_START)]
        v_rows = [make_bar(BLUE).move_to(row_pos(V_X, i)) for i in range(N_START)]
        k_lbl = Text("K cache", font_size=24).next_to(row_pos(K_X, 0), UP, buff=0.35)
        v_lbl = Text("V cache", font_size=24).next_to(row_pos(V_X, 0), UP, buff=0.35)

        t = ValueTracker(N_START)
        t_lbl = always_redraw(lambda: MathTex(f"t = {int(round(t.get_value()))}",
                                              font_size=36).move_to([-5.3, -2.9, 0]))
        note = Text("each step: one new row, every cached row read once, nothing recomputed",
                    font_size=20, color=GREY_B).move_to([0.9, -2.9, 0])

        self.add(eq, k_lbl, v_lbl, *k_rows, *v_rows, t_lbl, note)
        self.wait(0.4)

        new_rows = []
        for step in range(STEPS):
            n_rows = N_START + step + 1          # rows after appending
            idx = n_rows - 1
            # token enters
            x_tok = MathTex("x_t", font_size=34).move_to([-6.2, 0.6, 0])
            self.play(FadeIn(x_tok, shift=RIGHT * 0.4), t.animate.set_value(n_rows), run_time=0.25)
            # split into q, k, v
            q = make_bar(ORANGE).move_to([-4.5, 1.0, 0])
            k = make_bar(ORANGE).move_to([-4.5, 0.6, 0])
            v = make_bar(ORANGE).move_to([-4.5, 0.2, 0])
            ql = MathTex("q_t", font_size=26).next_to(q, LEFT, buff=0.1)
            self.play(ReplacementTransform(x_tok.copy(), VGroup(q, k, v)), FadeIn(ql),
                      FadeOut(x_tok), run_time=0.3)
            # k_t, v_t slide onto the caches; q_t moves beside the top of the K stack
            q_grp = VGroup(q, ql)
            self.play(k.animate.move_to(row_pos(K_X, idx)),
                      v.animate.move_to(row_pos(V_X, idx)),
                      q_grp.animate.next_to(row_pos(K_X - 1.1, 0), LEFT, buff=0.1),
                      run_time=0.4)
            k_rows.append(k)
            v_rows.append(v)
            new_rows += [k, v]
            # q sweeps down the K stack; every row it meets flashes (one dot product each)
            q_target = q_grp.copy().next_to(row_pos(K_X - 1.1, idx), LEFT, buff=0.1)
            self.play(q_grp.animate.move_to(q_target),
                      LaggedStart(*[Indicate(r, color=YELLOW, scale_factor=1.06) for r in k_rows],
                                  lag_ratio=0.25),
                      run_time=0.6, rate_func=linear)
            # attention weights next to V, then the output o_t
            w = np.exp(rng.normal(0, 1, n_rows))
            w /= w.sum()
            bars = VGroup(*[Rectangle(width=0.05 + 1.6 * wi, height=0.2)
                            .set_stroke(width=0).set_fill(YELLOW, 0.85)
                            .move_to(row_pos(V_X + 1.15, i), aligned_edge=LEFT)
                            for i, wi in enumerate(w)])
            o = make_bar(TEAL).move_to([5.45, 0.4, 0])
            ol = MathTex("o_t", font_size=30).next_to(o, UP, buff=0.12)
            arrow = Arrow([3.9, 0.4, 0], o.get_left(), buff=0.1, stroke_width=3,
                          max_tip_length_to_length_ratio=0.2, color=GREY_B)
            self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in bars], lag_ratio=0.08),
                      run_time=0.25)
            self.play(GrowArrow(arrow), FadeIn(o), FadeIn(ol), run_time=0.2)
            self.wait(0.8)                       # hold o_t long enough to read
            self.play(FadeOut(VGroup(q_grp, bars, o, ol, arrow)), run_time=0.15)

        self.wait(0.4)
        # loop: the four new (orange) rows fade out, back to the five prefill rows
        self.play(*[FadeOut(r) for r in new_rows], t.animate.set_value(N_START),
                  run_time=1.2, rate_func=smooth)
        self.wait(0.3)
