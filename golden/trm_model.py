"""TRM (mlp_t variant) for Sudoku: float reference, int8 quantizer, int8 golden model.

Structure (follows the TRM reference code, attention replaced by token MLP):

    layer(h):                               # h: [L, D]
        h = rms_over_L(h + SwiGLU_tok(h^T)^T)   # mixes the 97 positions, per channel
        h = rms_over_D(h + SwiGLU_ch(h))        # mixes the 256 channels, per position
    net(h, inj) = layer_2(layer_1(h + inj))

    one supervision round (T = 3, n = 6):
        repeat T times:
            repeat n times: z = net(z, y + x)
            y = net(y, z)
        logits = W_lm y[PUZ:], q_halt = w_q . y[0] + b_q

x is the input embedding (puzzle-embedding rows, then one row per cell).
y and z start from learned vectors and carry across rounds.

The int8 model is the bit-exact contract for the HLS design in hls/src/trm_model.h.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import trm_int as ti

D, CELLS, PUZ, VOCAB = 256, 81, 16, 11
L = CELLS + PUZ          # 97
L_PAD = 128              # token-mix input padded to a multiple of the PE width
TOK_HID, CH_HID = 512, 768
N_LAYERS = 2
STATE_FRAC = 10          # states z, y, x are int16 with scale 2^-10 (range +-32)
GSHIFT = 8               # RMSNorm gain fraction bits
CLIP_PCT = 99.9          # percentile used to clip heavy-tailed activations (SwiGLU h)


@dataclass
class LoopCfg:
    n_sup: int = 16
    t_rec: int = 3
    n_lat: int = 6


# ---------------------------------------------------------------------------
# Float model
# ---------------------------------------------------------------------------

def init_float_params(seed: int = 0) -> dict:
    """Random weights with TRM-like init (std 1/sqrt(fan_in)). For plumbing and
    quantization tests only; real weights come from a trained checkpoint."""
    r = np.random.default_rng(seed)

    def lin(o, i):
        return np.clip(r.normal(0, 1 / math.sqrt(i), (o, i)), -2 / math.sqrt(i), 2 / math.sqrt(i)).astype(np.float32)

    p = {
        "embed": r.normal(0, 1, (VOCAB, D)).astype(np.float32),
        "puz": r.normal(0, 1, (PUZ, D)).astype(np.float32),
        "y_init": r.normal(0, 1, D).astype(np.float32),
        "z_init": r.normal(0, 1, D).astype(np.float32),
        "lm": lin(VOCAB, D),
        "q_w": lin(1, D)[0],
        "q_b": np.float32(-5.0),
        "layers": [],
    }
    for _ in range(N_LAYERS):
        p["layers"].append({
            "tok_g": lin(TOK_HID, L), "tok_u": lin(TOK_HID, L), "tok_d": lin(L, TOK_HID),
            "ch_g": lin(CH_HID, D), "ch_u": lin(CH_HID, D), "ch_d": lin(D, CH_HID),
        })
    return p


def silu(v):
    return v / (1.0 + np.exp(-v))


def _rms(v, axis):
    return v / np.sqrt(np.mean(v * v, axis=axis, keepdims=True))


class FloatTRM:
    def __init__(self, p: dict, record: dict | None = None):
        self.p = p
        self.rec = record  # name -> running max |value|, for calibration

    def _note(self, name, v):
        if self.rec is not None:
            av = np.abs(v)
            self.rec[name] = max(self.rec.get(name, 0.0), float(np.max(av)))
            self.rec[name + "@p"] = max(self.rec.get(name + "@p", 0.0), float(np.percentile(av, CLIP_PCT)))

    def swiglu(self, x, g, u, d, tag):
        self._note(tag + ".in", x)
        a, b = x @ g.T, x @ u.T
        self._note(tag + ".gate", a)
        self._note(tag + ".up", b)
        h = silu(a) * b
        self._note(tag + ".h", h)
        return h @ d.T

    def layer(self, h, lp, i):
        t = self.swiglu(h.T, lp["tok_g"], lp["tok_u"], lp["tok_d"], f"l{i}.tok").T
        self._note(f"l{i}.tok.res", h + t)
        h = _rms(h + t, axis=0)
        c = self.swiglu(h, lp["ch_g"], lp["ch_u"], lp["ch_d"], f"l{i}.ch")
        self._note(f"l{i}.ch.res", h + c)
        return _rms(h + c, axis=1)

    def net(self, h, inj):
        h = h + inj
        for i, lp in enumerate(self.p["layers"]):
            h = self.layer(h, lp, i)
        return h

    def embed(self, tokens):
        return np.concatenate([self.p["puz"], self.p["embed"][tokens]], axis=0)

    def heads(self, y):
        self._note("head.in", y)
        logits = y[PUZ:] @ self.p["lm"].T
        q = float(y[0] @ self.p["q_w"] + self.p["q_b"])
        return logits, q

    def solve(self, tokens, cfg: LoopCfg):
        """Runs cfg.n_sup rounds with no stopping; returns per-round (answer digits, q)."""
        x = self.embed(tokens)
        y = np.tile(self.p["y_init"], (L, 1))
        z = np.tile(self.p["z_init"], (L, 1))
        trace = []
        for _ in range(cfg.n_sup):
            for _ in range(cfg.t_rec):
                for _ in range(cfg.n_lat):
                    z = self.net(z, y + x)
                y = self.net(y, z)
            logits, q = self.heads(y)
            trace.append((token_to_digit(np.argmax(logits, axis=1)), q))
        return trace


def token_to_digit(tok):
    """Token 1 is blank (digit 0), tokens 2..10 are digits 1..9; pad (0) maps to 0."""
    return np.maximum(np.asarray(tok) - 1, 0)


def digits_to_tokens(digits):
    return np.asarray(digits, dtype=np.int64) + 1


# ---------------------------------------------------------------------------
# Quantizer
# ---------------------------------------------------------------------------

def quant_mult(ratio, max_shift: int = 62):
    """Express ratio (scalar or array, > 0) as m * 2^-s with m < 2^31, one
    shared s. Returns (m int64 array or int, s)."""
    ratio = np.asarray(ratio, dtype=np.float64)
    top = float(np.max(ratio))
    s = 30 - int(math.floor(math.log2(top)))
    s = max(1, min(max_shift, s))
    m = np.floor(ratio * (1 << s) + 0.5).astype(np.int64)
    assert np.all(m < 2**31) and np.all(m > 0), (top, s)
    return (int(m) if m.ndim == 0 else m), s


def quant_weight(W, qmax=127):
    """Per-output-row symmetric quantization to [-qmax, qmax] (127: int8, 7: int4).
    qmax = 1 is ternary {-1, 0, 1} with the absmean scale of BitNet b1.58 / TeLLMe
    (scale = mean |W| per row), because the absmax scale would round almost every
    weight to 0. Returns (Wq int64, scale per row)."""
    if qmax == 1:
        sc = np.maximum(np.mean(np.abs(W), axis=1), 1e-12)
        return np.clip(np.floor(W / sc[:, None] + 0.5), -1, 1).astype(np.int64), sc
    sc = np.maximum(np.max(np.abs(W), axis=1), 1e-12) / float(qmax)
    return np.clip(np.floor(W / sc[:, None] + 0.5), -qmax, qmax).astype(np.int64), sc


def quantize(p: dict, calib: dict, wqmax: int = 127) -> dict:
    """Float params + calibration maxima -> integer params for the int8 model.
    wqmax sets the range of the six SwiGLU weight matrices per layer (127 for
    int8, 7 for int4 values held in int8 containers; novelty study P5).
    Activations, heads and states keep their formats."""
    s_state = 2.0 ** -STATE_FRAC
    q = {"layers": []}

    def state(v):
        return ti.sat_v(np.floor(np.asarray(v) / s_state + 0.5), 16)

    q["embed"], q["puz"] = state(p["embed"]), state(p["puz"])
    q["y_init"], q["z_init"] = state(p["y_init"]), state(p["z_init"])

    def swiglu_q(Wg, Wu, Wd, tag, in_pad):
        s_in = calib[tag + ".in"] / 127.0
        s_g, s_u = (calib[tag + k] / 127.0 for k in (".gate", ".up"))
        s_h = calib[tag + ".h@p"] / 127.0      # h = silu(gate) * up is heavy-tailed
        gq, sg_w = quant_weight(Wg, wqmax)
        uq, su_w = quant_weight(Wu, wqmax)
        dq, sd_w = quant_weight(Wd, wqmax)
        if in_pad > Wg.shape[1]:
            pad = in_pad - Wg.shape[1]
            gq = np.pad(gq, ((0, 0), (0, pad)))
            uq = np.pad(uq, ((0, 0), (0, pad)))
        # SiLU table: int8 gate (scale s_g) -> int8 silu (scale s_s)
        lo, hi = silu(-128 * s_g), silu(127 * s_g)
        s_s = max(abs(lo), abs(hi), 0.2785) / 127.0
        lut = ti.silu_lut(s_g, s_s)
        mg, sg = quant_mult(s_in * sg_w / s_g)
        mu, su = quant_mult(s_in * su_w / s_u)
        mh, sh = quant_mult(s_s * s_u / s_h)
        # Residual sum h + f(h) is formed at s_res = s_state * 2^rsh so it fits
        # int16 (RMSNorm is scale-invariant, so its output is back at s_state).
        need = calib[tag + ".res"] * 1.25 / (32767 * s_state)
        rsh = max(0, math.ceil(math.log2(need))) if need > 1 else 0
        s_res = s_state * 2**rsh
        md, sd = quant_mult(s_h * sd_w / s_res)
        m_in, s_in_sh = quant_mult(s_state / s_in)
        return {"Wg": gq, "Wu": uq, "Wd": dq, "lut": lut,
                "mg": mg, "sg": sg, "mu": mu, "su": su, "mh": mh, "sh": sh,
                "md": md, "sd": sd, "m_in": m_in, "s_in": s_in_sh, "rsh": rsh}

    for i, lp in enumerate(p["layers"]):
        q["layers"].append({
            "tok": swiglu_q(lp["tok_g"], lp["tok_u"], lp["tok_d"], f"l{i}.tok", L_PAD),
            "ch": swiglu_q(lp["ch_g"], lp["ch_u"], lp["ch_d"], f"l{i}.ch", D),
        })
    # RMSNorm gains: g = sqrt(N) / s_state * 2^GSHIFT
    q["g_tok"] = int(round(math.sqrt(L) / s_state * 2**GSHIFT))
    q["g_ch"] = int(round(math.sqrt(D) / s_state * 2**GSHIFT))
    assert max(q["g_tok"], q["g_ch"]) < 2**23
    q["gshift"] = GSHIFT
    # Heads: shared int8 input quantization of y
    s_hin = calib["head.in"] / 127.0
    q["m_head"], q["s_head"] = quant_mult(s_state / s_hin)
    # One shared scale for the 11-row LM head, so the argmax compares like with like.
    sc = float(np.max(np.abs(p["lm"]))) / 127.0
    q["lm"] = np.clip(np.floor(p["lm"] / sc + 0.5), -127, 127).astype(np.int64)
    sq = float(np.max(np.abs(p["q_w"]))) / 127.0
    q["q_w"] = np.clip(np.floor(p["q_w"] / sq + 0.5), -127, 127).astype(np.int64)
    q["q_scale"] = s_hin * sq                     # real q = int q * q_scale
    q["q_b"] = int(round(float(p["q_b"]) / q["q_scale"]))
    return q


def calibrate(p: dict, puzzles, cfg: LoopCfg) -> dict:
    rec: dict = {}
    m = FloatTRM(p, rec)
    for pz in puzzles:
        m.solve(digits_to_tokens(pz), cfg)
    return rec


# ---------------------------------------------------------------------------
# Int8 golden model
# ---------------------------------------------------------------------------

class IntTRM:
    def __init__(self, q: dict):
        self.q = q

    def sub_tok(self, h, sp):
        """Token mixing over positions, per channel. h: [L, D] int16."""
        a = ti.requant_v(h.T, sp["m_in"], sp["s_in"], 8)              # [D, L]
        a = np.pad(a, ((0, 0), (0, L_PAD - L)))                        # [D, 128]
        t = ti.swiglu(a, sp["Wg"], sp["Wu"], sp["Wd"], sp["lut"], sp)  # [D, L]
        r = ti.sat_v(ti.rshift_round_v(h.T, sp["rsh"]) + t, 16)
        return ti.rmsnorm_v(r, self.q["g_tok"], self.q["gshift"]).T

    def sub_ch(self, h, sp):
        a = ti.requant_v(h, sp["m_in"], sp["s_in"], 8)                # [L, D]
        c = ti.swiglu(a, sp["Wg"], sp["Wu"], sp["Wd"], sp["lut"], sp)
        r = ti.sat_v(ti.rshift_round_v(h, sp["rsh"]) + c, 16)
        return ti.rmsnorm_v(r, self.q["g_ch"], self.q["gshift"])

    def net(self, h, inj):
        h = ti.sat_v(h + inj, 16)
        for lq in self.q["layers"]:
            h = self.sub_tok(h, lq["tok"])
            h = self.sub_ch(h, lq["ch"])
        return h

    def embed(self, digits):
        return np.concatenate([self.q["puz"], self.q["embed"][digits_to_tokens(digits)]], axis=0)

    def heads(self, y):
        a = ti.requant_v(y, self.q["m_head"], self.q["s_head"], 8)
        logits = a[PUZ:] @ self.q["lm"].T
        q = int(a[0] @ self.q["q_w"]) + self.q["q_b"]
        ans = token_to_digit([ti.argmax_first(row) for row in logits])
        return ans, q

    def init_state(self, digits):
        x = self.embed(digits)
        y = np.tile(self.q["y_init"], (L, 1))
        z = np.tile(self.q["z_init"], (L, 1))
        return x, y, z

    def round(self, x, y, z, cfg: LoopCfg):
        for _ in range(cfg.t_rec):
            inj = ti.sat_v(y + x, 16)
            for _ in range(cfg.n_lat):
                z = self.net(z, inj)
            y = self.net(y, z)
        return y, z

    def solve(self, digits, cfg: LoopCfg, stop: dict | None = None):
        """Returns the per-round trace and the stop round under `stop`
        (stop=None runs all cfg.n_sup rounds). Trace entries:
        (round, answer digits, q_halt, same_as_prev, check_ok, stop)."""
        digits = np.asarray(digits, dtype=np.int64)
        x, y, z = self.init_state(digits)
        trace, prev, cnt = [], None, 0
        for r in range(1, cfg.n_sup + 1):
            y, z = self.round(x, y, z, cfg)
            ans, q = self.heads(y)
            same = prev is not None and bool(np.array_equal(ans, prev))
            chk = ti.sudoku_check(ans, digits)
            if stop is not None:
                st, cnt = ti.stop_decide(stop, r, q, same, chk, cnt, n_sup=cfg.n_sup)
            else:
                st = r == cfg.n_sup
            trace.append((r, ans, q, same, chk, st))
            prev = ans
            if st:
                break
        return trace
