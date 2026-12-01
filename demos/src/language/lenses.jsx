/*
 * The lenses: P(next character | context) as a keyboard whose keys grow and shrink with it, and
 * as the interval that keeps the history of what was chosen.
 *
 * Certainty is brightness everywhere: a probability is how much light comes off its mark.
 */
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import { ALPHABET, COLORS, MONO, NAME, bits, glyph, lit, pct, probs, scanlines, strike, useCanvas, useSpring, warm } from "./lm";

const power = (p) => 0.06 + 0.62 * Math.sqrt(p);          // a probability as phosphor drive
const inkOn = (t) => (t > 0.42 ? COLORS.ground : COLORS.ink);  // lettering that stays legible on it

function hit(rects, x, y) {
  for (let i = rects.length - 1; i >= 0; i--) {
    const r = rects[i];
    if (x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h) return r;
  }
  return null;
}

/** Pointer over a canvas of hit rectangles: hover for the readout, click for the pick. */
function usePointer(rects, onPick) {
  const [hover, setHover] = useState(null);
  const at = (e) => { const b = e.currentTarget.getBoundingClientRect(); return hit(rects.current, e.clientX - b.left, e.clientY - b.top); };
  return [hover, {
    onMouseMove: (e) => setHover(at(e)),
    onMouseLeave: () => setHover(null),
    onClick: (e) => { const r = at(e); if (r && onPick) onPick(r.pick, r); },
  }];
}

export function Readout({ children }) {
  return <p className="lm-readout" aria-live="polite">{children ?? " "}</p>;
}

function frame(ctx, r, colour = COLORS.accent) {
  ctx.strokeStyle = colour; ctx.lineWidth = 2;
  ctx.strokeRect(r.x + 1, r.y + 1, Math.max(2, r.w - 2), Math.max(2, r.h - 2));
}

// =====================================================================================
// the keyboard
// =====================================================================================

// The 41 characters where a keyboard has them; the apostrophe where it sits beside the l
export const KEYBOARD = [[..."1234567890"], [..."qwertyuiop"], [..."asdfghjkl'"], [..."zxcvbnm,."], [" ", "\n"]];
const KEY_OF = Object.fromEntries(KEYBOARD.flatMap((row, r) => row.map((c, k) => [c, { r, k }])));

/** The slots of a plain keyboard, in units: where every key lives when nothing is predicted. */
function slots(w, h) {
  const unit = Math.min(w / 11, h / 5.5);
  const x0 = (w - unit * 11) / 2, y0 = (h - unit * 5.5) / 2;
  const offset = [0, 0.3, 0.6, 1.0];
  const out = {};
  for (const [c, { r, k }] of Object.entries(KEY_OF)) {
    let x, kw;
    if (r < 4) { x = x0 + (offset[r] + k) * unit; kw = unit; }
    else if (c === " ") { x = x0 + 2.6 * unit; kw = 5 * unit; }
    else { x = x0 + 8.6 * unit; kw = 1.8 * unit; }
    out[c] = { x, y: y0 + r * unit * 1.1, w: kw, h: unit, cx: x + kw / 2, cy: y0 + r * unit * 1.1 + unit / 2 };
  }
  return { unit, slot: out };
}

/**
 * in place: every key stays where it is on a keyboard and grows or shrinks about its own centre,
 * its area in proportion to p (the space and the return keep their own aspect). The empty slot
 * stays ruled, so the keyboard is always there to read.
 */
function inPlaceSize(v, slot, unit) {
  const area = Math.min(v * 7, 4) * unit * unit;      // a certain key is about four slots big
  const aspect = slot.w / slot.h;
  const kh = Math.max(unit * 0.16, Math.sqrt(area / aspect));
  return { w: Math.max(unit * 0.16, kh * aspect), h: kh };
}

/**
 * The keyboard. Every key stays where it is and grows or shrinks about its own centre with what
 * the model expects next. `ghost` is a second model whose key sizes are drawn as dashed outlines
 * over the first, so what more context buys is the gap between a key and its outline. `flash`
 * marks the key last typed.
 */
export function Keyboard({ model, context, onPick, ghost = null, flash = null }) {
  // the keys slide to their new sizes, so a keystroke reads as the distribution moving, not a new picture
  const [p] = useSpring(probs(model, context));
  const gTarget = ghost ? probs(ghost, context) : null;
  const [gMoving] = useSpring(gTarget);
  const g = gTarget ? gMoving : null;
  const rects = useRef([]);
  const [hover, handlers] = usePointer(rects, onPick);

  const ref = useCanvas((ctx, w, h) => {
    const { unit, slot } = slots(w, h);
    const keys = [];
    for (const [c, s] of Object.entries(slot)) {
      ctx.strokeStyle = COLORS.graticule; ctx.lineWidth = 1;
      ctx.strokeRect(s.x + 3.5, s.y + 3.5, s.w - 7, s.h - 7);
      const i = ALPHABET.indexOf(c);
      const v = Math.max(0, p[i]);                         // a spring can overshoot below nothing
      const size = inPlaceSize(v, s, unit);
      keys.push({ x: s.cx - size.w / 2, y: s.cy - size.h / 2, w: size.w, h: size.h, i, c, v, pick: c, s });
    }
    keys.sort((a, b) => a.v - b.v);                     // the likely ones on top of their neighbours
    for (const r of keys) { ctx.fillStyle = lit(power(r.v)); ctx.fillRect(r.x, r.y, r.w, r.h); }
    scanlines(ctx, w, h, 0.3);
    if (g) {
      ctx.strokeStyle = "rgba(201, 255, 74, 0.7)"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
      for (const r of keys) {
        const gs = inPlaceSize(Math.max(0, g[r.i]), r.s, unit);
        ctx.strokeRect(r.s.cx - gs.w / 2, r.s.cy - gs.h / 2, gs.w, gs.h);
      }
      ctx.setLineDash([]);
    }
    for (const r of keys) {
      const s = Math.max(10, Math.min(28, Math.min(r.w, r.h) * 0.45));
      const inside = r.w > s * 1.1 && r.h > s * 1.1;
      ctx.font = `600 ${s}px ${MONO}`;
      ctx.textAlign = "center";
      ctx.fillStyle = inside ? inkOn(power(r.v)) : COLORS.prose;
      ctx.fillText(glyph(r.c), r.s.cx, inside ? r.s.cy + s * 0.35 : r.s.y + 3 + s);
      ctx.textAlign = "left";
    }
    // the likeliest key: a short rule of the accent under it, quiet enough not to compete with the sizes
    const best = keys.reduce((a, b) => (b.v > a.v ? b : a));
    ctx.fillStyle = COLORS.accent;
    ctx.fillRect(best.s.cx - best.s.w * 0.3, best.s.y + best.s.h - 5, best.s.w * 0.6, 2);
    const mark = (c, colour) => { const r = keys.find((k) => k.c === c); if (r) frame(ctx, { x: Math.min(r.x, r.s.x), y: Math.min(r.y, r.s.y), w: Math.max(r.w, r.s.w), h: Math.max(r.h, r.s.h) }, colour); };
    if (flash != null) mark(flash, COLORS.ink);
    if (hover) mark(hover.c, COLORS.accent);
    // what the pointer finds is the slot, so a key too small to see can still be pressed
    rects.current = keys.map((r) => ({ ...r, x: Math.min(r.x, r.s.x), y: Math.min(r.y, r.s.y), w: Math.max(r.w, r.s.w), h: Math.max(r.h, r.s.h) }));
  }, [p, g, hover, flash]);

  return (
    <div className="lm-lens">
      <div className="lm-canvas lm-click" {...handlers}><canvas ref={ref} /></div>
      <Readout>{hover
        ? <>P(<b>{glyph(hover.c)}</b>) = <b>{pct(hover.v)}</b>{g ? <> · {NAME[ghost]} <b>{pct(g[hover.i])}</b></> : null} · {bits(hover.v).toFixed(2)} bits · click or type it</>
        : <>every key grows or shrinks where it is, its area the chance it comes next{g ? <> · the dashed outlines are the {NAME[ghost]}'s</> : null}</>}</Readout>
    </div>
  );
}

// =====================================================================================
// the interval, A2c: the history, with a look ahead
// =====================================================================================

function useSteps(model, context, path, back, end) {
  return useMemo(() => {
    warm(model, context + path.slice(0, end), end - Math.max(0, end - back));
    const out = [];
    for (let k = Math.max(0, end - back); k <= end; k++) {
      out.push({ k, p: probs(model, context + path.slice(0, k)), chosen: k < path.length ? ALPHABET.indexOf(path[k]) : -1 });
    }
    return out;
  }, [model, context, path, back, end]);
}

/** The bits of the characters the columns show — only those, so a long text costs no more than a short one. */
function usePathBits(model, context, path, back, end) {
  return useMemo(() => {
    let lp = 0;
    for (let k = Math.max(0, end - back); k < end; k++) lp += Math.log2(probs(model, context + path.slice(0, k))[ALPHABET.indexOf(path[k])]);
    return -lp;
  }, [model, context, path, back, end]);
}

/** The probabilities as bands down a column, in the alphabet's order, each as bright as it is likely. */
function bands(ctx, p, x, y, w, h, { chosen = -1, dim = 1, k } = {}) {
  const out = [];
  let total = 0;
  for (let i = 0; i < p.length; i++) total += Math.max(0, p[i]);   // a spring in flight may not sum to one
  let at = 0;
  for (let i = 0; i < p.length; i++) {
    const v = Math.max(0, p[i]) / (total || 1);
    const size = v * h;
    const r = { x, y: y + at, w, h: size };
    const t = power(v) * dim;
    ctx.fillStyle = i === chosen ? strike(0.85) : lit(t);
    ctx.fillRect(r.x, r.y, r.w, Math.max(0, r.h - 0.6));
    out.push({ ...r, i, c: ALPHABET[i], v, t: i === chosen ? 1 : t, chosen: i === chosen, k, pick: ALPHABET[i] });
    at += size;
  }
  return out;
}

const STILL = [0];

/**
 * Arithmetic coding, drawn: every column is [0, 1] cut into the probabilities of every character, and the chosen
 * band is stretched into the next column. What is left of the first column after every step is
 * the probability of the whole path; -log2 of it is its length in bits. Along the edge of the
 * current column, each band carries the step after it.
 *
 * The bands move on springs, and a new character slides the columns one to the left, the new one
 * coming in from the right. The bar underneath walks back through the whole history.
 */
export function Interval({ model, context, path, onPick, onBranch, columns = 5, after = null, writing = false }) {
  const back = columns - 1;
  const V = ALPHABET.length;
  const [scroll, setScroll] = useState(null);              // null: follow the end of the text
  const end = scroll == null || scroll >= path.length ? path.length : scroll;
  const live = end === path.length;
  useEffect(() => { if (scroll != null && scroll > path.length) setScroll(null); }, [scroll, path.length]);

  const steps = useSteps(model, context, path, back, end);
  const total = usePathBits(model, context, path, back, end);
  const shownPath = path.slice(Math.max(0, end - back), end);
  const grid = live ? after : null;
  const rects = useRef([]);
  const [hover, handlers] = usePointer(rects, (pick, r) => (r.k === path.length ? onPick?.(pick) : onBranch?.(r.k, pick)));

  const target = useMemo(() => steps.flatMap((s) => Array.from(s.p)), [steps]);
  const [flat, jumpFlat] = useSpring(target);
  const [shift, jumpShift] = useSpring(STILL);
  // a character typed slides every column one place left, the new one coming in from the right.
  // Anything else that moves the columns — the bar, the model writing, a deletion — puts them where
  // they belong at once, so nothing slides past or comes back in again
  const seen = useRef({ end, n: path.length });
  useLayoutEffect(() => {
    const was = seen.current;
    seen.current = { end, n: path.length };
    if (end === was.end && path.length === was.n) return;
    if (!flat || flat.length !== target.length) return;
    if (live && !writing && end === was.end + 1 && path.length === was.n + 1) {
      jumpFlat([...flat.slice(V), ...flat.slice(-V)]);    // the old columns where they were, one place on
      jumpShift([Math.min(1, shift[0] + 1)]);
    } else {
      jumpFlat(target);
      jumpShift([0]);
    }
  }, [end, path.length]);                                   // eslint-disable-line react-hooks/exhaustive-deps

  const ref = useCanvas((ctx, w, h) => {
    const n = steps.length;
    const wedge = n > 1 ? Math.min(60, w * 0.08) : 0;
    const colW = (w - wedge * (n - 1)) / n;
    const p = (j) => (flat && flat.length === n * V ? flat.slice(j * V, (j + 1) * V) : steps[j].p);
    let out = [];
    steps.forEach((s, j) => {
      const x = (j + (shift?.[0] ?? 0)) * (colW + wedge);
      const col = bands(ctx, p(j), x, 0, colW, h, { chosen: s.chosen, dim: s.chosen >= 0 ? 0.55 : 1, k: s.k });
      if (s.chosen < 0 && grid) {
        const lw = Math.min(colW * 0.32, 90);
        for (const r of col) {
          if (r.h < 3) continue;
          ctx.fillStyle = COLORS.ground; ctx.fillRect(r.x + r.w - lw, r.y, lw, Math.max(0, r.h - 0.6));
          bands(ctx, grid[r.i], r.x + r.w - lw + 1, r.y, lw - 1, Math.max(0, r.h - 0.6), { dim: 0.8 });
        }
      }
      out = out.concat(col);
      if (s.chosen >= 0 && j < n - 1) {
        const c = col.find((r) => r.i === s.chosen);
        ctx.strokeStyle = COLORS.edge; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x + colW, c.y); ctx.lineTo(x + colW + wedge, 0); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x + colW, c.y + c.h); ctx.lineTo(x + colW + wedge, h); ctx.stroke();
      }
    });
    scanlines(ctx, w, h, 0.3);
    for (const r of out) {
      if (r.h < 12 || r.w < 16) continue;
      ctx.fillStyle = r.chosen ? COLORS.ground : inkOn(r.t);
      ctx.font = `600 ${Math.min(13, r.h - 2)}px ${MONO}`;
      ctx.fillText(glyph(r.c), r.x + 5, r.y + Math.min(13, r.h - 2));
      if (r.h >= 14 && r.w > 80) { ctx.font = `600 10px ${MONO}`; ctx.fillText(pct(r.v), r.x + 22, r.y + 11); }
    }
    if (hover) frame(ctx, hover);
    rects.current = out;
  }, [steps, grid, hover, flat, shift]);

  return (
    <div className="lm-lens">
      <div className="lm-canvas lm-click" {...handlers}><canvas ref={ref} /></div>
      {path.length > back && (
        <label className="lm-scroll">
          <span className="pg-label">history</span>
          <input type="range" className="pg-range" min={back} max={path.length} step="1" value={end}
                 aria-label="Walk back through the history" onChange={(e) => setScroll(+e.target.value >= path.length ? null : +e.target.value)} />
          <b className="pg-measure">{live ? "now" : `−${path.length - end}`}</b>
        </label>
      )}
      <Readout>{hover
        ? <>P(<b>{glyph(hover.c)}</b>) = <b>{pct(hover.v)}</b> · {bits(hover.v).toFixed(2)} bits{hover.k < path.length ? " · click to branch here" : ""}</>
        : path.length
          ? <>“<b>{[...shownPath].map(glyph).join("")}</b>” · {total.toFixed(1)} bits, <b>{(total / Math.max(1, shownPath.length)).toFixed(2)}</b> a character</>
          : "each column is what came next and how likely it was · the chosen band stretches into the next"}</Readout>
    </div>
  );
}
