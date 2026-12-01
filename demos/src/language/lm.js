/*
 * language: what every lens shares. Loading the four models, asking them for next-character
 * distributions (cached, and in slices when there are many, so the tab never stops answering),
 * and the few drawing helpers that keep every lens in the same phosphor.
 */
import { useCallback, useEffect, useRef, useState } from "react";

import { lmLoad, lmProbs, lmProbsAlong, lmRead } from "../engine";

export const BASE = import.meta.env.BASE_URL + "language/";

// The models' alphabet, in their own order (gradopsy.data.ALPHABET): the page only draws it
export const ALPHABET = "\n abcdefghijklmnopqrstuvwxyz0123456789.,'";
export const V = ALPHABET.length;

// What the models read: FineWeb-Edu, in the tokens of a byte-pair encoding learned on it
export const CORPUS = { suffix: "-fineweb-tokens", bpe: "bpe-fineweb.json" };

const ARCHS = [
  { arch: "bigram", name: "Bigram", reads: "the last token" },
  { arch: "mlp", name: "MLP", reads: "the last 64 tokens, side by side" },
  { arch: "rnn", name: "RNN", reads: "the last 52 tokens, folded into one state" },
  { arch: "transformer", name: "Transformer", reads: "the last 52 tokens, attending" },
];

export const MODELS = ARCHS.map((a) => ({ ...a, id: a.arch + CORPUS.suffix, sees: a.arch === "bigram" ? 1 : 64 }));
export const NAME = Object.fromEntries(MODELS.map((m) => [m.id, m.name]));

/** How a character is written on the screen: the two invisible ones get a symbol. */
export const glyph = (c) => (c === "\n" ? "⏎" : c === " " ? "␣" : c);

// where the line starts: openings whose next words the models do know, one picked each visit
export const STARTS = [
  "photosynthesis is the process by which ",
  "the human body is made up of ",
  "in this lesson, students will ",
  "climate change is caused by ",
  "the first world war began in ",
  "water is important because ",
  "the most common symptoms of ",
]
export const pickStart = () => STARTS[Math.floor(Math.random() * STARTS.length)];

// ---------- loading ----------

const loaded = {};
let loading = null;
let results = null;

async function fetchOk(path) {
  const res = await fetch(BASE + path);
  // a missing file comes back as the site's own page from a static host, not as a 404
  if (!res.ok || (res.headers.get("content-type") || "").includes("text/html")) throw new Error(`${path} is not there`);
  return res;
}

function loadAll(onChange) {
  if (loading) return loading;
  loading = (async () => {
    try { results = await (await fetchOk("results.json")).json(); } catch { results = null; }
    onChange();
    for (const m of MODELS) {
      try {
        // a transformer's size travels beside its weights; every model brings the tokeniser
        const weights = new Uint8Array(await (await fetchOk(`${m.id}.npz`)).arrayBuffer());
        const heads = m.arch === "transformer" ? (await (await fetchOk(`${m.id}-size.json`)).json()).heads : undefined;
        const bpe = await (await fetchOk(CORPUS.bpe)).text();
        lmLoad(m.id, weights, heads, bpe);
        loaded[m.id] = true;
      } catch (e) {
        loaded[m.id] = false;
        console.warn(`language: the ${m.id} could not be loaded`, e);
      }
      onChange();
    }
  })();
  return loading;
}

/** The four models, loaded once for the whole session: { ready: {id: bool}, results, done }. */
export function useModels() {
  const [, tick] = useState(0);
  const [done, setDone] = useState(false);
  useEffect(() => {
    let alive = true;
    loadAll(() => alive && tick((n) => n + 1)).then(() => alive && setDone(true));
    return () => { alive = false; };
  }, []);
  return { ready: { ...loaded }, results, done };
}

// ---------- the one question ----------

const cache = new Map();
const keyOf = (model, ctx) => model + "\u0000" + ctx;

function keep(key, p) {
  if (cache.size > 6000) cache.delete(cache.keys().next().value);
  cache.set(key, p);
}

/** P(next | context), now. One forward pass, or none if it was asked before. */
export function probs(model, context) {
  const key = keyOf(model, context);
  let p = cache.get(key);
  if (!p) { p = lmProbs(model, [context])[0].slice(); keep(key, p); }
  return p;
}

/** The last n+1 prefixes of text made known, the missing ones read together from one reading. */
export function warm(model, text, n) {
  for (let j = n; j >= 0; j--) {
    if (cache.has(keyOf(model, text.slice(0, text.length - j)))) continue;
    lmProbsAlong(model, text, j).forEach((p, i) => keep(keyOf(model, text.slice(0, text.length - j + i)), p.slice()));
    return;
  }
}

export const known = (model, context) => cache.get(keyOf(model, context)) ?? null;

export const remember = (model, context, p) => keep(keyOf(model, context), p);

const reads = new Map();

/**
 * One reading of the context (lm_read): the next distribution, the step after every character and
 * the likeliest continuation, kept so that each context is read once. The next distributions it
 * finds are remembered for `probs` too.
 */
export function read(model, context) {
  const key = keyOf(model, context);
  let r = reads.get(key);
  if (!r) {
    r = lmRead(model, context);
    if (reads.size > 400) reads.delete(reads.keys().next().value);
    reads.set(key, r);
    remember(model, context, r.p.slice());
    // a step a token model did not take (its band too thin) comes back empty: never kept
    r.after.forEach((p, i) => {
      if (!cache.has(keyOf(model, context + ALPHABET[i])) && p.reduce((a, b) => a + b, 0) > 0.5) remember(model, context + ALPHABET[i], p.slice());
    });
  }
  return r;
}

// ---------- drawing ----------

const GROUND = [6, 13, 9], INK = [148, 255, 201], ACCENT = [201, 255, 74];
const mix = (a, b, t) => `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * Math.max(0, Math.min(1, t)))).join(",")})`;

/** The phosphor at a power: 0 is the unlit tube, 1 the lettering. */
export const lit = (t) => mix(GROUND, INK, t);
export const strike = (t = 1) => mix(GROUND, ACCENT, t);
export const COLORS = { ground: "#060d09", ink: "#94ffc9", accent: "#c9ff4a", prose: "#a9c9bb", hairline: "rgba(148, 255, 201, 0.28)", edge: "rgba(148, 255, 201, 0.6)", graticule: "rgba(148, 255, 201, 0.13)" };
export const MONO = "'Martian Mono', ui-monospace, Menlo, monospace";
export const FACE = "Archivo, 'Helvetica Neue', Arial, sans-serif";

/** The scanlines, carved back into a lit raster the way the tube carves them into its own. */
export function scanlines(ctx, w, h, power = 0.5) {
  ctx.fillStyle = `rgba(6, 13, 9, ${power})`;
  for (let y = 0; y < h; y += 3) ctx.fillRect(0, y + 1.6, w, 1.4);
}

/**
 * A canvas the size of its box, in whole device pixels, redrawn when the box or `deps` change.
 * The box is the parent element; the canvas fills it absolutely so it can never push it wider.
 */
const still = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/**
 * Numbers that move to their next values on a spring, the way the cover's observations do: each
 * keeps its velocity when the target changes, so a fast run of keystrokes reads as one movement,
 * and the spring is only just under-damped: a key that grows passes its size by a hair and settles. `jump`
 * puts the numbers somewhere at once and lets the spring take them from there.
 */
export function useSpring(target, stiffness = 190, damping = 23) {
  const [shown, setShown] = useState(target);
  const st = useRef({ x: target, v: null });
  const [kick, setKick] = useState(0);
  useEffect(() => {
    const s = st.current;
    if (!target || !s.x || s.x.length !== target.length || still()) { s.x = target; s.v = null; setShown(target); return; }
    if (!s.v || s.v.length !== target.length) s.v = new Float64Array(target.length);
    let raf = 0, last = performance.now();
    const tick = (now) => {
      const dt = Math.min(1 / 30, (now - last) / 1000);
      last = now;
      const x = Array.from(s.x);
      let moving = false;
      for (let i = 0; i < x.length; i++) {
        s.v[i] += (stiffness * (target[i] - x[i]) - damping * s.v[i]) * dt;
        x[i] += s.v[i] * dt;
        if (Math.abs(target[i] - x[i]) > 1e-4 || Math.abs(s.v[i]) > 1e-3) moving = true;
      }
      if (!moving) s.v.fill(0);
      s.x = moving ? x : target;
      setShown(s.x);
      if (moving) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, kick, stiffness, damping]);
  const jump = useCallback((x) => { st.current.x = x; setKick((k) => k + 1); }, []);
  return [shown, jump];
}

export function useCanvas(draw, deps) {
  const ref = useRef(null);
  const [size, setSize] = useState([0, 0]);
  const [fonts, setFonts] = useState(0);
  useEffect(() => {
    const box = ref.current?.parentElement;
    if (!box) return;
    const ro = new ResizeObserver(([e]) => setSize([Math.floor(e.contentRect.width), Math.floor(e.contentRect.height)]));
    ro.observe(box);
    document.fonts?.ready.then(() => setFonts(1));
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    const c = ref.current;
    const [w, h] = size;
    if (!c || !w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
    c.style.width = `${w}px`; c.style.height = `${h}px`;
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    draw(ctx, w, h);
  }, [size, fonts, ...deps]);                     // eslint-disable-line react-hooks/exhaustive-deps
  return ref;
}

export const bits = (p) => -Math.log2(Math.max(p, 1e-12));
export const pct = (p) => (p >= 0.995 ? "100%" : p >= 0.1 ? `${(p * 100).toFixed(0)}%` : p >= 0.01 ? `${(p * 100).toFixed(1)}%` : `${(p * 100).toFixed(2)}%`);
