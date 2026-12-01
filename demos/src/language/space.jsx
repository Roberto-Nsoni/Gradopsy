/*
 * Where words live. A character model has no word embedding, and still, after reading a word, it
 * holds a vector that the next prediction is made from. The 2,000 commonest words, read that way
 * and laid on the two axes that spread them most (PCA, scripts/embed_words.py), are the map; the
 * word being typed is read the same way, live, and lands on it among its nearest neighbours.
 */
import { useEffect, useMemo, useRef, useState } from "react";

import { lmWord, lmWordsLoad } from "../engine";
import { BASE, COLORS, MONO, lit, useCanvas } from "./lm";

const loaded = {};
let words = null;

async function loadWords(model) {
  if (loaded[model]) return loaded[model];
  const get = async (path) => {
    const res = await fetch(BASE + path);
    if (!res.ok || (res.headers.get("content-type") || "").includes("text/html")) throw new Error(`${path} is not there`);
    return res;
  };
  words = words ?? (await (await get("words.json")).json());
  const data = new Uint8Array(await (await get(`words-${model}.npz`)).arrayBuffer());
  const out = lmWordsLoad(model, data, words);
  loaded[model] = { coords: out.coords, share: out.share };
  return loaded[model];
}

/** Each axis scaled so most points fill the box; the few beyond are held at its edge. */
function scaler(xy, n) {
  const reach = [0, 1].map((a) => {
    const v = Array.from({ length: n }, (_, i) => Math.abs(xy[2 * i + a])).sort((p, q) => p - q);
    return v[Math.floor(0.96 * (n - 1))] || 1;
  });
  return (x, a) => Math.max(-1, Math.min(1, (0.92 * x) / reach[a]));
}

/** The word under the caret: what comes after the last space, or the one before it. */
const lastWord = (text) => text.trimEnd().split(/[\s]+/).pop()?.replace(/^[.,']+|[.,']+$/g, "") ?? "";

export function Space({ model, text, onPick, compact = false, writing = false }) {
  const [data, setData] = useState(null);
  const [failed, setFailed] = useState(false);
  const hasWords = !model.startsWith("bigram");

  useEffect(() => {
    setData(null); setFailed(false);
    if (!hasWords) return;
    let alive = true;
    loadWords(model).then((d) => alive && setData(d)).catch(() => alive && setFailed(true));
    return () => { alive = false; };
  }, [model, hasWords]);

  // while the model writes, only a word it has finished: every half-written one would be another reading
  const word = lastWord(writing ? text.replace(/[^\s.,]+$/, "") : text);
  const hit = useMemo(() => (data && word ? lmWord(model, word) : null), [data, model, word]);

  return (
    <div className="lm-space">
      <p className="lm-readout">
        {!hasWords ? "the bigram holds nothing but the last character, so it has no words to map · choose another model"
          : failed ? "the word map for this model has not been computed yet"
            : data ? <>the {words.length.toLocaleString("en")} commonest words as the model holds them after reading each one · two axes keep {(data.share * 100).toFixed(0)}% of the spread · the word you are typing lands among them</>
              : "loading the words"}
      </p>
      {data && (
        <div className={"lm-space-body" + (compact ? " is-compact" : "")}>
          <WordMap data={data} hit={hit} word={word} onPick={onPick} />
          <Neighbours hit={hit} word={word} onPick={onPick} />
        </div>
      )}
    </div>
  );
}

function WordMap({ data, hit, word, onPick }) {
  const n = words.length;
  const scale = useMemo(() => scaler(data.coords, n), [data, n]);
  const rects = useRef([]);
  const [hover, setHover] = useState(null);

  const ref = useCanvas((ctx, w, h) => {
    const side = Math.min(w, h) - 24;
    const cx = w / 2, cy = h / 2;
    const at = (x, y) => [cx + scale(x, 0) * side * 0.5, cy - scale(y, 1) * side * 0.5];
    ctx.strokeStyle = COLORS.graticule; ctx.lineWidth = 1;
    for (let k = 1; k < 10; k++) {
      const v = cx - side / 2 + (k / 10) * side, u = cy - side / 2 + (k / 10) * side;
      ctx.beginPath(); ctx.moveTo(v, cy - side / 2); ctx.lineTo(v, cy + side / 2); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cx - side / 2, u); ctx.lineTo(cx + side / 2, u); ctx.stroke();
    }
    const pts = [];
    ctx.fillStyle = lit(0.32);
    for (let i = 0; i < n; i++) {
      const [x, y] = at(data.coords[2 * i], data.coords[2 * i + 1]);
      ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
      pts.push({ x: x - 5, y: y - 5, w: 10, h: 10, i, px: x, py: y });
    }
    ctx.font = `600 12px ${MONO}`;
    const label = (i, colour) => {
      const [x, y] = at(data.coords[2 * i], data.coords[2 * i + 1]);
      ctx.fillStyle = colour; ctx.fillRect(x - 2.5, y - 2.5, 5, 5);
      ctx.fillText(words[i], x + 6, y + 4);
    };
    if (hit) {
      const [hx, hy] = at(hit.x, hit.y);
      ctx.strokeStyle = COLORS.hairline;
      for (const i of hit.near) {
        const [x, y] = at(data.coords[2 * i], data.coords[2 * i + 1]);
        ctx.beginPath(); ctx.moveTo(hx, hy); ctx.lineTo(x, y); ctx.stroke();
      }
      hit.near.forEach((i) => label(i, COLORS.ink));
      ctx.fillStyle = COLORS.accent; ctx.fillRect(hx - 5, hy - 5, 10, 10);
      ctx.font = `700 15px ${MONO}`; ctx.fillText(word, hx + 9, hy - 8);
    }
    if (hover) { ctx.font = `600 12px ${MONO}`; label(hover.i, COLORS.accent); }
    rects.current = pts;
  }, [data, hit, hover, word, scale]);

  const find = (e) => {
    const b = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - b.left, y = e.clientY - b.top;
    let best = null, d = 100;
    for (const r of rects.current) { const dd = (r.px - x) ** 2 + (r.py - y) ** 2; if (dd < d) { d = dd; best = r; } }
    return best;
  };

  return (
    <div className="lm-canvas lm-click lm-space-map" onMouseMove={(e) => setHover(find(e))} onMouseLeave={() => setHover(null)}
         onClick={(e) => { const r = find(e); if (r) onPick?.(words[r.i] + " "); }}>
      <canvas ref={ref} />
    </div>
  );
}

function Neighbours({ hit, word, onPick }) {
  return (
    <div className="lm-near">
      <span className="pg-label">nearest to <b className="lm-near-word">{word || "…"}</b></span>
      <ol>
        {(hit?.near ?? []).map((i, k) => (
          <li key={i}>
            <button type="button" onClick={() => onPick?.(words[i] + " ")}>
              <span>{words[i]}</span>
              <span className="lm-near-bar"><i style={{ width: `${Math.max(0, hit.sim[k]) * 100}%` }} /></span>
              <b className="pg-measure">{hit.sim[k].toFixed(2)}</b>
            </button>
          </li>
        ))}
      </ol>
      <p className="lm-readout">cosine between what the model holds after each word · click a word to write it</p>
    </div>
  );
}
