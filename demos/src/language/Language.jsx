import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { lmClean, lmGenerate, lmGenerateClose, lmGenerateOpen, lmSaliency } from "../engine";
import { paintTube, VARS } from "../looks/scope";
import { Interval, Keyboard } from "./lenses";
import { Space } from "./space";
import { MODELS, NAME, lit, pickStart, read, remember, useModels, warm } from "./lm";
import "../looks/looks.css";
import "../playground/playground.css";
import "./language.css";

/*
 * language: four models of FineWeb-Edu's tokens, trained offline with this engine by scripts/train_*.py
 * and scripts/train_student.py, read in the browser a character at a time. One line of text you type into, lit by how much each character moved the model's
 * prediction, with the likeliest way it goes on written ahead of the caret; a keyboard whose keys
 * grow and shrink where they are with what the model expects next, another model's keys laid over
 * it as outlines; the interval keeping the history of what was chosen; a button that lets the
 * model write on by itself; and the map of where words live.
 */

const REPO = "https://github.com/Roberto-Nsoni/Gradopsy";

export default function Language() {
  const tube = useRef(null);
  useEffect(() => {
    const paint = () => {
      const node = tube.current;
      if (!node) return;
      const size = Math.max(window.innerWidth, window.innerHeight);
      node.width = node.height = Math.min(1400, size);
      node.style.width = node.style.height = `${size}px`;
      paintTube(node.getContext("2d"), node.width);
    };
    paint();
    window.addEventListener("resize", paint);
    return () => window.removeEventListener("resize", paint);
  }, []);

  return (
    <div className="lm" style={VARS}>
      <canvas ref={tube} className="pg-tube" aria-hidden="true" />
      <Page />
    </div>
  );
}

// ---------- the state ----------

/**
 * The text, and where its path starts. Whatever is appended — typed at the end, a key pressed on
 * the drawn keyboard, a band picked in the interval, a character the model wrote — extends the
 * path the interval draws; any other edit starts a new one from there.
 */
function useText() {
  const [initial] = useState(pickStart);
  const [text, setText] = useState(initial);
  const [base, setBase] = useState(initial);
  const [flash, setFlash] = useState(null);
  const ref = useRef(text);
  ref.current = text;
  const grew = useRef(false);
  const set = (next) => {
    grew.current = next.startsWith(ref.current) && next.length > ref.current.length;
    setText(next);
    setBase((b) => (next.startsWith(b) ? b : next));
    setFlash(next.length > ref.current.length ? next[next.length - 1] : null);
  };
  return {
    text, base, flash, ref, grew,
    edit: (v) => set(lmClean(v)),
    append: (s) => set(ref.current + s),
    branch: (k, ch) => set(base + (ref.current.slice(base.length, base.length + k)) + ch),
  };
}

/**
 * The text the panels are drawn from, and its reading. A moment after the typing stops, each piece
 * of work runs as a task of its own: first the numbers the keyboard and the interval need (the
 * missing columns read together), then the look-ahead and the suggestion. Python holds the page
 * while it works, so a keystroke waits behind one of them at most, never behind all of them in a
 * row. While the model writes, every character it writes already carries its next distribution.
 */
function useShown(model, outline, t, writing) {
  const [shown, setShown] = useState(null);
  const [reading, setReading] = useState(null);
  const text = t.text;
  useEffect(() => {
    if (!model) return;
    let timer = 0;
    const ready = () => {
      const base = text.startsWith(t.base) ? t.base : text;
      warm(model, text, Math.min(text.length - base.length, COLUMNS - 1));
      if (outline) warm(outline, text, 0);
      setShown({ model, text });
      if (!writing) timer = setTimeout(() => setReading({ model, text, r: read(model, text) }), slow(model) ? 150 : 30);
    };
    timer = setTimeout(ready, writing ? 0 : slow(model) ? 300 : 140);
    return () => clearTimeout(timer);
  }, [model, outline, text, writing]);                    // eslint-disable-line react-hooks/exhaustive-deps
  const now = shown && shown.model === model ? shown.text : null;
  const r = !writing && reading && reading.model === model && reading.text === now ? reading.r : null;
  return [now, r];
}

const COLUMNS = 4;

// a transformer costs several times what the others do, so it waits for a longer pause: at an
// ordinary typing speed the gaps between keys are longer than 140 ms, and it would start on every one
const slow = (model) => MODELS.find((m) => m.id === model)?.arch === "transformer";

/**
 * The model writing on by itself, sampled at the chosen temperature. A model that reads tokens
 * writes a token a step, and it is shown a character at a time like everything else, each one
 * arriving with the distribution after it, so the keyboard and the interval never wait on a reading.
 */
function useWriter(model, t, temperature) {
  const [on, setOn] = useState(false);
  const temp = useRef(temperature);
  temp.current = temperature;
  useEffect(() => {
    if (!on || !model) return;
    const key = `writer-${model}`;
    lmGenerateOpen(key, model, Math.floor(Math.random() * 1e9));
    let alive = true, timer = 0, queue = [];
    const step = () => {
      if (!alive) return;
      const started = performance.now();
      if (!queue.length) {
        const text = t.ref.current;
        const out = lmGenerate(key, text, 1, temp.current);
        const next = [...out.along.map((p) => p.slice()), out.next.slice()];
        queue = [...out.chars].map((c, j) => ({ c, p: next[j] }));
      }
      const { c, p } = queue.shift();
      remember(model, t.ref.current + c, p);
      t.append(c);
      timer = setTimeout(step, Math.max(0, 90 - (performance.now() - started)));
    };
    timer = setTimeout(step, 0);
    return () => { alive = false; clearTimeout(timer); lmGenerateClose(key); };
  }, [on, model]);                                           // eslint-disable-line react-hooks/exhaustive-deps
  return [on, setOn];
}

/** How much each character the model reads moved its prediction, a moment after the text settles. */
function useSaliency(model, settled, writing) {
  const [sal, setSal] = useState(null);
  useEffect(() => {
    if (!model || writing) return;
    let alive = true;
    if (settled == null) return;
    const timer = setTimeout(() => { if (alive) setSal({ model, text: settled, w: lmSaliency(model, settled) }); }, slow(model) ? 1200 : 400);
    return () => { alive = false; clearTimeout(timer); };
  }, [model, settled, writing]);
  return sal && sal.model === model ? sal : null;
}

// ---------- the pieces ----------

/** The architectures, in the masthead like recognize's networks, each with what it measured. */
function ModelChips({ models, model, setModel }) {
  return (
    <div className="lm-models" role="group" aria-label="Model">
      {MODELS.map((m) => (
        <button type="button" key={m.id} className={"pg-chip" + (model === m.id ? " is-on" : "")} aria-pressed={model === m.id}
                disabled={!models.ready[m.id]} title={models.ready[m.id] === false ? "still training" : undefined} onClick={() => setModel(m.id)}>
          <span>{m.name}</span>
          <b className="pg-measure">{models.results?.[m.id] ? models.results[m.id].bits_per_char.toFixed(2) : ""}</b>
        </button>
      ))}
    </div>
  );
}

/** The head of the line: the button that lets one write on. */
function LineHead({ children }) {
  return (
    <div className="pg-tabs lm-tabs">
      <span className="pg-tabs-end">{children}</span>
    </div>
  );
}

function Writer({ model, writing, setWriting, temperature, setTemperature }) {
  return (
    <div className="lm-writer">
      <button type="button" className="pg-act" disabled={!model} onClick={() => setWriting(!writing)}>{writing ? "stop" : "write on"}</button>
      <label className="lm-temp">
        <span className="pg-label">temperature</span>
        <input type="range" className="pg-range" min="0.2" max="2" step="0.05" value={temperature} onChange={(e) => setTemperature(+e.target.value)} />
        <b className="pg-measure">{temperature.toFixed(2)}</b>
      </label>
    </div>
  );
}

/**
 * The line: one text, typed straight into. Under the transparent field the same text is drawn,
 * every character the model reads as bright as it moved the prediction, everything before that
 * unlit; and after the caret, faintly, the likeliest way it goes on. Tab takes that suggestion.
 */
const Line = ({ model, t, settled, ahead, sal, inputRef }) => {
  const mirror = useRef(null);
  const fresh = sal && sal.text === t.text;
  const reads = fresh ? sal.w.length : MODELS.find((m) => m.id === model)?.sees ?? 0;
  const text = t.text;
  const lightFrom = Math.max(0, text.length - reads);
  const before = text.slice(0, lightFrom);
  const lit_ = text.slice(lightFrom);
  const ghost = ahead && settled === text ? ahead : "";

  // text appended from outside the field (a key on the drawn keyboard, a band, the model writing)
  // puts the caret at the end and brings the end into view; the drawing scrolls with the field
  useLayoutEffect(() => {
    const field = inputRef.current;
    if (!field) return;
    if (t.grew.current && document.activeElement !== field || t.grew.current && field.selectionStart >= text.length - 20) {
      field.selectionStart = field.selectionEnd = text.length;
      field.scrollTop = field.scrollHeight;
    }
    t.grew.current = false;
    if (mirror.current) mirror.current.scrollTop = field.scrollTop;
  });

  return (
    <div className="lm-write">
      <div className="lm-mirror" ref={mirror} aria-hidden="true">
        <span className="lm-unread">{before}</span>
        {[...lit_].map((ch, j) => {
          const k = lit_.length - 1 - j;                          // how far from the end
          const w = fresh ? sal.w[sal.w.length - 1 - k] : null;
          const style = w == null ? (fresh ? { color: lit(0.24) } : undefined) : { color: lit(0.22 + 0.78 * Math.sqrt(w)) };
          return <span key={j} className="lm-read" style={style}>{ch}</span>;
        })}
        <span className="lm-ghost">{ghost.replace(/\n/g, "⏎")}</span>
        {"​"}
      </div>
      <textarea ref={inputRef} className="lm-type" value={text} spellCheck={false} autoComplete="off" autoCapitalize="off"
                aria-label="The text the model reads" rows={1}
                onChange={(e) => t.edit(e.target.value)}
                onScroll={(e) => { if (mirror.current) mirror.current.scrollTop = e.target.scrollTop; }}
                onKeyDown={(e) => {
                  if (e.key === "Tab" && ghost) { e.preventDefault(); t.append(ghost); }
                }} />
    </div>
  );
};

// ---------- the page ----------

function Page() {
  const models = useModels();
  const t = useText();
  // the transformer once it is in, and until then the last one that is
  const [choice, setModel] = useState(null);
  const ready = MODELS.filter((m) => models.ready[m.id]);
  const model = (ready.find((m) => m.id === (choice ?? MODELS[MODELS.length - 1].id)) ?? ready[ready.length - 1])?.id ?? null;
  const [temperature, setTemperature] = useState(0.7);
  const [writing, setWriting] = useWriter(model, t, temperature);
  const [ghost, setGhost] = useState(null);
  const outline = ghost !== model && models.ready[ghost] ? ghost : null;
  const [settled, r] = useShown(model, outline, t, writing);
  const sal = useSaliency(model, settled, writing);
  const input = useRef(null);

  // the field keeps the focus, so typing always goes into the text
  useEffect(() => {
    const el = input.current;
    el?.focus();
    el?.setSelectionRange(el.value.length, el.value.length);
  }, [model]);
  const pick = (s) => { t.append(s); input.current?.focus(); };
  const branch = (k, ch) => { t.branch(k, ch); input.current?.focus(); };

  const base = settled == null ? "" : settled.startsWith(t.base) ? t.base : settled;
  const path = settled == null ? "" : settled.slice(base.length);
  const show = model && settled != null;
  const reads = MODELS.find((m) => m.id === model);

  const writer = <Writer model={model} writing={writing} setWriting={setWriting} temperature={temperature} setTemperature={setTemperature} />;
  const outlines = (
    <div className="lm-chips lm-outlines" role="group" aria-label="Outline another model">
      <span className="pg-label">outline</span>
      {[null, ...MODELS.map((m) => m.id)].filter((id) => id !== model).map((id) => (
        <button type="button" key={id ?? "none"} className={"pg-chip" + (outline === id ? " is-on" : "")} aria-pressed={outline === id}
                disabled={id && !models.ready[id]} onClick={() => setGhost(id)}>{id ? NAME[id] : "none"}</button>
      ))}
    </div>
  );
  const line = (
    <div className="lm-panel lm-line">
      <LineHead>{writer}</LineHead>
      {model && <Line model={model} t={t} settled={settled} ahead={r?.ahead} sal={sal} inputRef={input} />}
      <p className="lm-line-note">
        {reads ? <>{reads.name} reads {reads.reads}, each as bright as it moved the prediction</> : " "}
      </p>
    </div>
  );
  const keyboard = <div className="lm-panel lm-pane lm-area-keys">{outlines}{show && <Keyboard model={model} context={settled} onPick={pick} ghost={outline} flash={t.flash} />}</div>;
  const history = <div className="lm-panel lm-history lm-area-history">{show && <Interval model={model} context={base} path={path} onPick={pick} onBranch={branch} columns={COLUMNS} after={r?.after ?? null} writing={writing} />}</div>;
  const words = <div className="lm-panel lm-area-words" aria-label="Where words live">{show && <Space model={model} text={settled} onPick={pick} compact writing={writing} />}</div>;

  return (
    <>
      <header className="pg-head lm-head">
        <a className="look-mark" href="/">Gradopsy</a>
        <h1 className="pg-visually-hidden">Gradopsy language</h1>
        <nav className="pg-nav" aria-label="Demos">
          <a href="/playground">playground</a>
          <a href="/recognize">recognize</a>
          <a href="/language" aria-current="page">language</a>
        </nav>
        <ModelChips models={models} model={model} setModel={setModel} />
        <nav className="look-source pg-source"><a href={REPO} target="_blank" rel="noreferrer">source</a></nav>
      </header>
      <main className="lm-fit lm-layout-grid">
        {line}
        {keyboard}{history}{words}
      </main>
    </>
  );
}

