import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.mjs';
import * as tiger from './tiger.js';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const MAX_DISPLAY_ROWS = 1000;

const $ = (id) => document.getElementById(id);
const form = $('run-form');
let session = null;

async function loadModel() {
  const providers = [];
  if (navigator.gpu && (await navigator.gpu.requestAdapter().catch(() => null))) providers.push('webgpu');
  providers.push('wasm');
  for (const ep of providers) {
    try {
      session = await ort.InferenceSession.create('model/tiger.onnx', { executionProviders: [ep] });
      $('backend').textContent = ep === 'webgpu' ? 'WebGPU' : 'WebAssembly (CPU)';
      return;
    } catch (err) {
      console.warn(`could not start ${ep} backend`, err);
    }
  }
  throw new Error('could not load the TIGER model in this browser');
}

function setProgress(text, fraction) {
  $('progress').hidden = false;
  $('progress-text').textContent = text;
  $('progress-bar').value = fraction;
}

function syncControls() {
  const mode = form.mode.value;
  form.check_off_targets.disabled = mode !== 'top_guides';
  if (mode !== 'top_guides') form.check_off_targets.checked = false;
  const manual = form.entry_method.value === 'manual';
  $('manual-entry').hidden = !manual;
  $('fasta-entry').hidden = manual;
}

async function readTranscripts() {
  if (form.entry_method.value === 'manual') {
    return [{ id: 'ManualEntry', seq: form.manual_entry.value.replace(/\s/g, '') }];
  }
  const file = form.fasta_entry.files[0];
  return file ? tiger.parseFasta(await file.text()) : [];
}

function scanOffTargets(sites) {
  return fetch('reference/manifest.json').then((r) => r.json()).then((manifest) => {
    const scanned = new Array(manifest.chunks.length).fill(0);
    return Promise.all(manifest.chunks.map((chunk, c) => new Promise((resolve, reject) => {
      const worker = new Worker('offtarget-worker.js');
      worker.onmessage = ({ data }) => {
        if (data.type === 'progress') {
          scanned[c] = data.basesScanned;
          const fraction = scanned.reduce((a, b) => a + b, 0) / manifest.num_bases;
          setProgress(`Scanning ${manifest.num_transcripts.toLocaleString()} GENCODE transcripts for off-targets: ${(100 * fraction).toFixed(1)}%`, fraction);
        } else if (data.type === 'done') {
          worker.terminate();
          resolve(data.hits);
        } else {
          worker.terminate();
          reject(new Error(data.message));
        }
      };
      worker.postMessage({ url: new URL('reference/' + chunk.file, location.href).href, sites });
    }))).then((hits) => hits.flat());
  });
}

async function run(transcripts, mode, checkOffTargets) {
  const results = {};
  const t0 = performance.now();

  let onTarget = tiger.enumerateGuides(transcripts);
  await tiger.scoreRows(session, ort, onTarget, (done, n) => setProgress(`Evaluating on-target guides: ${done.toLocaleString()} / ${n.toLocaleString()}`, done / n));

  if (mode !== 'all') onTarget = tiger.topGuidesPerTranscript(onTarget);
  results.on_target = tiger.toTable(onTarget, tiger.ON_TARGET_COLUMNS);

  if (mode === 'titration') {
    const titration = tiger.titrationCandidates(onTarget);
    await tiger.scoreRows(session, ort, titration, (done, n) => setProgress(`Evaluating titration candidates: ${done.toLocaleString()} / ${n.toLocaleString()}`, done / n));
    results.titration = tiger.toTable(titration, tiger.TITRATION_COLUMNS);
  }

  if (checkOffTargets && mode === 'top_guides') {
    const sites = onTarget.map((r) => r.target.slice(tiger.CONTEXT_5P, tiger.TARGET_LEN - tiger.CONTEXT_3P));
    const offTarget = tiger.offTargetRows(onTarget, await scanOffTargets(sites));
    await tiger.scoreRows(session, ort, offTarget, (done, n) => setProgress(`Evaluating off-targets: ${done.toLocaleString()} / ${n.toLocaleString()}`, done / n));
    offTarget.sort((a, b) => b.score - a.score);
    results.off_target = tiger.toTable(offTarget, tiger.OFF_TARGET_COLUMNS);
  }

  results.seconds = (performance.now() - t0) / 1000;
  return results;
}

function renderTable(title, table, file) {
  const section = document.createElement('section');
  section.className = 'result';
  const h = document.createElement('h3');
  h.textContent = `${title} (${table.rows.length.toLocaleString()} rows)`;
  const download = document.createElement('a');
  download.className = 'button';
  download.textContent = 'Download CSV';
  download.download = file;
  download.href = URL.createObjectURL(new Blob([tiger.toCsv(table)], { type: 'text/csv' }));
  section.append(h, download);

  if (table.rows.length === 0) {
    const p = document.createElement('p');
    p.textContent = 'We did not find any off-target effects!';
    section.append(p);
    return section;
  }
  const wrap = document.createElement('div');
  wrap.className = 'table-wrap';
  const t = document.createElement('table');
  const thead = t.createTHead().insertRow();
  for (const c of table.columns) thead.append(Object.assign(document.createElement('th'), { textContent: c }));
  const tbody = t.createTBody();
  for (const row of table.rows.slice(0, MAX_DISPLAY_ROWS)) {
    const tr = tbody.insertRow();
    row.forEach((v, j) => {
      const td = tr.insertCell();
      td.textContent = typeof v === 'number' && table.columns[j] === tiger.SCORE_COL ? v.toFixed(4) : v;
    });
  }
  wrap.append(t);
  section.append(wrap);
  if (table.rows.length > MAX_DISPLAY_ROWS) {
    section.append(Object.assign(document.createElement('p'), { className: 'note', textContent: `Showing the first ${MAX_DISPLAY_ROWS.toLocaleString()} rows; download the CSV for all of them.` }));
  }
  return section;
}

form.addEventListener('change', syncControls);
form.addEventListener('submit', async (event) => {
  event.preventDefault();
  $('error').hidden = true;
  $('results').replaceChildren();
  const button = $('run');
  button.disabled = true;
  try {
    const transcripts = await readTranscripts();
    const error = tiger.validateTranscripts(transcripts);
    if (error) throw new Error(error);
    if (!session) setProgress('Loading model…', 0);
    await modelReady;
    const results = await run(transcripts, form.mode.value, form.check_off_targets.checked);
    window.tigerResults = results;
    $('results').append(renderTable('On-target predictions', results.on_target, 'on_target.csv'));
    if (results.titration) $('results').append(renderTable('Titration predictions', results.titration, 'titration.csv'));
    if (results.off_target) $('results').append(renderTable('Off-target predictions', results.off_target, 'off_target.csv'));
    setProgress(`Done in ${results.seconds.toFixed(1)} s.`, 1);
  } catch (err) {
    console.error(err);
    $('progress').hidden = true;
    $('error').textContent = err.message;
    $('error').hidden = false;
  } finally {
    button.disabled = false;
  }
});

syncControls();
const modelReady = loadModel();
modelReady.catch((err) => { $('backend').textContent = err.message; });
