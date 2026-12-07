// Browser port of hugging_face/tiger.py: sequence encoding, scoring, run modes, output tables.

// column names
export const ID_COL = 'Transcript ID';
export const TARGET_COL = 'Target Sequence';
export const GUIDE_COL = 'Guide Sequence';
export const MM_COL = 'Number of Mismatches';
export const SCORE_COL = 'Guide Score';

// model hyper-parameters
export const GUIDE_LEN = 23;
export const CONTEXT_5P = 3;
export const CONTEXT_3P = 0;
export const TARGET_LEN = CONTEXT_5P + GUIDE_LEN + CONTEXT_3P;
const INPUT_DIM = 4 * TARGET_LEN + 4 * (CONTEXT_5P + GUIDE_LEN + CONTEXT_3P);

// application configuration
export const BATCH_SIZE_COMPUTE = 2048;
export const NUM_TOP_GUIDES = 10;
export const NUM_MISMATCHES = 3;
export const RUN_MODES = {
  all: 'All on-target guides per transcript',
  top_guides: `Top ${NUM_TOP_GUIDES} guides per transcript`,
  titration: `Top ${NUM_TOP_GUIDES} guides per transcript & their titration candidates`,
};

// calibration_params.pkl (slope per number of mismatches) and scoring_params.pkl (sigmoid map)
const CALIBRATION_SLOPE = [1.0181610584259033, 0.9952037334442139, 1.001611590385437, 1.0067437887191772];
const SCORING = { a: -9.499261558421303, b: 5.692586365383111 };

const NUCLEOTIDE_TOKENS = { A: 0, C: 1, G: 2, T: 3 };
const COMPLEMENT = { A: 'T', C: 'G', G: 'C', T: 'A', N: 'N' };

export const complement = (seq) => Array.from(seq, (nt) => COMPLEMENT[nt]).join('');
const reverse = (seq) => Array.from(seq).reverse().join('');

export function parseFasta(text) {
  const transcripts = [];
  for (const record of text.split(/^>/m).slice(1)) {
    const [header, ...lines] = record.split(/\r?\n/);
    const id = header.trim().split(/\s+/)[0].split('|')[0];
    transcripts.push({ id, seq: lines.join('').replace(/\s/g, '') });
  }
  return transcripts;
}

// upper case, RNA -> DNA, and the same checks as app.py; returns an error message or null
export function validateTranscripts(transcripts) {
  for (const t of transcripts) t.seq = t.seq.toUpperCase().replace(/U/g, 'T');
  if (transcripts.length === 0) return 'No transcripts provided';
  if (new Set(transcripts.map((t) => t.id)).size !== transcripts.length) return "Duplicate transcript ID's detected in fasta file";
  if (!transcripts.every((t) => /^[ACGTN]*$/.test(t.seq))) return 'Transcript(s) must only contain upper or lower case A, C, G, and Ts or Us';
  if (transcripts.some((t) => t.seq.length < TARGET_LEN)) return `Transcript(s) must be at least ${TARGET_LEN} bases.`;
  return null;
}

// one-hot encode into x at offset; N (or anything else) encodes to all zeros
function oneHot(x, offset, seq) {
  for (let i = 0; i < seq.length; i++) {
    const t = NUCLEOTIDE_TOKENS[seq[i]];
    if (t !== undefined) x[offset + 4 * i + t] = 1;
  }
}

// model input = [one-hot target (TARGET_LEN x 4), one-hot guide padded with CONTEXT_5P/3P zeros]
export function modelInputs(targets, guides) {
  const x = new Float32Array(targets.length * INPUT_DIM);
  for (let i = 0; i < targets.length; i++) {
    oneHot(x, i * INPUT_DIM, targets[i]);
    oneHot(x, i * INPUT_DIM + 4 * TARGET_LEN + 4 * CONTEXT_5P, guides[i]);
  }
  return x;
}

// predicted log-fold-change for each row of x, in fixed-size batches so GPU kernels are compiled once
export async function predict(session, ort, x, onBatch) {
  const n = x.length / INPUT_DIM;
  const out = new Float32Array(n);
  const inputName = session.inputNames[0];
  for (let start = 0; start < n; start += BATCH_SIZE_COMPUTE) {
    const batch = new Float32Array(BATCH_SIZE_COMPUTE * INPUT_DIM);
    batch.set(x.subarray(start * INPUT_DIM, Math.min(n, start + BATCH_SIZE_COMPUTE) * INPUT_DIM));
    const result = await session.run({ [inputName]: new ort.Tensor('float32', batch, [BATCH_SIZE_COMPUTE, INPUT_DIM]) });
    const y = result[session.outputNames[0]].data;
    out.set(y.subarray(0, Math.min(BATCH_SIZE_COMPUTE, n - start)), start);
    if (onBatch) onBatch(Math.min(n, start + BATCH_SIZE_COMPUTE), n);
  }
  return out;
}

// calibrate by number of mismatches, then map to the unit interval
export function guideScore(lfc, numMismatches) {
  const z = SCORING.a * CALIBRATION_SLOPE[numMismatches] * lfc + SCORING.b;
  return 1 - 1 / (1 + Math.exp(z));
}

export function enumerateGuides(transcripts) {
  const rows = [];
  for (const t of transcripts) {
    for (let i = 0; i + TARGET_LEN <= t.seq.length; i++) {
      const target = t.seq.slice(i, i + TARGET_LEN);
      rows.push({ id: t.id, target, guide: complement(target.slice(CONTEXT_5P, TARGET_LEN - CONTEXT_3P)) });
    }
  }
  return rows;
}

export async function scoreRows(session, ort, rows, onBatch) {
  const lfc = await predict(session, ort, modelInputs(rows.map((r) => r.target), rows.map((r) => r.guide)), onBatch);
  rows.forEach((r, i) => { r.score = guideScore(lfc[i], r.mm || 0); });
  return rows;
}

export function topGuidesPerTranscript(rows) {
  const byId = new Map();
  for (const r of rows) {
    if (!byId.has(r.id)) byId.set(r.id, []);
    byId.get(r.id).push(r);
  }
  return [...byId.values()].flatMap((g) => g.sort((a, b) => b.score - a.score).slice(0, NUM_TOP_GUIDES));
}

export function titrationCandidates(topGuides) {
  const rows = [];
  for (const r of topGuides) {
    for (let i = 0; i < r.guide.length; i++) {
      for (const nt of 'ACGT') {
        if (nt === r.guide[i]) continue;
        rows.push({ id: r.id, target: r.target, guide: r.guide.slice(0, i) + nt + r.guide.slice(i + 1), mm: 1 });
      }
    }
  }
  return rows;
}

// off-target hits from the scan workers -> rows to score, sorted later by score
export function offTargetRows(topGuides, hits) {
  return hits.map((h) => ({
    onId: topGuides[h.guide].id, guide: topGuides[h.guide].guide, offId: h.transcript, mm: h.mm, target: h.target,
  }));
}

// output table: drop ID columns for manual entry, reverse guides, remove target context
export function toTable(rows, columns) {
  const display = {
    [ID_COL]: (r) => r.id,
    ['On-target ' + ID_COL]: (r) => r.onId,
    ['Off-target ' + ID_COL]: (r) => r.offId,
    [TARGET_COL]: (r) => r.target.slice(CONTEXT_5P, TARGET_LEN - CONTEXT_3P),
    [GUIDE_COL]: (r) => reverse(r.guide),
    [MM_COL]: (r) => r.mm,
    [SCORE_COL]: (r) => r.score,
  };
  const keep = columns.filter((c) => !(c.includes(ID_COL) && rows.length > 0 && rows.every((r) => display[c](r) === 'ManualEntry')));
  return { columns: keep, rows: rows.map((r) => keep.map((c) => display[c](r))) };
}

export function toCsv(table) {
  const esc = (v) => (typeof v === 'string' && /[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : String(v));
  return [table.columns, ...table.rows].map((row) => row.map(esc).join(',')).join('\n') + '\n';
}

export const ON_TARGET_COLUMNS = [ID_COL, TARGET_COL, GUIDE_COL, SCORE_COL];
export const TITRATION_COLUMNS = [ID_COL, TARGET_COL, GUIDE_COL, MM_COL, SCORE_COL];
export const OFF_TARGET_COLUMNS = ['On-target ' + ID_COL, GUIDE_COL, 'Off-target ' + ID_COL, MM_COL, TARGET_COL, SCORE_COL];
