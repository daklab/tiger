// Scan one reference chunk for sites within NUM_MISMATCHES substitutions of each guide's target site.
//
// Matches hugging_face/tiger.py find_off_targets: a site may overhang a transcript end, and
// overhanging or non-ACGT positions count as mismatches. With at most 3 mismatches, one of the
// 4 disjoint seeds below must match exactly (pigeonhole), so we look up seeds in a table and
// verify each candidate site in full.

const GUIDE_LEN = 23;
const CONTEXT_5P = 3;
const TARGET_LEN = 26;
const NUM_MISMATCHES = 3;
const SEED_LEN = 5;
const SEED_OFFSETS = [0, 6, 12, 18];
const CODE = new Uint8Array(256).fill(4);
CODE[65] = 0; CODE[67] = 1; CODE[71] = 2; CODE[84] = 3; // A C G T

self.onmessage = async ({ data: { url, sites } }) => {
  try {
    // site codes, guide-major
    const numGuides = sites.length;
    const site = new Uint8Array(numGuides * GUIDE_LEN);
    sites.forEach((s, g) => { for (let j = 0; j < GUIDE_LEN; j++) site[g * GUIDE_LEN + j] = CODE[s.charCodeAt(j)]; });

    // seed table: 5-mer code -> linked list of (guide, seed index)
    const head = new Int32Array(1 << (2 * SEED_LEN)).fill(-1);
    const next = [], entryGuide = [], entrySeed = [];
    for (let g = 0; g < numGuides; g++) {
      SEED_OFFSETS.forEach((o, k) => {
        let code = 0;
        for (let j = 0; j < SEED_LEN; j++) {
          const c = site[g * GUIDE_LEN + o + j];
          if (c === 4) return; // a seed containing N can never match exactly
          code = (code << 2) | c;
        }
        next.push(head[code]); entryGuide.push(g); entrySeed.push(k);
        head[code] = next.length - 1;
      });
    }

    const hits = [];
    let basesScanned = 0, lastReport = 0;

    // scan seq[start, end) of buffer buf for transcript name
    const scanTranscript = (name, buf, start, end) => {
      const len = end - start;
      let code = 0, valid = 0;
      for (let i = 0; i < len; i++) {
        const c = CODE[buf[start + i]];
        if (c === 4) { valid = 0; continue; }
        code = ((code << 2) | c) & 0x3ff;
        if (++valid < SEED_LEN) continue;
        const q = i - SEED_LEN + 1; // seed start in transcript
        for (let e = head[code]; e !== -1; e = next[e]) {
          const g = entryGuide[e], k = entrySeed[e];
          const s = q - SEED_OFFSETS[k]; // site start in transcript
          if (s < -NUM_MISMATCHES || s > len - GUIDE_LEN + NUM_MISMATCHES) continue;

          // count mismatches; report each site once, from its first exactly matching seed
          let mm = 0;
          const seedMM = [0, 0, 0, 0];
          for (let j = 0; j < GUIDE_LEN && mm <= NUM_MISMATCHES; j++) {
            const p = s + j;
            const r = p < 0 || p >= len ? 4 : CODE[buf[start + p]];
            if (r === 4 || r !== site[g * GUIDE_LEN + j]) {
              mm++;
              const sk = SEED_OFFSETS.findIndex((o) => j >= o && j < o + SEED_LEN);
              if (sk >= 0) seedMM[sk]++;
            }
          }
          if (mm > NUM_MISMATCHES || seedMM.indexOf(0) !== k) continue;

          // target site with 5' context, padded with N beyond transcript ends
          let target = '';
          for (let j = 0; j < TARGET_LEN; j++) {
            const p = s - CONTEXT_5P + j;
            target += p < 0 || p >= len ? 'N' : String.fromCharCode(buf[start + p]);
          }
          hits.push({ guide: g, transcript: name, mm, target });
        }
      }
    };

    // stream, decompress and parse lines "ID\tSEQ\n"
    const response = await fetch(url);
    if (!response.ok) throw new Error(`failed to fetch ${url}: ${response.status}`);
    const reader = response.body.pipeThrough(new DecompressionStream('gzip')).getReader();
    const decoder = new TextDecoder();
    let carry = new Uint8Array(0);
    for (;;) {
      const { done, value } = await reader.read();
      let buf = value || new Uint8Array(0);
      if (carry.length) {
        const merged = new Uint8Array(carry.length + buf.length);
        merged.set(carry); merged.set(buf, carry.length);
        buf = merged;
      }
      let lineStart = 0;
      for (let nl = buf.indexOf(10); nl !== -1; nl = buf.indexOf(10, lineStart)) {
        const tab = buf.indexOf(9, lineStart);
        scanTranscript(decoder.decode(buf.subarray(lineStart, tab)), buf, tab + 1, nl);
        basesScanned += nl - tab - 1;
        lineStart = nl + 1;
      }
      carry = buf.slice(lineStart);
      if (basesScanned - lastReport > 5e6 || done) {
        self.postMessage({ type: 'progress', basesScanned });
        lastReport = basesScanned;
      }
      if (done) break;
    }
    self.postMessage({ type: 'done', hits });
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err) });
  }
};
