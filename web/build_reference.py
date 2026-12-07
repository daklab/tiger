"""Pack GENCODE reference transcripts into gzipped chunks for the browser off-target scan.

Each chunk is a gzipped text file with one transcript per line, `ID<TAB>SEQUENCE`.
Chunks split on transcript boundaries so that each Web Worker scans one chunk.
`manifest.json` lists the chunks with their transcript and base counts.
"""
import argparse
import gzip
import json
import os

REFERENCE_TRANSCRIPTS = (
    'gencode_v47_basic_protein_coding_transcripts.fa.gz',
    'gencode_v47_basic_lncRNA_transcripts.fa.gz'
)


def read_fasta(path):
    with gzip.open(path, 'rt') as f:
        name, seq = None, []
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if name is not None:
                    yield name, ''.join(seq)
                name, seq = line[1:].split()[0].split('|')[0], []
            elif line:
                seq.append(line.upper())
        if name is not None:
            yield name, ''.join(seq)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', required=True, help='directory containing the GENCODE fasta.gz files')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--num_chunks', type=int, default=4)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    records = [r for f in REFERENCE_TRANSCRIPTS for r in read_fasta(os.path.join(args.input_dir, f))]
    ids = [r[0] for r in records]
    assert len(ids) == len(set(ids)), "duplicate transcript ID's detected in reference"
    total = sum(len(s) for _, s in records)

    # assign transcripts to chunks of roughly equal base count
    chunk_of, cumulative = [], 0
    for _, seq in records:
        chunk_of.append(min(args.num_chunks - 1, cumulative * args.num_chunks // total))
        cumulative += len(seq)

    manifest = dict(source=list(REFERENCE_TRANSCRIPTS), num_transcripts=len(records), num_bases=total, chunks=[])
    for c in range(args.num_chunks):
        file = 'chunk{:d}.txt.gz'.format(c)
        chunk = [r for r, k in zip(records, chunk_of) if k == c]
        with gzip.open(os.path.join(args.output_dir, file), 'wt', compresslevel=9) as f:
            f.writelines(name + '\t' + seq + '\n' for name, seq in chunk)
        manifest['chunks'].append(dict(file=file, num_transcripts=len(chunk), num_bases=sum(len(s) for _, s in chunk)))
        print(manifest['chunks'][-1])

    with open(os.path.join(args.output_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1)
