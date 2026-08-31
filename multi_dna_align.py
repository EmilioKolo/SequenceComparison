#!/usr/bin/env python3

"""
multi_dna_align.py - Pairwise DNA alignment with minimap2 (via mappy).
Handles multiple sequences per FASTA/GenBank file. For each reference sequence
and each query sequence, runs full pipeline: BAM, plots, table.
"""

import argparse
import os
import re

import mappy
from Bio import SeqIO
import pysam
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sanitize_filename(s):
    """Replace non-alphanumeric characters with underscores."""
    return re.sub(r'[^a-zA-Z0-9_]', '_', s)


def read_all_sequences(filepath):
    """
    Read all sequences from a FASTA or GenBank file.
    Returns list of tuples (sequence_str, record_id, length).
    """
    sequences = []
    try:
        for record in SeqIO.parse(filepath, "fasta"):
            sequences.append((str(record.seq), record.id, len(record.seq)))
    except Exception:
        for record in SeqIO.parse(filepath, "genbank"):
            sequences.append((str(record.seq), record.id, len(record.seq)))
    if not sequences:
        raise ValueError(f"No sequences found in {filepath}")
    return sequences


def run_mappy_align(ref_seq, ref_id, query_seq, query_id,
                    preset="asm5", min_chain_score=None):
    """Align query to reference using minimap2 (mappy)."""
    aligner = mappy.Aligner(seq=ref_seq, preset=preset, best_n=1)
    if min_chain_score is not None:
        aligner.min_chain_score = min_chain_score
    hits = list(aligner.map(query_seq))
    return hits


def hits_to_bam(hits, ref_id, ref_len, query_id, query_seq, output_bam):
    """Convert mappy hits to a sorted, indexed BAM file."""
    unsorted_bam = output_bam + ".unsorted.bam"
    header = {
        'HD': {'VN': '1.0', 'SO': 'unsorted'},
        'SQ': [{'SN': ref_id, 'LN': ref_len}]
    }
    with pysam.AlignmentFile(unsorted_bam, "wb", header=header) as outf:
        for hit in hits:
            seg = pysam.AlignedSegment()
            seg.query_name = query_id
            seg.flag = 0
            if hit.strand == -1:
                seg.flag |= 16
            seg.reference_id = 0
            seg.reference_start = hit.r_st
            seg.mapping_quality = hit.mapq
            seg.cigarstring = hit.cigar_str
            seg.query_sequence = query_seq[hit.q_st:hit.q_en]
            seg.set_tag('NM', hit.NM, 'i')
            seg.set_tag('AS', hit.mapq, 'i')
            seg.set_tag('XC', hit.strand, 'i')
            outf.write(seg)

    sorted_bam = output_bam
    pysam.sort("-o", sorted_bam, unsorted_bam)
    pysam.index(sorted_bam)
    os.remove(unsorted_bam)
    return sorted_bam


def extract_blocks_from_hits(hits, ref_len, query_len):
    """Convert mappy hits to alignment blocks: (ref_start, ref_end, q_start, q_end, strand, identity) 1-based inclusive."""
    blocks = []
    for hit in hits:
        r_st = hit.r_st + 1
        r_en = hit.r_en
        if hit.strand == 1:
            q_st = hit.q_st + 1
            q_en = hit.q_en
        else:
            q_st = hit.q_st + 1
            q_en = hit.q_en
        blen = hit.blen
        nm = hit.NM
        identity = (blen - nm) / blen if blen > 0 else 0.0
        blocks.append((r_st, r_en, q_st, q_en, hit.strand, identity))
    return blocks


def plot_alignment(ref_name, ref_len, query_name, query_len,
                   blocks, out_file):
    """Draw a synteny plot with alignment segments."""
    fig, ax = plt.subplots(figsize=(min(20, max(8, ref_len/500)), 4))
    ax.plot([1, ref_len], [1, 1], color='blue', linewidth=3, label=ref_name)
    ax.plot([1, query_len], [0, 0], color='red', linewidth=3, label=query_name)
    for r_st, r_en, q_st, q_en, strand in blocks:
        if strand == 1:
            x = [r_st, r_en, q_en, q_st]
        else:
            x = [r_st, r_en, q_st, q_en]
        y = [1, 1, 0, 0]
        color = 'grey' if strand == 1 else 'orange'
        ax.fill(x, y, alpha=0.5, color=color)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("Position")
    ax.set_yticks([0, 1])
    ax.set_yticklabels([query_name, ref_name])
    ax.legend(loc='upper right')
    ax.set_title(f"Alignment: {ref_name} vs {query_name}")
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)
    print(f"Plot saved to {out_file}")


def write_table(blocks, out_file, max_print=100):
    """Write segments table to a TSV file and print to console."""
    with open(out_file, 'w') as f:
        header = "ref_start\tref_end\tquery_start\tquery_end\tstrand\tidentity"
        f.write(header + "\n")
        lines = [header]
        for i, (rs, re, qs, qe, strand, identity) in enumerate(blocks):
            row = f"{rs}\t{re}\t{qs}\t{qe}\t{'+' if strand==1 else '-'}\t{identity:.4f}"
            f.write(row + "\n")
            if i < max_print:
                lines.append(row)
        if len(lines) - 1 > max_print:
            lines.append(f"... ({len(lines)-1 - max_print} more rows, see file)")
    print("Alignment segments table (first {} rows):".format(min(len(lines)-1, max_print)))
    for line in lines:
        print(line)
    print(f"Full table saved to {out_file}")


def plot_dotplot(blocks, ref_len:int, query_len:int, out_file, window_size=2000):
    """Dot-plot with windowed identity."""
    n_ref_windows = int(np.ceil(ref_len / window_size))
    n_qry_windows = int(np.ceil(query_len / window_size))
    matrix = np.full((n_qry_windows, n_ref_windows), np.nan)
    for r_st, r_en, q_st, q_en, strand, identity in blocks:
        r_start_idx = (r_st - 1) // window_size
        r_end_idx = (r_en - 1) // window_size
        q_start_idx = (q_st - 1) // window_size
        q_end_idx = (q_en - 1) // window_size
        for ri in range(r_start_idx, min(r_end_idx + 1, n_ref_windows)):
            for qi in range(q_start_idx, min(q_end_idx + 1, n_qry_windows)):
                if np.isnan(matrix[qi, ri]) or identity > matrix[qi, ri]:
                    matrix[qi, ri] = identity
    fig, ax = plt.subplots(figsize=(10, 10))
    cmap = plt.cm.YlOrRd
    cmap.set_bad('lightgray')
    im = ax.imshow(matrix, origin='lower', aspect='auto',
                   extent=(0, ref_len, 0, query_len), cmap=cmap, vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='Identity')
    ax.set_xlabel('Reference position (bp)')
    ax.set_ylabel('Query position (bp)')
    ax.set_title(f'Dot-plot (window = {window_size} bp)')
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)
    print(f"Dot-plot saved to {out_file}")


def plot_ribbon_ideogram(blocks, ref_name, ref_len:int, query_name, query_len:int, out_file):
    """Ideogram with ribbons, alpha scaled by identity."""
    fig, ax = plt.subplots(figsize=(min(20, max(8, ref_len/500)), 4))
    ax.plot([1, ref_len], [1, 1], color='blue', linewidth=3, label=ref_name)
    ax.plot([1, query_len], [0, 0], color='red', linewidth=3, label=query_name)
    for r_st, r_en, q_st, q_en, strand, identity in blocks:
        if strand == 1:
            x = [r_st, r_en, q_en, q_st]
        else:
            x = [r_st, r_en, q_st, q_en]
        y = [1, 1, 0, 0]
        alpha = max(0.2, identity)
        color = 'grey' if strand == 1 else 'orange'
        ax.fill(x, y, alpha=alpha, color=color)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel('Position (bp)')
    ax.set_yticks([0, 1])
    ax.set_yticklabels([query_name, ref_name])
    ax.legend(loc='upper right')
    ax.set_title('Synteny ideogram')
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)
    print(f"Ideogram saved to {out_file}")


def plot_identity_coverage(blocks, ref_len:int, out_file, window_size=4000, step=2000):
    """Sliding-window identity plot mapped to reference."""
    base_identity = np.zeros(ref_len + 1)
    base_covered = np.zeros(ref_len + 1, dtype=bool)
    for r_st, r_en, q_st, q_en, strand, identity in blocks:
        for pos in range(r_st, r_en + 1):
            if base_covered[pos]:
                base_identity[pos] = max(base_identity[pos], identity)
            else:
                base_identity[pos] = identity
                base_covered[pos] = True
    wins = []
    positions = []
    for start in range(1, ref_len - window_size + 1, step):
        end = start + window_size - 1
        segment = base_identity[start:end+1]
        covered = base_covered[start:end+1]
        if np.any(covered):
            win_identity = np.mean(segment[covered])
        else:
            win_identity = 0.0
        wins.append(win_identity)
        positions.append(start + window_size//2)
    fig, ax = plt.subplots(figsize=(min(20, max(8, ref_len/500)), 4))
    ax.fill_between(positions, wins, color='steelblue', alpha=0.7)
    ax.axhline(y=0.9, color='darkorange', linestyle='--', label='90% identity threshold')
    ax.set_xlabel('Reference position (bp)')
    ax.set_ylabel('Identity')
    ax.set_title(f'Sliding-window identity (window={window_size} bp, step={step} bp)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)
    print(f"Identity coverage plot saved to {out_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Pairwise DNA alignment (minimap2) for all reference vs all query sequences.")
    parser.add_argument("--ref", required=True,
                        help="Reference FASTA/GenBank file (may contain multiple sequences)")
    parser.add_argument("--query", required=True,
                        help="Query FASTA/GenBank file (may contain multiple sequences)")
    parser.add_argument("--out", default="alignment",
                        help="Output prefix for all files (default: alignment)")
    parser.add_argument("--preset", default="asm5",
                        choices=["map-ont", "map-pb", "map-hifi", "asm5", "asm10", "splice"],
                        help="minimap2 preset (default: asm5)")
    parser.add_argument("--min-chain-score", type=int, default=None,
                        help="Minimum chain score (minimap2 -m)")
    parser.add_argument("--max-segments", type=int, default=100,
                        help="Max segments to print in table")
    parser.add_argument("--plot-format", default="pdf",
                        choices=["pdf", "png", "svg"],
                        help="Output plot format (default: pdf)")
    parser.add_argument("--max-pairs", type=int, default=None,
                        help="Maximum number of pairwise alignments to run (for testing)")
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Read all sequences from both files
    print("Reading reference sequences...")
    ref_sequences = read_all_sequences(args.ref)
    print(f"Found {len(ref_sequences)} reference sequence(s)")

    print("Reading query sequences...")
    query_sequences = read_all_sequences(args.query)
    print(f"Found {len(query_sequences)} query sequence(s)")

    total_pairs = len(ref_sequences) * len(query_sequences)
    if args.max_pairs:
        total_pairs = min(total_pairs, args.max_pairs)
    print(f"Will perform up to {total_pairs} pairwise alignments")

    # Keep track of already written reference FASTA files (for IGV)
    written_ref_fastas = set()
    pairs_done = 0

    for ref_seq, ref_id, ref_len in ref_sequences:
        # Write reference FASTA (single record) for IGV loading
        safe_ref_id = sanitize_filename(ref_id)
        ref_fasta_file = f"{args.out}_ref_{safe_ref_id}.fa"
        if ref_fasta_file not in written_ref_fastas:
            with open(ref_fasta_file, 'w') as f:
                f.write(f">{ref_id}\n{ref_seq}\n")
            written_ref_fastas.add(ref_fasta_file)
            print(f"Reference FASTA written: {ref_fasta_file}")

        for query_seq, query_id, query_len in query_sequences:
            if args.max_pairs and pairs_done >= args.max_pairs:
                break
            pairs_done += 1

            safe_query_id = sanitize_filename(query_id)
            # Create a subdirectory for this pair
            pair_dir = os.path.join(args.out, f"{safe_ref_id}_vs_{safe_query_id}")
            os.makedirs(pair_dir, exist_ok=True)
            # Base name for files inside the subdirectory
            base_name = os.path.join(pair_dir, f"{safe_ref_id}_vs_{safe_query_id}")
            print(f"\n=== Aligning {ref_id} vs {query_id} (pair {pairs_done}/{total_pairs}) ===")

            # Align
            hits = run_mappy_align(ref_seq, ref_id, query_seq, query_id,
                                   preset=args.preset,
                                   min_chain_score=args.min_chain_score)
            if not hits:
                print("  No alignments found. Skipping.")
                continue
            print(f"  Found {len(hits)} alignment hits")

            # Write BAM and index
            bam_file = f"{base_name}.bam"
            hits_to_bam(hits, ref_id, ref_len, query_id, query_seq, bam_file)
            print(f"  Sorted BAM and index: {bam_file}, {bam_file}.bai")

            # Extract blocks
            blocks = extract_blocks_from_hits(hits, ref_len, query_len)

            # Plot: synteny
            plot_file = f"{base_name}.plot.{args.plot_format}"
            plot_alignment(ref_id, ref_len, query_id, query_len,
                           [(rs, re, qs, qe, strand) for (rs, re, qs, qe, strand, _) in blocks],
                           plot_file)

            # Table
            table_file = f"{base_name}.segments.tsv"
            write_table(blocks, table_file, max_print=args.max_segments)

            # Dotplot
            dotplot_file = f"{base_name}.dotplot.{args.plot_format}"
            plot_dotplot(blocks, ref_len, query_len, dotplot_file)

            # Ideogram
            ideogram_file = f"{base_name}.ideogram.{args.plot_format}"
            plot_ribbon_ideogram(blocks, ref_id, ref_len, query_id, query_len, ideogram_file)

            # Identity coverage
            identity_file = f"{base_name}.identity.{args.plot_format}"
            plot_identity_coverage(blocks, ref_len, identity_file)

    print("\nAll done.")


if __name__ == "__main__":
    main()
