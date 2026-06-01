#!/usr/bin/env python3

"""
pairwise_dna_align2.py - Pairwise DNA alignment with minimap2 (via mappy).
Handles large sequences (Mbp scale). Generates BAM, plot, and table.
"""

import argparse
import os
import sys

import mappy
from Bio import SeqIO
import pysam
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_sequence(filepath):
    """Read the first sequence from a FASTA or GenBank file."""
    try:
        record = next(SeqIO.parse(filepath, "fasta"))
    except Exception:
        record = next(SeqIO.parse(filepath, "genbank"))
    return str(record.seq), record.id, len(record.seq)


def run_mappy_align(ref_seq, ref_id, query_seq, query_id,
                    preset="asm5", min_chain_score=None):
    """
    Align query to reference using minimap2 (mappy).
    Returns list of alignment hits (mappy.Alignment objects).
    """
    # Build minimap2 index for the reference
    aligner = mappy.Aligner(seq=ref_seq, preset=preset, best_n=1)
    if min_chain_score is not None:
        aligner.min_chain_score = min_chain_score

    hits = list(aligner.map(query_seq))
    return hits


def hits_to_bam(hits, ref_id, ref_len, query_id, query_seq, output_bam):
    """
    Convert mappy hits to a sorted, indexed BAM file.
    Each hit becomes one alignment record (primary).
    """
    # Write unsorted BAM via pysam
    unsorted_bam = output_bam + ".unsorted.bam"
    header = {
        'HD': {'VN': '1.0', 'SO': 'unsorted'},
        'SQ': [{'SN': ref_id, 'LN': ref_len}]
    }

    with pysam.AlignmentFile(unsorted_bam, "wb", header=header) as outf:
        for hit in hits:
            # mappy hit attributes:
            # ctg: reference name (we only have one ref)
            # ctg_len: reference length
            # r_st: reference start (0-based)
            # r_en: reference end (0-based, half-open)
            # q_st: query start (0-based)
            # q_en: query end (0-based)
            # strand: +1 or -1
            # blen: total alignment length (number of aligned bases, including gaps)
            # cigar_str: CIGAR string
            # mapq: mapping quality
            # NM: edit distance
            # trans_strand: always 0
            seg = pysam.AlignedSegment()
            seg.query_name = query_id
            seg.flag = 0
            if hit.strand == -1:
                seg.flag |= 16  # read reverse strand
            seg.reference_id = 0  # only ref
            seg.reference_start = hit.r_st
            seg.mapping_quality = hit.mapq
            seg.cigarstring = hit.cigar_str
            seg.query_sequence = query_seq[hit.q_st:hit.q_en]
            if hit.strand == -1:
                pass
            # Set tags
            seg.set_tag('NM', hit.NM, 'i')
            seg.set_tag('AS', hit.mapq, 'i')
            seg.set_tag('XC', hit.strand, 'i')
            outf.write(seg)

    # Sort and index
    sorted_bam = output_bam
    pysam.sort("-o", sorted_bam, unsorted_bam)
    pysam.index(sorted_bam)
    os.remove(unsorted_bam)
    return sorted_bam


def extract_blocks_from_hits(hits, ref_len, query_len):
    """
    Convert mappy hits to alignment blocks for plotting/table.
    Each block: (ref_start, ref_end, q_start, q_end, strand) 1-based inclusive.
    """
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

    # reference line at y=1, query line at y=0
    ax.plot([1, ref_len], [1, 1], color='blue', linewidth=3, label=ref_name)
    ax.plot([1, query_len], [0, 0], color='red', linewidth=3, label=query_name)

    for r_st, r_en, q_st, q_en, strand in blocks:
        if strand == 1:
            # forward strand: connect left to left, right to right
            x = [r_st, r_en, q_en, q_st]
        else:
            # reverse strand: connect left to right, right to left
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


def plot_dotplot(blocks, ref_len, query_len, out_file, window_size=2000):
    """
    Dot-plot where each cell represents a window (default 2 kbp).
    Colour shows the average identity of alignment blocks overlapping that window.
    """
    import numpy as np
    n_ref_windows = int(np.ceil(ref_len / window_size))
    n_qry_windows = int(np.ceil(query_len / window_size))
    matrix = np.full((n_qry_windows, n_ref_windows), np.nan)

    for r_st, r_en, q_st, q_en, strand, identity in blocks:
        # Convert block coordinates to window indices (0-based)
        r_start_idx = (r_st - 1) // window_size
        r_end_idx = (r_en - 1) // window_size
        q_start_idx = (q_st - 1) // window_size
        q_end_idx = (q_en - 1) // window_size
        for ri in range(r_start_idx, min(r_end_idx + 1, n_ref_windows)):
            for qi in range(q_start_idx, min(q_end_idx + 1, n_qry_windows)):
                # Set identity; if multiple blocks hit same window, keep the highest
                if np.isnan(matrix[qi, ri]) or identity > matrix[qi, ri]:
                    matrix[qi, ri] = identity

    fig, ax = plt.subplots(figsize=(10, 10))
    cmap = plt.cm.YlOrRd
    cmap.set_bad('lightgray')
    im = ax.imshow(matrix, origin='lower', aspect='auto',
                   extent=[0, ref_len, 0, query_len], cmap=cmap, vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='Identity')
    ax.set_xlabel('Reference position (bp)')
    ax.set_ylabel('Query position (bp)')
    ax.set_title('Dot-plot (window = {} bp)'.format(window_size))
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)
    print(f"Dot-plot saved to {out_file}")


def plot_ribbon_ideogram(blocks, ref_name, ref_len, query_name, query_len, out_file):
    """
    Ideogram: two horizontal bars with coloured ribbons for each alignment block.
    Forward blocks in grey, reverse blocks in orange; opacity scales with identity.
    """
    fig, ax = plt.subplots(figsize=(min(20, max(8, ref_len/500)), 4))

    # Draw chromosome bars
    ax.plot([1, ref_len], [1, 1], color='blue', linewidth=3, label=ref_name)
    ax.plot([1, query_len], [0, 0], color='red', linewidth=3, label=query_name)

    for r_st, r_en, q_st, q_en, strand, identity in blocks:
        if strand == 1:
            x = [r_st, r_en, q_en, q_st]
        else:
            x = [r_st, r_en, q_st, q_en]
        y = [1, 1, 0, 0]
        # Use identity to control alpha (or colour intensity)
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


def plot_identity_coverage(blocks, ref_len, out_file, window_size=4000, step=2000):
    """
    Sliding-window identity plot mapped to the reference.
    Drops indicate deletions / low similarity; gaps in coverage become zero.
    """
    import numpy as np
    # Create an array of identities per base (approximated by block identity)
    # Better: use block identity as constant over its reference span.
    base_identity = np.zeros(ref_len + 1)
    base_covered = np.zeros(ref_len + 1, dtype=bool)
    for r_st, r_en, q_st, q_en, strand, identity in blocks:
        for pos in range(r_st, r_en + 1):
            if base_covered[pos]:
                base_identity[pos] = max(base_identity[pos], identity)
            else:
                base_identity[pos] = identity
                base_covered[pos] = True

    # Sliding window averages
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
    ax.set_title('Sliding-window identity (window={} bp, step={} bp)'.format(window_size, step))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)
    print(f"Identity coverage plot saved to {out_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Pairwise DNA alignment (minimap2) with BAM, plot and table.")
    parser.add_argument("--ref", required=True,
                        help="Reference sequence file (FASTA or GenBank)")
    parser.add_argument("--query", required=True,
                        help="Query sequence file (FASTA or GenBank)")
    parser.add_argument("--out", default="alignment",
                        help="Output prefix for files (default: alignment)")
    parser.add_argument("--preset", default="asm5",
                        choices=["map-ont", "map-pb", "map-hifi", "asm5", "asm10", "splice"],
                        help="minimap2 preset (default: asm5, good for within-species genome assembly)")
    parser.add_argument("--min-chain-score", type=int, default=None,
                        help="Minimum chain score (minimap2 -m)")
    parser.add_argument("--max-segments", type=int, default=100,
                        help="Max segments to print in table (all saved to file)")
    parser.add_argument("--plot-format", default="pdf",
                        choices=["pdf", "png", "svg"],
                        help="Output plot format (default: pdf)")
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # 1. Read sequences
    ref_seq, ref_id, ref_len = read_sequence(args.ref)
    query_seq, query_id, query_len = read_sequence(args.query)

    print(f"Reference: {ref_id} ({ref_len} bp)")
    print(f"Query:     {query_id} ({query_len} bp)")

    # 2. Align with minimap2
    print("Aligning with minimap2 (mappy)...")
    hits = run_mappy_align(ref_seq, ref_id, query_seq, query_id,
                           preset=args.preset,
                           min_chain_score=args.min_chain_score)

    print(f"Found {len(hits)} alignment hits")

    if not hits:
        print("No alignments found.", file=sys.stderr)
        sys.exit(1)

    # 3. Write BAM
    out_prefix = args.out
    sorted_bam = out_prefix + ".bam"
    hits_to_bam(hits, ref_id, ref_len, query_id, query_seq, sorted_bam)
    print(f"Sorted BAM and index: {sorted_bam}, {sorted_bam}.bai")

    # 4. Extract blocks for plot and table
    blocks = extract_blocks_from_hits(hits, ref_len, query_len)

    # 5. Plot
    plot_file = f"{out_prefix}.plot.{args.plot_format}"
    plot_alignment(ref_id, ref_len, query_id, query_len,
               [(rs, re, qs, qe, strand) for (rs, re, qs, qe, strand, *_)
                in blocks],
               plot_file)

    # 6. Table
    table_file = f"{out_prefix}.segments.tsv"
    write_table(blocks, table_file, max_print=args.max_segments)

    # 7. Additional plots
    dotplot_file = f"{out_prefix}.plot.dotplot.{args.plot_format}"
    plot_dotplot(blocks, ref_len, query_len, dotplot_file)

    ideogram_file = f"{out_prefix}.plot.ideogram.{args.plot_format}"
    plot_ribbon_ideogram(blocks, ref_id, ref_len, query_id, query_len, ideogram_file)

    identity_file = f"{out_prefix}.plot.identity.{args.plot_format}"
    plot_identity_coverage(blocks, ref_len, identity_file)

    print("Done.")


if __name__ == "__main__":
    main()
