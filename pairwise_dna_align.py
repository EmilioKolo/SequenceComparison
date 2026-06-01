#!/usr/bin/env python3

"""
pairwise_dna_align.py - Pairwise DNA alignment, BAM generation, plot and table.
Takes two DNA sequences (FASTA or GenBank) and outputs:
  - a sorted, indexed BAM file for IGV,
  - a PDF (or PNG/SVG) plot showing aligned segments,
  - a TSV table of alignment blocks.
"""

import argparse
import os
import sys

from Bio import SeqIO, pairwise2
import pysam
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt


def read_sequence(filepath):
    """Read the first sequence from a FASTA or GenBank file."""
    try:
        record = next(SeqIO.parse(filepath, "fasta"))
    except Exception:
        record = next(SeqIO.parse(filepath, "genbank"))
    return str(record.seq), record.id, len(record.seq)


def build_cigar_and_md(aligned_ref, aligned_query):
    """
    Convert two aligned strings (with '-' gaps) to CIGAR and MD tag.
    Returns (cigar_string, md_string, nm).
    """
    ops = []  # (op, length, ref_seg, query_seg)
    i = 0
    n = len(aligned_ref)
    while i < n:
        r = aligned_ref[i]
        q = aligned_query[i]
        if r != '-' and q != '-':
            op = 'M'
        elif r == '-' and q != '-':
            op = 'I'
        elif r != '-' and q == '-':
            op = 'D'
        else:
            # both gaps shouldn't happen after alignment
            i += 1
            continue

        j = i
        while j < n and aligned_ref[j] == r and aligned_query[j] == q:
            j += 1
        length = j - i
        ref_seg = aligned_ref[i:j].replace('-', '')
        query_seg = aligned_query[i:j].replace('-', '')
        ops.append((op, length, ref_seg, query_seg))
        i = j

    cigar_parts = []
    md_parts = []
    nm = 0
    for op, length, ref_seg, query_seg in ops:
        cigar_parts.append(f"{length}{op}")
        if op == 'M':
            # compute matches/mismatches for MD
            num_match = 0
            for rb, qb in zip(ref_seg, query_seg):
                if rb == qb:
                    num_match += 1
                else:
                    if num_match > 0:
                        md_parts.append(str(num_match))
                    md_parts.append(rb)   # reference base
                    num_match = 0
                    nm += 1
            if num_match > 0 or not md_parts:  # always append the trailing match count
                md_parts.append(str(num_match))
        elif op == 'D':
            md_parts.append('^' + ref_seg)
            nm += length
        elif op == 'I':
            nm += length
    md_str = ''.join(md_parts)
    # MD may start with a 0 if there were mismatches at the very beginning; clean up
    # But according to spec, a leading 0 is allowed but we can just leave it.
    return ''.join(cigar_parts), md_str, nm


def alignment_blocks(aligned_ref, aligned_query):
    """
    Extract ungapped aligned segments (blocks) from the alignment.
    Yields (ref_start, ref_end, query_start, query_end, ref_subseq, query_subseq)
    coordinates 1-based inclusive.
    """
    ref_pos = 1
    query_pos = 1
    i = 0
    n = len(aligned_ref)
    while i < n:
        # skip gap columns
        while i < n and (aligned_ref[i] == '-' or aligned_query[i] == '-'):
            if aligned_ref[i] != '-':
                ref_pos += 1
            if aligned_query[i] != '-':
                query_pos += 1
            i += 1
        if i >= n:
            break
        # start of a block
        block_ref_start = ref_pos
        block_query_start = query_pos
        ref_seq = []
        query_seq = []
        while i < n and aligned_ref[i] != '-' and aligned_query[i] != '-':
            ref_seq.append(aligned_ref[i])
            query_seq.append(aligned_query[i])
            ref_pos += 1
            query_pos += 1
            i += 1
        block_ref_end = ref_pos - 1
        block_query_end = query_pos - 1
        yield (block_ref_start, block_ref_end,
               block_query_start, block_query_end,
               ''.join(ref_seq), ''.join(query_seq))


def plot_alignment(ref_name, ref_len, query_name, query_len,
                   blocks, out_file):
    """Draw a synteny plot with alignment segments."""
    fig, ax = plt.subplots(figsize=(max(8, ref_len/500), 4))

    # reference line at y=1, query line at y=0
    ax.plot([1, ref_len], [1, 1], color='blue', linewidth=3, label=ref_name)
    ax.plot([1, query_len], [0, 0], color='red', linewidth=3, label=query_name)

    for ref_start, ref_end, q_start, q_end, _, _ in blocks:
        # draw a filled quadrilateral connecting the segment
        x = [ref_start, ref_end, q_end, q_start]
        y = [1, 1, 0, 0]
        ax.fill(x, y, alpha=0.5, color='grey')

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
    """Write segments table to a TSV file and print to console (truncated if needed)."""
    with open(out_file, 'w') as f:
        header = "ref_start\tref_end\tquery_start\tquery_end\tlength\tidentity"
        f.write(header + "\n")
        lines = [header]
        for i, (rs, re, qs, qe, rseq, qseq) in enumerate(blocks):
            length = re - rs + 1
            matches = sum(1 for a, b in zip(rseq, qseq) if a == b)
            identity = matches / length if length else 0
            row = f"{rs}\t{re}\t{qs}\t{qe}\t{length}\t{identity:.4f}"
            f.write(row + "\n")
            if i < max_print:
                lines.append(row)
        if len(lines) - 1 > max_print:
            lines.append(f"... ({len(lines)-1 - max_print} more rows, see file)")
    print("Alignment segments table (first {} rows):".format(min(len(lines)-1, max_print)))
    for line in lines:
        print(line)
    print(f"Full table saved to {out_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Pairwise DNA alignment with BAM, plot and table.")
    parser.add_argument("--ref", required=True,
                        help="Reference sequence file (FASTA or GenBank)")
    parser.add_argument("--query", required=True,
                        help="Query sequence file (FASTA or GenBank)")
    parser.add_argument("--out", default="alignment",
                        help="Output prefix for files (default: alignment)")
    parser.add_argument("--mode", choices=["global", "local"], default="global",
                        help="Alignment mode (default: global)")
    parser.add_argument("--match", type=float, default=1,
                        help="Match score (default: 1)")
    parser.add_argument("--mismatch", type=float, default=-1,
                        help="Mismatch penalty (default: -1)")
    parser.add_argument("--gap-open", type=float, default=-1,
                        help="Gap open penalty (default: -1)")
    parser.add_argument("--gap-extend", type=float, default=-0.5,
                        help="Gap extension penalty (default: -0.5)")
    parser.add_argument("--max-segments", type=int, default=100,
                        help="Max segments to print in table (all saved to file)")
    parser.add_argument("--plot-format", default="pdf",
                        choices=["pdf", "png", "svg"],
                        help="Output plot format (default: pdf)")
    args = parser.parse_args()

    # 1. Read sequences
    ref_seq, ref_id, ref_len = read_sequence(args.ref)
    query_seq, query_id, query_len = read_sequence(args.query)

    print(f"Reference: {ref_id} ({ref_len} bp)")
    print(f"Query:     {query_id} ({query_len} bp)")

    # 2. Align
    if args.mode == "global":
        alns = pairwise2.align.globalms(
            ref_seq, query_seq,
            args.match, args.mismatch,
            args.gap_open, args.gap_extend,
            one_alignment_only=True)
    else:
        alns = pairwise2.align.localms(
            ref_seq, query_seq,
            args.match, args.mismatch,
            args.gap_open, args.gap_extend,
            one_alignment_only=True)

    if not alns:
        print("No alignment found.", file=sys.stderr)
        sys.exit(1)

    aln = alns[0]
    aligned_ref, aligned_query, score, begin, end = aln

    # 3. Generate CIGAR, MD, NM
    cigar, md_tag, nm = build_cigar_and_md(aligned_ref, aligned_query)

    # Determine POS (1-based leftmost reference position consumed)
    ref_pos = 1
    pos = None
    for i, (r, q) in enumerate(zip(aligned_ref, aligned_query)):
        if r != '-':
            if pos is None:
                pos = ref_pos
            ref_pos += 1
    if pos is None:
        pos = 1  # should not happen

    # 4. Write BAM using pysam
    out_prefix = args.out
    unsorted_bam = out_prefix + ".unsorted.bam"
    sorted_bam = out_prefix + ".bam"

    # header
    header = {
        'HD': {'VN': '1.0'},
        'SQ': [{'SN': ref_id, 'LN': ref_len}]
    }

    with pysam.AlignmentFile(unsorted_bam, "wb", header=header) as outf:
        # create AlignedSegment
        seg = pysam.AlignedSegment()
        seg.query_name = query_id
        seg.flag = 0
        seg.reference_id = 0  # index of the only reference in header
        seg.reference_start = pos - 1  # 0-based
        seg.mapping_quality = 60
        seg.cigarstring = cigar
        seg.query_sequence = query_seq
        seg.query_qualities = None  # will be written as '*'
        # tags
        seg.set_tag('MD', md_tag, 'Z')
        seg.set_tag('NM', nm, 'i')
        seg.set_tag('AS', int(score), 'i')
        outf.write(seg)

    # sort and index
    pysam.sort("-o", sorted_bam, unsorted_bam)
    pysam.index(sorted_bam)
    os.remove(unsorted_bam)
    print(f"Sorted BAM and index written: {sorted_bam}, {sorted_bam}.bai")

    # 5. Extract ungapped alignment blocks
    blocks = list(alignment_blocks(aligned_ref, aligned_query))
    print(f"Number of alignment blocks: {len(blocks)}")

    # 6. Plot
    plot_file = f"{out_prefix}.plot.{args.plot_format}"
    plot_alignment(ref_id, ref_len, query_id, query_len, blocks, plot_file)

    # 7. Table
    table_file = f"{out_prefix}.segments.tsv"
    write_table(blocks, table_file, max_print=args.max_segments)

    print("Done.")


if __name__ == "__main__":
    main()
