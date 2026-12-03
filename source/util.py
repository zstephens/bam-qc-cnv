import bisect
import math
import os
import pysam
import numpy as np
import sys
import time

from collections import defaultdict
from scipy.ndimage import correlate1d


def exists_and_is_nonZero(fn):
    if os.path.isfile(fn):
        if os.path.getsize(fn) > 0:
            return True
    return False


def makedir(d):
    os.makedirs(d, exist_ok=True)


def rm(fn):
    if os.path.isfile(fn):
        os.remove(fn)


def strip_polymerase_coords(rn):
    return '/'.join(rn.split('/')[:-1])


def reads_2_cov(my_chr, readpos_list_all, out_dir, CONTIG_SIZES, WINDOW_SIZE, bed_regions):
    #
    if my_chr not in CONTIG_SIZES:
        print(' - skipping coverage computation for '+my_chr+'...')
        return None
    #
    cov = np.zeros(CONTIG_SIZES[my_chr], dtype='<i4')
    # collapse overlapping alignments
    for readpos_list in readpos_list_all:
        if len(readpos_list_all) == 0:
            continue
        found_overlaps = True
        while found_overlaps:
            found_overlaps = False
            for i in range(len(readpos_list)):
                for j in range(i+1,len(readpos_list)):
                    (x1, x2) = readpos_list[i]
                    (y1, y2) = readpos_list[j]
                    if x1 <= y2 and y1 <= x2:
                        found_overlaps = True
                        readpos_list[i] = (min([x1,y1]), max([x2,y2]))
                        del readpos_list[j]
                        break
                if found_overlaps:
                    break
        for rspan in readpos_list:
            cov[rspan[0]:rspan[1]] += 1
    # report coverage for specific bed regions
    bed_out = []
    if my_chr in bed_regions:
        for br in bed_regions[my_chr]:
            b1 = max(br[0],0)
            b2 = min(br[1],len(cov))
            if b2 - b1 <= 0 or len(cov[b1:b2]) == 0:
                bed_out.append([br, 0.0, 0.0, 0.0])
            else:
                bed_out.append([br, np.mean(cov[b1:b2]), np.median(cov[b1:b2]), np.std(cov[b1:b2])])
    # downsample
    if WINDOW_SIZE <= 1:
        return (cov, bed_out)
    out_cov = []
    for i in range(0,len(cov),WINDOW_SIZE):
        out_cov.append(np.mean(cov[i:i+WINDOW_SIZE]))
    cov = np.array(out_cov)
    return (cov, bed_out)


def compute_n50(readlens):
    sorted_lengths = np.sort(readlens)[::-1]
    cumulative_sum = np.cumsum(sorted_lengths)
    threshold = cumulative_sum[-1] * 0.5
    idx = np.searchsorted(cumulative_sum, threshold)
    return int(sorted_lengths[idx]) if idx < len(sorted_lengths) else None


def log_px(x, y, ux, uy, ox, oy):
    out = -0.5*np.log(2.0*np.pi*ox) - ((x-ux)*(x-ux))/(2*ox*ox) - 0.5*np.log(2.0*np.pi*oy) - ((y-uy)*(y-uy))/(2*oy*oy)
    return out


def n_windows(contig_length, window_size):
    """number of windows needed to tile a contig, including a trailing partial window"""
    return max(-(-int(contig_length) // int(window_size)), 1)


def window_index(pos, n_win, window_size):
    """window index for a coordinate, clamped to [0, n_win-1] (handles 1-based positions at the contig end)"""
    return min(max(int(pos) // window_size, 0), n_win - 1)


def fit_to_length(arr, length, axis=-1, fill_value=0.0):
    """pad (with fill_value) or trim arr along axis so it has the requested length"""
    arr = np.asarray(arr)
    current = arr.shape[axis]
    if current == length:
        return arr
    if current > length:
        return np.take(arr, range(length), axis=axis)
    pad_shape = list(arr.shape)
    pad_shape[axis] = length - current
    pad = np.full(pad_shape, fill_value, dtype=np.result_type(arr.dtype, np.asarray(fill_value).dtype))
    return np.concatenate((arr, pad), axis=axis)


def mask_windows(cov_windows, regions, window_size, buffer_windows=0, mask_value=-1.0):
    """
    set windowed coverage values overlapping any (start, end) region to mask_value, in place.
    buffer_windows extends each region by this many windows on either side.
    """
    for (r_start, r_end) in regions:
        if r_end <= r_start:
            continue
        # windows overlapping [r_start, r_end), then extended by buffer
        w1 = max(math.floor(r_start/window_size) - buffer_windows, 0)
        w2 = min(math.floor((r_end-1)/window_size) + buffer_windows, len(cov_windows)-1)
        if w1 <= w2:
            cov_windows[w1:w2+1] = mask_value
    return cov_windows


def _first_float(field):
    """first value of a (possibly comma-separated, possibly percent) VCF field, or None if missing"""
    val = field.split(',')[0].strip()
    if val in ('', '.'):
        return None
    try:
        if val.endswith('%'):
            return float(val[:-1]) / 100.0
        return float(val)
    except ValueError:
        return None


def get_allele_fraction(fmt_split, dat_split):
    """
    allele fraction of the (first) alt allele from a VCF sample column. tries, in order:
      AF   (Clair3, ClairS-TO, Mutect2, ...)
      VAF  (DeepVariant, ...)
      FREQ (VarScan, given as a percentage)
      AD   (alt / total read depth, GATK HaplotypeCaller, SVIM, ...)
    returns None if no usable value is present.
    """
    fmt_dat = dict(zip(fmt_split, dat_split))
    for key in ('AF', 'VAF', 'FREQ'):
        if key in fmt_dat:
            af = _first_float(fmt_dat[key])
            if af is not None:
                return min(max(af, 0.0), 1.0)
    if 'AD' in fmt_dat:
        try:
            depths = [int(n) for n in fmt_dat['AD'].split(',')]
        except ValueError:
            return None
        if len(depths) >= 2 and sum(depths) > 0:
            return depths[1] / sum(depths)
    return None


def get_read_counts(fmt_split, dat_split, af):
    """
    (ref reads, alt reads) for the first alt allele, from AD, or from DP * allele fraction if there is no AD.
    returns (-1, -1) if neither is present.
    """
    fmt_dat = dict(zip(fmt_split, dat_split))
    if 'AD' in fmt_dat:
        try:
            depths = [int(n) for n in fmt_dat['AD'].split(',')]
            if len(depths) >= 2:
                return depths[0], depths[1]
        except ValueError:
            pass
    if 'DP' in fmt_dat and af is not None:
        try:
            dp = int(fmt_dat['DP'])
            alt = int(round(af * dp))
            return dp - alt, alt
        except ValueError:
            pass
    return -1, -1


def get_genotype_quality(fmt_split, dat_split):
    """GQ as an int, or -1 if absent"""
    if 'GQ' in fmt_split:
        i = fmt_split.index('GQ')
        if i < len(dat_split):
            try:
                return int(float(dat_split[i]))
            except ValueError:
                pass
    return -1


def parse_genotype(gt_str):
    """returns 'hom_alt', 'het', 'hom_ref', or None (missing / no GT)"""
    if gt_str is None:
        return None
    alleles = [a for a in gt_str.replace('|', '/').split('/') if a != '']
    if not alleles or any(a == '.' for a in alleles):
        return None
    if all(a == '0' for a in alleles):
        return 'hom_ref'
    if len(set(alleles)) == 1:
        return 'hom_alt'
    return 'het'


def masked_window_spans(is_masked, window_size, contig_length):
    """(start, end) coordinates of each contiguous run of masked windows"""
    if not np.any(is_masked):
        return []
    padded = np.concatenate(([False], is_masked, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    run_starts, run_ends = edges[0::2], edges[1::2]
    return [(int(w1*window_size), int(min(w2*window_size, contig_length))) for w1, w2 in zip(run_starts, run_ends)]


def find_indices_in_range(sorted_list, lb, ub):
    start_idx = bisect.bisect_left(sorted_list, lb)
    end_idx = bisect.bisect_right(sorted_list, ub)
    return (start_idx, end_idx)


def merge_intervals_fast(intervals):
    if not intervals:
        return []
    merged = [intervals[0]]
    for current in intervals[1:]:
        last = merged[-1]
        if current[0] <= last[1]:  # overlap
            merged[-1] = (last[0], max(last[1], current[1]))
        else:
            merged.append(current)
    return merged


def windowed_cov_from_intervals(starts, ends, chr_length, window_size):
    """
    mean depth per window from [start, end) intervals.
    each interval adds its overlap length to every window it touches:
      - first and last window get the partial overlap
      - windows strictly in between are fully covered (W bases each), added via a window-level difference array
    windows strictly between first and last can never be the trailing partial window, so W is exact for them.
    """
    n_win = n_windows(chr_length, window_size)
    win_lens = np.full(n_win, window_size, dtype=np.float64)
    win_lens[-1] = chr_length - (n_win - 1) * window_size
    if len(starts) == 0:
        return np.zeros(n_win, dtype=np.float64)
    ws = starts // window_size
    we = (ends - 1) // window_size
    same = (ws == we)
    # intervals contained in a single window
    base_sum = np.bincount(ws[same], weights=(ends[same] - starts[same]), minlength=n_win).astype(np.float64)
    # intervals spanning multiple windows: partial first / last window
    s, e, w1, w2 = starts[~same], ends[~same], ws[~same], we[~same]
    base_sum += np.bincount(w1, weights=((w1 + 1) * window_size - s), minlength=n_win)
    base_sum += np.bincount(w2, weights=(e - w2 * window_size), minlength=n_win)
    # ... and fully covered windows in between
    full_diff = np.bincount(w1 + 1, minlength=n_win + 1)[:n_win+1].astype(np.int64)
    full_diff -= np.bincount(w2, minlength=n_win + 1)[:n_win+1]
    base_sum += np.cumsum(full_diff[:n_win]) * window_size
    return base_sum / win_lens


def region_cov_from_intervals(starts_sorted, ends_by_start, max_interval_len, r_start, r_end):
    """
    per-base depth across [r_start, r_end), using only the intervals that overlap it.
    starts_sorted / ends_by_start must be sorted by start.
    """
    i1 = np.searchsorted(starts_sorted, r_start - max_interval_len, side='left')
    i2 = np.searchsorted(starts_sorted, r_end, side='left')
    s = starts_sorted[i1:i2]
    e = ends_by_start[i1:i2]
    keep = e > r_start
    s = np.clip(s[keep], r_start, r_end) - r_start
    e = np.clip(e[keep], r_start, r_end) - r_start
    diff = np.zeros(r_end - r_start + 1, dtype=np.int64)
    np.add.at(diff, s, 1)
    np.add.at(diff, e, -1)
    return np.cumsum(diff[:-1])


def reads_2_cov_faster(my_chr, readpos_list_all, CONTIG_SIZES, WINDOW_SIZE, bed_regions):
    chr_length = CONTIG_SIZES[my_chr]

    # merge overlapping spans from the same read / zmw so they're only counted once
    starts = []
    ends = []
    for readpos_list in readpos_list_all:
        if not readpos_list:
            continue
        if len(readpos_list) == 1:
            merged = readpos_list
        else:
            readpos_list.sort()
            merged = merge_intervals_fast(readpos_list)
        for (start, end) in merged:
            start = max(0, start)
            end = min(chr_length, end)
            if start < end:
                starts.append(start)
                ends.append(end)
    starts = np.array(starts, dtype=np.int64)
    ends = np.array(ends, dtype=np.int64)

    bed_out = []
    if my_chr in bed_regions:
        sort_ind = np.argsort(starts, kind='stable')
        starts_sorted = starts[sort_ind]
        ends_by_start = ends[sort_ind]
        max_interval_len = int(np.max(ends - starts)) if len(starts) else 0
        for br in bed_regions[my_chr]:
            b1 = max(br[0], 0)
            b2 = min(br[1], chr_length)
            if b2 - b1 <= 0:
                # region is empty or falls entirely outside the contig: report it with zero coverage
                print(f' - warning: bed region {my_chr}:{br[0]}-{br[1]} ({br[2]}) does not overlap {my_chr} (length {chr_length}), reporting zero coverage')
                bed_out.append([my_chr, br[0], br[1], br[2], 0.0, 0.0, 0.0])
            else:
                region_cov = region_cov_from_intervals(starts_sorted, ends_by_start, max_interval_len, b1, b2)
                bed_out.append([my_chr, b1, b2, br[2], np.mean(region_cov), np.median(region_cov), np.std(region_cov)])

    # one value per window, the last window may be partial (averaged over its actual length)
    cov = windowed_cov_from_intervals(starts, ends, chr_length, max(WINDOW_SIZE, 1))

    return (cov, bed_out)


def count_q20_bases(query_qualities):
    """number of bases with base quality >= 20 (pysam returns qualities as an array.array of uint8)"""
    if query_qualities is None:
        return 0
    try:
        quals = np.frombuffer(query_qualities, dtype=np.uint8)
    except (TypeError, ValueError):
        quals = np.asarray(query_qualities, dtype=np.uint8)
    return int(np.count_nonzero(quals >= 20))


def baf_kde_matrix(var_pos, var_baf, n_win, window_size, num_baf_bins, std_baf_bins, std_pos_bp):
    """
    smoothed BAF density, shape (num_baf_bins, n_win), each non-empty column normalized to sum to 1.

    each variant contributes a 2D gaussian truncated at +/- 3 stds (at least 1 bin), centered at its
    (BAF bin, window). computed as a 2D histogram smoothed along each axis. gaussian normalization
    constants are omitted because they cancel in the column normalization.
    """
    std_pos = std_pos_bp / window_size
    pos_buff = max(int(std_pos*3), 1)
    baf_buff = max(int(std_baf_bins*3), 1)
    Z = np.zeros((num_baf_bins, n_win), dtype=np.float64)
    if len(var_pos) == 0:
        return Z
    # variant centers, as integer bins. BAF = 1.0 or a position at the very end of the contig can land one bin
    # past the edge, they still contribute to neighboring in-range bins (padding handles this, then gets cropped)
    v_baf = (np.asarray(var_baf, dtype=np.float64) * num_baf_bins).astype(np.int64)
    v_pos = (np.asarray(var_pos, dtype=np.float64) / window_size).astype(np.int64)
    keep = (v_baf >= -baf_buff) & (v_baf <= num_baf_bins + baf_buff) & (v_pos >= -pos_buff) & (v_pos <= n_win + pos_buff)
    v_baf = v_baf[keep] + baf_buff
    v_pos = v_pos[keep] + pos_buff
    H = np.zeros((num_baf_bins + 2*baf_buff + 1, n_win + 2*pos_buff + 1), dtype=np.float64)
    np.add.at(H, (v_baf, v_pos), 1.0)
    #
    k_baf = np.exp(-(np.arange(-baf_buff, baf_buff+1)**2) / (2.0*std_baf_bins*std_baf_bins))
    k_pos = np.exp(-(np.arange(-pos_buff, pos_buff+1)**2) / (2.0*std_pos*std_pos))
    H = correlate1d(H, k_baf, axis=0, mode='constant', cval=0.0)
    H = correlate1d(H, k_pos, axis=1, mode='constant', cval=0.0)
    Z = H[baf_buff:baf_buff+num_baf_bins, pos_buff:pos_buff+n_win]
    #
    col_sums = Z.sum(axis=0)
    nonzero = col_sums > 0.0
    Z[:, nonzero] /= col_sums[nonzero]
    return np.ascontiguousarray(Z)


def process_bam_coverage(IN_BAM, CONTIG_SIZES, WINDOW_SIZE, bed_regions, MIN_MAPQ, READ_MODE):
    read_lengths = []
    total_q20_bases = 0
    seen_reads = set()
    covdat_by_ref = {}
    all_bed_result = []

    samfile = pysam.AlignmentFile(IN_BAM, "rb")
    for ref_name in CONTIG_SIZES:
        if ref_name not in samfile.references:
            continue
        sys.stdout.write(f'Processing reads on {ref_name}...')
        sys.stdout.flush()
        tt = time.perf_counter()

        read_spans = defaultdict(list)
        for aln in samfile.fetch(contig=ref_name):
            if READ_MODE == 'clr':
                rnm = strip_polymerase_coords(aln.query_name)
            else:
                rnm = aln.query_name

            # count Q20 bases / read length in primary alignment only
            if rnm not in seen_reads and not(aln.is_supplementary) and not(aln.is_secondary):
                quals = aln.query_qualities
                if quals is not None:
                    total_q20_bases += count_q20_bases(quals)
                    template_len = aln.query_length
                    if READ_MODE == 'clr':
                        # extract template length from read name for CLR
                        try:
                            template_coords = aln.query_name.split('/')[-1].split('_')
                            template_len = int(template_coords[1]) - int(template_coords[0])
                        except (IndexError, ValueError):
                            pass
                    read_lengths.append(template_len)
                    seen_reads.add(rnm)

            if aln.mapping_quality < MIN_MAPQ:
                continue
            if aln.is_supplementary or aln.is_secondary:
                continue
            if aln.is_unmapped:
                continue

            start_pos = aln.reference_start
            end_pos = aln.reference_end
            if start_pos is not None and end_pos is not None:
                read_spans[rnm].append((start_pos, end_pos))

        alns_by_zmw = list(read_spans.values())
        if alns_by_zmw:
            (covdat_by_ref[ref_name], bed_results) = reads_2_cov_faster(ref_name, alns_by_zmw, CONTIG_SIZES, WINDOW_SIZE, bed_regions)
            all_bed_result.extend(bed_results)

        read_spans.clear()
        sys.stdout.write(f' ({int(time.perf_counter() - tt)} sec)\n')
        sys.stdout.flush()
    samfile.close()

    rlen_by_zmw = np.array(read_lengths, dtype=np.int64)

    qc_metrics = {'bases_q20':   total_q20_bases,
                  'total_reads': len(rlen_by_zmw),
                  'total_yield': int(np.sum(rlen_by_zmw))}

    if len(rlen_by_zmw) > 0:
        qc_metrics['readlength_mean'] = int(np.mean(rlen_by_zmw))
        qc_metrics['readlength_median'] = int(np.median(rlen_by_zmw))
        qc_metrics['readlength_n50'] = compute_n50(rlen_by_zmw)
    else:
        qc_metrics['readlength_mean'] = 0
        qc_metrics['readlength_median'] = 0
        qc_metrics['readlength_n50'] = 0

    return covdat_by_ref, all_bed_result, qc_metrics, rlen_by_zmw
