"""
allele-specific copy number calling from windowed coverage and het / hom variant calls.

model
-----
a segment with major:minor allele copies (total n = major + minor), in a sample of tumour purity p where the
reference coverage level r0 corresponds to K copies, is expected to have:

    log2 depth   r0 + log2((p*n + 2*(1-p)) / (p*K + 2*(1-p)))
    minor BAF    (p*minor + (1-p)) / (p*n + 2*(1-p))
    het ratio    ~1 (het calls at the genome-wide rate), or ~0 when the minor BAF is too low for hets to be called

every segment is scored against every state with a cost: the sum of squared z-scores of those three observations.
a segment that fits no clonal state is explained as a mix of two related states (a subclone at cell fraction f).

the hard part is the scale (which coverage level is how many copies), not the state assignment:
  - with an anchor (--renormalize: this region has c copies), K = c at the anchor's coverage level
  - otherwise each baseline K in BASELINES is tried at the most common coverage level, and the best-fitting one is
    taken, except that a doubled baseline (4 vs 2, 6 vs 3) always fits at least as well as the undoubled one, so it
    is only accepted if the doubling test supports it: the segments that need the doubled baseline must look like
    mixtures at exactly f = 0.5 under the undoubled one (a 50% subclone at K is indistinguishable from clonal at 2K)
  - purity is bounded (PURITY_RANGE): with no lower bound ~50% purity mimics a doubled genome

a segment's minor BAF is estimated from the ref / alt read counts of its het SNVs (GQ >= MIN_GQ): a mix of two
beta-binomials at m and 1 - m (either haplotype can carry the minor allele) plus a small outlier component, with the
overdispersion fitted per sample. because the counts say how much spread to expect at each site's depth, a balanced
segment reads ~0.5, not lower, and small imbalances (low-fraction subclonal gains) stay visible. without read counts
the allele fractions are fitted instead (fit_minor_baf), which reads balanced segments a little low.

steps (call_sample)
-------------------
1. bin coverage and variants (BIN_BP bins), segment each chromosome on depth, BAF and het ratio
2. optionally fit a coverage-vs-GC curve from within-segment residuals, remove it, and re-segment
3. evaluate baselines, choose the scale (K, reference level r0, purity)
4. re-scan each segment at FOCAL_BIN_BP for events shorter than the segmentation can see (e.g. a 1 Mb deletion). a
   focal piece is kept only if BAF / het ratio, not just depth, prefer a different state from its segment's
   (homozygous deletions excepted), so GC / mappability dips aren't called as focal events
5. call each segment: clonal state, subclonal mixture, or uncertain. a subclone is only called if BAF / het ratio
   support it too: depth alone has regional artifacts (GC) that BAF doesn't, so a subclone that only depth sees is
   reported as its parent state, marked uncertain, with the subclone in the note

the normal cells' copy number is 2, except chrX (1) and chrY (1) in males and chrY (0, not called) in females.
sex is taken from chrY coverage.
"""
import itertools

import numpy as np
from scipy.stats import betabinom

from source.util import fit_to_length

BIN_BP          = 500000    # segmentation bin size (bam-qc-cnv.py -wc)
MIN_BIN_VARS    = 20        # variants needed in a bin for its BAF / het fraction to be used for segmentation
MIN_BIN_USABLE  = 0.5       # fraction of a bin's coverage windows that must be unmasked
MIN_SEG_BINS    = 6         # shortest segment, in bins
SEG_PENALTY     = 12.0      # binary segmentation splits when the gain exceeds SEG_PENALTY * log(number of bins)
MIN_SEG_HETS    = 50        # hets needed to estimate a segment's minor BAF
MIN_GQ          = 10        # het / hom calls used for calling: SNVs with at least this GQ (bam-qc-cnv.py -cq).
                            # indel allele fractions are biased toward the reference, and low-GQ hets are mostly noise
BB_RHO_GRID     = (0.001, 0.0025, 0.005, 0.0075, 0.01, 0.02)  # beta-binomial overdispersion, chosen per sample
BB_OUTLIER      = 0.02      # fraction of het sites whose read counts are noise (uniform allele fraction)
BB_DEFAULT_RHO  = 0.0025
MIN_RHO_HETS    = 2000      # segments with at least this many hets are used to estimate the overdispersion
MAX_RHO_HETS    = 20000     # ... subsampled to this many
MIN_COUNTED     = 0.9       # read-count BAF is used when at least this fraction of a segment's hets have counts
MINOR_GRID      = np.arange(0.02, 0.5001, 0.0025)
MIN_FIT_MB      = 5.0       # shorter segments are called, but don't vote on baseline / purity
FOCAL_BIN_BP    = 100000    # focal pass: segments are re-scanned at this resolution for events shorter than MIN_SEG_BINS
FOCAL_MIN_BINS  = 5         # shortest focal event, in focal bins
FOCAL_PENALTY   = 20.0      # stricter than SEG_PENALTY: fine bins are noisier, and only clear events are wanted
FOCAL_MIN_VARS  = 10        # variants needed in a focal bin for its het fraction to be used
LOG2_FLOOR      = -4.0      # zero-coverage windows are clipped to this

MAX_FIT_CN      = 8         # highest total copy number in the state lattice
HIGH_CN         = 7         # totals at or above this are reported as '7+'
BASELINES       = (2, 3, 4, 6)
PURITY_RANGE    = (0.75, 1.0)
REF_SHIFT       = 0.06      # the reference coverage level is refined within +/- this (log2)

SYS_LOG2        = 0.05      # systematic segment depth error (added in quadrature to the sampling error)
SYS_BAF         = 0.03      # same, for minor BAF
IMBALANCED_BAF  = 0.25      # expected minor BAF at or below this gets a wider tolerance, because low-VAF hets are
IMBALANCED_SD_X = 1.5       # under-called, which pulls the measured minor BAF up
LOH_BAF         = 0.12      # expected minor BAF below this: LOH-like, scored on the het ratio only
SD_HET          = 0.2
LOH_HET, SD_LOH_HET = 0.15, 0.25
MAX_COST        = 9.0       # a segment fits a state if its cost is below this (~3 sd)
COST_CAP        = 25.0      # per-segment cost cap when fitting the scale
MIX_MAX_STEP    = 2         # a subclone differs from its parent by at most this many allele copies
MIX_STEP_PENALTY = 2.0      # cost added per allele copy beyond the first
MIX_FRACTIONS   = np.arange(0.05, 0.951, 0.01)
DEPTH_ONLY_GAIN = 4.0       # a subclone whose BAF / het ratio improve the fit by less than this is not called (depth-only)
DOUBLING_SD     = 0.04
DOUBLING_LLR    = 4.0
MIN_LOWER_PCT   = 60.0      # the doubling test is only run if the undoubled baseline explains this much of the genome
GC_MIN_ACGT     = 0.9       # windows with fewer called bases than this get no GC value

STATES = np.array([(n - b, b) for n in range(MAX_FIT_CN + 1) for b in range(n // 2 + 1)])   # (major, minor)


def _mixture_table():
    """every mix of two related states: (index of state 1, index of state 2, fraction of state 2)"""
    rows = []
    for i, j in itertools.combinations(range(len(STATES)), 2):
        (a1, b1), (a2, b2) = STATES[i], STATES[j]
        if a1 + b1 == 0 or a2 + b2 == 0 or abs(a1 - a2) + abs(b1 - b2) > MIX_MAX_STEP:
            continue
        rows.extend((i, j, f) for f in MIX_FRACTIONS)
    return np.array(rows)


MIXTURES = _mixture_table()


def state_label(i):
    return f'{STATES[i][0]}:{STATES[i][1]}'


# ---------------------------------------------------------------- binning and segmentation

def mad_sd(x):
    """robust sd of a series from its first differences"""
    d = np.diff(x[np.isfinite(x)])
    return 1.4826 * np.median(np.abs(d)) / np.sqrt(2) if len(d) else np.nan


def bin_sample(log2_by_chr, het_by_chr, hom_by_chr, window_size, bin_bp):
    """per chromosome: bin start / end (bp), median log2, mean |BAF - 0.5| of hets, het / (het + hom)"""
    bw = max(int(round(bin_bp / window_size)), 1)
    bins = {}
    for c, l2 in log2_by_chr.items():
        hp, ha = het_by_chr[c][0], het_by_chr[c][1]
        mp = hom_by_chr[c][0]
        rows = []
        for s in range(0, len(l2), bw):
            e = min(s + bw, len(l2))
            v = l2[s:e]
            v = v[np.isfinite(v)]
            if len(v) < MIN_BIN_USABLE * (e - s):
                continue
            j0, j1 = np.searchsorted(hp, s * window_size), np.searchsorted(hp, e * window_size)
            k0, k1 = np.searchsorted(mp, s * window_size), np.searchsorted(mp, e * window_size)
            n_var = (j1 - j0) + (k1 - k0)
            baf_dev = np.mean(np.abs(ha[j0:j1] - 0.5)) if j1 - j0 >= MIN_BIN_VARS else np.nan
            het_frac = (j1 - j0) / n_var if n_var >= MIN_BIN_VARS else np.nan
            rows.append((s * window_size, e * window_size, np.median(v), baf_dev, het_frac))
        bins[c] = np.array(rows).reshape(-1, 5)
    return bins


def reference_het_fraction(bins, fit_chroms):
    """genome-wide het / (het + hom) of heterozygous regions (LOH bins are left out so they don't drag it down)"""
    fr = np.concatenate([bins[c][:, 4] for c in fit_chroms if c in bins])
    fr = fr[np.isfinite(fr)]
    if len(fr) == 0:
        return np.nan
    return np.median(fr[fr > 0.5 * np.median(fr)])


def bin_noise(bins, fit_chroms):
    """sample-wide bin-to-bin noise of log2, BAF deviation and het fraction"""
    return [np.nanmedian([mad_sd(bins[c][:, k]) for c in fit_chroms if c in bins and len(bins[c]) > 2]) for k in (2, 3, 4)]


def binary_segmentation(X, min_len=MIN_SEG_BINS, penalty=SEG_PENALTY):
    """breakpoints of standardized multivariate data (rows = bins)"""
    n = len(X)
    pen = penalty * np.log(max(n, 2))
    bps, stack = [], [(0, n)]
    while stack:
        a, b = stack.pop()
        m = b - a
        if m < 2 * min_len:
            continue
        cs = np.cumsum(X[a:b], axis=0)
        i = np.arange(min_len, m - min_len + 1)
        left = cs[i - 1] / i[:, None]
        right = (cs[-1] - cs[i - 1]) / (m - i)[:, None]
        gain = (i * (m - i) / m) * np.sum((left - right) ** 2, axis=1)
        k = int(np.argmax(gain))
        if gain[k] > pen:
            cut = a + int(i[k])
            bps.append(cut)
            stack += [(a, cut), (cut, b)]
    return sorted(bps)


def fit_minor_baf(af):
    """minor BAF of a segment from allele fractions only (used when the VCF has no read counts): symmetric
    two-gaussian mixture at 0.5 -/+ A, fit by grid search on a histogram"""
    af = af[(af > 0.02) & (af < 0.98)]
    if len(af) < MIN_SEG_HETS:
        return np.nan
    counts, edges = np.histogram(af, bins=192, range=(0.02, 0.98))
    x = 0.5 * (edges[:-1] + edges[1:])
    A = np.arange(0, 0.40, 0.0025)[:, None, None]
    sd = np.array([0.05, 0.065, 0.08, 0.095, 0.11, 0.13])[None, :, None]
    dens = (np.exp(-0.5 * ((x - 0.5 + A) / sd) ** 2) + np.exp(-0.5 * ((x - 0.5 - A) / sd) ** 2)) / sd
    ll = np.sum(counts * np.log(dens + 1e-300), axis=-1)
    return 0.5 - A[np.unravel_index(np.argmax(ll), ll.shape)[0], 0, 0]


SEX_CHROMS = {'chrX': 'X', 'X': 'X', 'chrY': 'Y', 'Y': 'Y'}


def select_sites(het, het_info, hom, hom_info, min_gq):
    """keep SNV calls with GQ >= min_gq (or no GQ). returns het as rows (pos, af, ref count, alt count), hom as (pos, af)"""
    def keep(info, row_gq, row_snv):
        if info.shape[1] == 0:
            return np.zeros(0, bool)
        gq = info[row_gq]
        return (info[row_snv] == 1) & ((gq >= min_gq) | (gq < 0))
    k = keep(het_info, 2, 3)
    het = np.vstack([het[:2, k], het_info[:2, k]]) if het.shape[1] else np.zeros((4, 0))
    hom = hom[:, keep(hom_info, 0, 1)] if hom.shape[1] else np.zeros((2, 0))
    return het, hom


def site_loglik(alt, depth, m, rho):
    """log-likelihood of alt read counts at het sites with minor allele fraction m (either allele can be the minor one),
    beta-binomial with overdispersion rho, plus a small uniform outlier component. rows = sites, columns = values of m"""
    m = np.atleast_1d(m)[None, :]
    a, d = alt[:, None], depth[:, None]
    x, y = m * (1 - rho) / rho, (1 - m) * (1 - rho) / rho
    het = np.logaddexp(betabinom.logpmf(a, d, x, y), betabinom.logpmf(a, d, y, x)) - np.log(2)
    return np.logaddexp(np.log(1 - BB_OUTLIER) + het, np.log(BB_OUTLIER) - np.log(d + 1))


def count_pairs(ref, alt):
    """unique (alt, depth) pairs and how often each occurs (the likelihood only depends on these)"""
    d = ref + alt
    ok = (d > 0) & (ref >= 0) & (alt >= 0)
    pairs, w = np.unique(np.stack([alt[ok], d[ok]]).astype(np.int64), axis=1, return_counts=True)
    return pairs[0], pairs[1], w


def minor_baf_loglik(ref, alt, rho):
    a, d, w = count_pairs(ref, alt)
    return np.sum(w[:, None] * site_loglik(a, d, MINOR_GRID, rho), axis=0)


def fit_minor_baf_counts(ref, alt, rho):
    """minor BAF of a segment from read counts: maximum likelihood over MINOR_GRID"""
    if np.sum(ref + alt > 0) < MIN_SEG_HETS:
        return np.nan
    return MINOR_GRID[int(np.argmax(minor_baf_loglik(ref, alt, rho)))]


def estimate_rho(seg, het_by_chr, fit_chroms):
    """overdispersion that best explains the read counts of the larger autosomal segments, each with its own minor BAF"""
    rng = np.random.default_rng(0)
    data = []
    for k in np.flatnonzero(np.isin(seg['chr'], fit_chroms) & (seg['nhet'] >= MIN_RHO_HETS)):
        h = het_by_chr[seg['chr'][k]][:, seg['het_start'][k]:seg['het_end'][k]]
        h = h[:, rng.choice(h.shape[1], min(h.shape[1], MAX_RHO_HETS), replace=False)]
        data.append(count_pairs(h[2], h[3]))
    if not data:
        return BB_DEFAULT_RHO
    total = [sum(np.max(np.sum(w[:, None] * site_loglik(a, d, MINOR_GRID, rho), axis=0)) for a, d, w in data) for rho in BB_RHO_GRID]
    return BB_RHO_GRID[int(np.argmax(total))]


def interval_minor_baf(c, j0, j1, het_by_chr, rho):
    """(minor BAF, whether it came from read counts) for hets j0:j1 of chromosome c"""
    if SEX_CHROMS.get(c) == 'Y':   # chrY "het" calls are mapping artifacts
        return np.nan, False
    h = het_by_chr[c][:, j0:j1]
    counted = h.shape[1] > 0 and np.mean(h[2] + h[3] > 0) >= MIN_COUNTED
    return (fit_minor_baf_counts(h[2], h[3], rho) if counted else fit_minor_baf(h[1])), counted


def add_minor_baf(seg, het_by_chr, rho):
    """minor BAF per segment: from read counts when the hets have them, otherwise from allele fractions"""
    res = [interval_minor_baf(c, j0, j1, het_by_chr, rho) for c, j0, j1 in zip(seg['chr'], seg['het_start'], seg['het_end'])]
    seg['minor_baf'] = np.array([r[0] for r in res])
    return np.mean([r[1] for r in res]) if res else 0.0


def infer_sex(log2_by_chr):
    """male if chrY has coverage (more than ~1/6 of the autosomal level), female if it has (almost) none, else unknown"""
    y = [v for c, v in log2_by_chr.items() if SEX_CHROMS.get(c) == 'Y']
    if not y:
        return 'unknown'
    v = y[0][np.isfinite(y[0])]
    if len(v) < 100:
        return 'unknown'
    return 'male' if np.median(v) > -2.5 else 'female'


def normal_copy_number(c, sex):
    kind = SEX_CHROMS.get(c)
    if kind == 'X':
        return 1 if sex == 'male' else 2
    if kind == 'Y':
        return 1 if sex == 'male' else 0
    return 2


def summarize_interval(c, s, e, ctx):
    """one segment row for chr c, [s, e): median depth, its expected error, het ratio and the index range of its hets"""
    W = ctx['window_size']
    v = ctx['log2'][c][s // W:e // W]
    v = v[np.isfinite(v)]
    hp, mp = ctx['het'][c][0], ctx['hom'][c][0]
    j0, j1 = np.searchsorted(hp, s), np.searchsorted(hp, e)
    k0, k1 = np.searchsorted(mp, s), np.searchsorted(mp, e)
    n_var = (j1 - j0) + (k1 - k0)
    nb = (e - s) / ctx['bin_bp']
    allelic = SEX_CHROMS.get(c) != 'Y'   # chrY "het" calls are mapping artifacts
    return dict(chr=c, start=s, end=e, mb=(e - s) / 1e6, nbins=nb, normal_cn=normal_copy_number(c, ctx['sex']),
                log2=np.median(v) if len(v) else np.nan,
                sd_log2=np.sqrt(SYS_LOG2 ** 2 + ctx['bin_sd'] ** 2 / nb),   # sampling error shrinks with length
                het_ratio=(j1 - j0) / n_var / ctx['ref_het'] if allelic and n_var >= MIN_BIN_VARS else np.nan,
                nhet=j1 - j0, het_start=j0, het_end=j1, focal=False)


def rows_to_seg(rows):
    return {k: np.array([r[k] for r in rows]) for k in rows[0]} if rows else {}


def seg_rows(seg):
    return [{k: v[i] for k, v in seg.items()} for i in range(len(seg['chr']))]


def segment_sample(log2_by_chr, het_by_chr, hom_by_chr, window_size, fit_chroms, bin_bp, sex='unknown'):
    """segments as a dict of column arrays (minor BAF is added later, by add_minor_baf), and the context
    (data, noise, reference het fraction) needed to summarize other intervals the same way"""
    bins = bin_sample(log2_by_chr, het_by_chr, hom_by_chr, window_size, bin_bp)
    noise = bin_noise(bins, fit_chroms)
    ctx = dict(log2=log2_by_chr, het=het_by_chr, hom=hom_by_chr, window_size=window_size, bin_bp=bin_bp, sex=sex,
               ref_het=reference_het_fraction(bins, fit_chroms), bin_sd=noise[0])
    floors = (0.03, 0.01, 0.05)
    rows = []
    for c, B in bins.items():
        if len(B) == 0:
            continue
        z = []
        for k, sd, floor in zip((2, 3, 4), noise, floors):
            x = B[:, k].copy()
            fill = np.nanmedian(x) if np.any(np.isfinite(x)) else 0.0
            x[~np.isfinite(x)] = fill
            z.append(x / max(sd if np.isfinite(sd) else floor, floor))
        edges = [0] + binary_segmentation(np.column_stack(z)) + [len(B)]
        rows += [summarize_interval(c, int(B[a, 0]), int(B[b - 1, 1]), ctx) for a, b in zip(edges[:-1], edges[1:])]
    return rows_to_seg(rows), ctx


def focal_pieces(r, ctx):
    """split segment r into pieces by binary segmentation of FOCAL_BIN_BP bins on depth and het fraction"""
    c, s, e, W = r['chr'], int(r['start']), int(r['end']), ctx['window_size']
    bw = max(int(round(FOCAL_BIN_BP / W)), 1)
    l2, hp, mp = ctx['log2'][c], ctx['het'][c][0], ctx['hom'][c][0]
    B = []
    for w0 in range(s // W, e // W, bw):
        w1 = min(w0 + bw, e // W)
        v = l2[w0:w1]
        v = v[np.isfinite(v)]
        if len(v) < MIN_BIN_USABLE * (w1 - w0):
            continue
        nh = np.searchsorted(hp, w1 * W) - np.searchsorted(hp, w0 * W)
        nm = np.searchsorted(mp, w1 * W) - np.searchsorted(mp, w0 * W)
        B.append((w0 * W, w1 * W, np.median(v), nh / (nh + nm) if nh + nm >= FOCAL_MIN_VARS else np.nan))
    if len(B) < 2 * FOCAL_MIN_BINS:
        return [(s, e)]
    B = np.array(B)
    z = []
    for k, floor in ((2, 0.03), (3, 0.05)):
        x = B[:, k].copy()
        x[~np.isfinite(x)] = np.nanmedian(x) if np.any(np.isfinite(x)) else 0.0
        sd = mad_sd(x)
        z.append(x / max(sd if np.isfinite(sd) else floor, floor))
    edges = [0] + binary_segmentation(np.column_stack(z), FOCAL_MIN_BINS, FOCAL_PENALTY) + [len(B)]
    cuts = [s] + [int(B[i, 0]) for i in edges[1:-1]] + [e]
    return list(zip(cuts[:-1], cuts[1:]))


def add_focal_events(seg, ctx, model, rho):
    """split out events shorter than the segmentation can see. a piece is kept only if it fits a clonal state other than
    its segment's, and BAF / het ratio prefer that state too (a homozygous deletion needs depth only): a depth dip from
    GC or mappability leaves the alleles unchanged, so it can't pass"""
    rows = seg_rows(seg)
    parent = clonal_costs(seg, model).argmin(axis=1)
    out, n_focal = [], 0
    for k, r in enumerate(rows):
        cuts = []
        if r['end'] - r['start'] >= 2 * FOCAL_MIN_BINS * FOCAL_BIN_BP:
            for a, b in focal_pieces(r, ctx):
                if b - a >= MIN_SEG_BINS * ctx['bin_bp'] or (a, b) == (r['start'], r['end']):
                    continue
                cand = summarize_interval(r['chr'], a, b, ctx)
                cand['minor_baf'] = interval_minor_baf(r['chr'], cand['het_start'], cand['het_end'], ctx['het'], rho)[0]
                depth, allelic = clonal_costs(rows_to_seg([cand]), model, split=True)
                total = depth[0] + allelic[0]
                f = int(np.argmin(total))
                if f == parent[k] or total[f] >= MAX_COST:
                    continue
                if STATES[f].sum() == 0 or allelic[0, parent[k]] - allelic[0, f] >= DEPTH_ONLY_GAIN:
                    cuts.append((a, b))
        if not cuts:
            out.append(r)
            continue
        bounds = sorted({int(r['start']), int(r['end'])} | {x for ab in cuts for x in ab})
        for a, b in zip(bounds[:-1], bounds[1:]):
            row = summarize_interval(r['chr'], a, b, ctx)
            row['minor_baf'] = interval_minor_baf(r['chr'], row['het_start'], row['het_end'], ctx['het'], rho)[0]
            row['focal'] = (a, b) in cuts
            out.append(row)
        n_focal += len(cuts)
    return rows_to_seg(out), n_focal


# ---------------------------------------------------------------- GC correction (optional)

def load_gc(npz_path, window_size, n_windows_by_chr):
    """per-window GC fraction from get_gc_from_fasta.py output; NaN where the window is mostly N"""
    G = np.load(npz_path)
    if int(G['window_size']) != window_size:
        raise ValueError(f'GC npz window size ({int(G["window_size"])}) does not match coverage window size ({window_size})')
    gc_by_chr = {}
    for c, n in n_windows_by_chr.items():
        if f'gc_{c}' not in G.files:
            continue
        gc = fit_to_length(G[f'gc_{c}'].astype(float), n, fill_value=np.nan)
        acgt = fit_to_length(G[f'acgt_{c}'].astype(float), n, fill_value=0.0)
        gc[acgt < GC_MIN_ACGT] = np.nan
        gc_by_chr[c] = gc
    if not gc_by_chr:
        raise ValueError('GC npz has no contigs in common with the coverage data')
    return gc_by_chr


def gc_curve(log2_by_chr, gc_by_chr, seg, window_size, fit_chroms):
    """median coverage residual (window log2 minus its segment's log2) in GC quantile bins: (gc, residual) arrays.
    residuals within segments are free of copy-number changes, so the curve only captures the GC effect"""
    res, gc = [], []
    for c in fit_chroms:
        if c not in gc_by_chr or c not in log2_by_chr:
            continue
        l2 = log2_by_chr[c]
        seg_l2 = np.full(len(l2), np.nan)
        for s, e, v in zip(seg['start'][seg['chr'] == c], seg['end'][seg['chr'] == c], seg['log2'][seg['chr'] == c]):
            seg_l2[s // window_size:e // window_size] = v
        r = l2 - seg_l2
        ok = np.isfinite(r) & np.isfinite(gc_by_chr[c]) & (l2 > LOG2_FLOOR)
        res.append(r[ok])
        gc.append(gc_by_chr[c][ok])
    res, gc = np.concatenate(res), np.concatenate(gc)
    q = np.quantile(gc, np.linspace(0.005, 0.995, 41))
    mids, meds = [], []
    for a, b in zip(q[:-1], q[1:]):
        m = (gc >= a) & (gc < b)
        if np.sum(m) >= 100:
            mids.append(np.median(gc[m]))
            meds.append(np.median(res[m]))
    return np.array(mids), np.array(meds)


def apply_gc(log2_by_chr, gc_by_chr, curve):
    """subtract the GC curve; windows without a GC value are masked, contigs without GC data are left as they are"""
    out = {}
    for c, l2 in log2_by_chr.items():
        if c in gc_by_chr:
            gc = gc_by_chr[c]
            out[c] = np.where(np.isfinite(gc), l2 - np.interp(np.nan_to_num(gc), *curve), np.nan)
        else:
            out[c] = l2
    return out


# ---------------------------------------------------------------- forward model and costs

def expected(n, b, p, K, N=2):
    """expected log2 depth (relative to the reference level, which has K copies) and minor BAF.
    N is the copy number of the normal cells: 2, except 1 for chrX / chrY in males and 0 for chrY in females"""
    N = np.asarray(N, float)
    denom = p * np.asarray(n, float) + N * (1 - p)
    log2 = np.log2(np.maximum(denom / (p * K + 2 * (1 - p)), 2.0 ** LOG2_FLOOR))
    baf = (p * np.asarray(b, float) + (N == 2) * (1 - p)) / np.maximum(denom, 1e-9)
    return log2, baf


def cost_matrix(seg, n, b, model, split=False):
    """cost of every segment (rows) against every candidate (n total, b minor) (columns).
    split=True returns the depth part and the allelic (BAF + het ratio) part separately"""
    l2e, me = expected(n[None, :], b[None, :], model['p'], model['K'], seg['normal_cn'][:, None])
    l2e = np.maximum(model['r0'] + l2e, LOG2_FLOOR)   # observed depth is clipped at the same floor
    depth_cost = ((seg['log2'][:, None] - l2e) / seg['sd_log2'][:, None]) ** 2
    loh = me < LOH_BAF
    het = seg['het_ratio'][:, None]
    het_cost = np.where(loh, ((np.minimum(het, 0.9) - LOH_HET) / SD_LOH_HET) ** 2, ((het - 1.0) / SD_HET) ** 2)
    sd_b = np.where(me <= IMBALANCED_BAF, IMBALANCED_SD_X * SYS_BAF, SYS_BAF)
    baf_cost = np.where(loh, 0.0, ((seg['minor_baf'][:, None] - me) / sd_b) ** 2)
    allelic_cost = np.nan_to_num(het_cost) + np.nan_to_num(baf_cost)
    return (depth_cost, allelic_cost) if split else depth_cost + allelic_cost


def clonal_costs(seg, model, split=False):
    return cost_matrix(seg, STATES.sum(1), STATES[:, 1], model, split)


def mixture_costs(seg, model, split=False):
    i, j, f = MIXTURES[:, 0].astype(int), MIXTURES[:, 1].astype(int), MIXTURES[:, 2]
    n = (1 - f) * STATES[i].sum(1) + f * STATES[j].sum(1)
    b = (1 - f) * STATES[i, 1] + f * STATES[j, 1]
    step = np.abs(STATES[i] - STATES[j]).sum(1)
    depth_cost, allelic_cost = cost_matrix(seg, n, b, model, split=True)
    depth_cost = depth_cost + MIX_STEP_PENALTY * (step - 1)[None, :]   # prefer the smallest change that explains the data
    return (depth_cost, allelic_cost) if split else depth_cost + allelic_cost


# ---------------------------------------------------------------- scale: baseline, reference level, purity

def subset(seg, mask):
    return {k: v[mask] for k, v in seg.items()}


def dominant_level(seg):
    """the log2 level covering the most Mb (within +/- 0.06)"""
    grid = np.arange(-1.5, 1.5, 0.01)
    return grid[int(np.argmax([seg['mb'][np.abs(seg['log2'] - g) < 0.06].sum() for g in grid]))]


def fit_scale(fit, K, r0_center, purity_range):
    """best reference level and purity for baseline K: lowest Mb-weighted cost of the best clonal state per segment.
    costs are capped, so a few segments that fit nothing (subclones, artifacts) can't drag the scale around"""
    best = None
    for r0 in r0_center + np.arange(-REF_SHIFT, REF_SHIFT + 1e-9, 0.01):
        for p in np.arange(purity_range[0], purity_range[1] + 1e-9, 0.01):
            model = dict(K=K, r0=r0, p=p)
            c = clonal_costs(fit, model).min(axis=1)
            score = np.sum(fit['mb'] * np.minimum(c, COST_CAP)) / fit['mb'].sum()
            if best is None or score < best[0]:
                best = (score, model, c < MAX_COST)
    _, model, ok = best
    calls = clonal_costs(fit, model).argmin(axis=1)
    return dict(model=model, ok=ok, pct=100 * fit['mb'][ok].sum() / fit['mb'].sum(),
                ploidy=np.sum(STATES[calls].sum(1) * fit['mb']) / fit['mb'].sum())


def doubling_test(fit, lo, hi):
    """segments clonal at the doubled baseline but not the undoubled one, and their mixture fractions at the lower"""
    need = np.flatnonzero(hi['ok'] & ~lo['ok'])
    if len(need) == 0:
        return dict(need=need, fractions=np.array([]), llr=-np.inf, supports=False)
    mc = mixture_costs(subset(fit, need), lo['model'])
    fr = MIXTURES[mc.argmin(axis=1), 2]
    fr = np.minimum(fr, 1 - fr)   # a mix at f is the same as the reverse mix at 1 - f
    llr = np.sum(-0.5 * ((fr - 0.5) / DOUBLING_SD) ** 2 - np.log(DOUBLING_SD * np.sqrt(2 * np.pi)) - np.log(1 / 0.9))
    return dict(need=need, fractions=fr, llr=llr, supports=llr > DOUBLING_LLR)


def choose_baseline(fit, purity_range):
    """evaluate every baseline; take the best fit, stepping down from a doubled baseline unless the doubling test supports it"""
    r0 = dominant_level(fit)
    fits = {K: fit_scale(fit, K, r0, purity_range) for K in BASELINES}
    best = max(BASELINES, key=lambda K: (round(fits[K]['pct'], 1), -K))
    tests = {}
    while best % 2 == 0 and best // 2 in fits and fits[best // 2]['pct'] >= MIN_LOWER_PCT:
        lo = best // 2
        tests[(lo, best)] = doubling_test(fit, fits[lo], fits[best])
        if tests[(lo, best)]['supports']:
            break
        best = lo
    return best, fits, tests


# ---------------------------------------------------------------- calling

def parent_first(a, b, K):
    """True if state a, not b, is the parent (the state the subclone came from). a cell that has lost every copy of one
    allele can't get it back, so an LOH state (minor 0) is never the parent of a heterozygous one. otherwise the parent
    is the state closer to the baseline K, and on a tie the more heterozygous one"""
    if (STATES[a, 1] == 0) != (STATES[b, 1] == 0):
        return STATES[a, 1] > 0
    da, db = abs(STATES[a].sum() - K), abs(STATES[b].sum() - K)
    return (da, -STATES[a, 1]) < (db, -STATES[b, 1])


def baf_can_see(parent, sub, f, model, N):
    """would BAF / het ratio look different if this subclone were real? (no for e.g. 2:0 -> 1:0, 2:2 -> 3:3)"""
    n_p, b_p = STATES[parent].sum(), STATES[parent, 1]
    n_m, b_m = (1 - f) * n_p + f * STATES[sub].sum(), (1 - f) * b_p + f * STATES[sub, 1]
    me_p = expected(n_p, b_p, model['p'], model['K'], N)[1]
    me_m = expected(n_m, b_m, model['p'], model['K'], N)[1]
    if (me_p < LOH_BAF) != (me_m < LOH_BAF):
        return True
    sd = IMBALANCED_SD_X * SYS_BAF if me_m <= IMBALANCED_BAF else SYS_BAF
    return abs(me_p - me_m) >= 2 * sd and min(me_p, me_m) >= LOH_BAF


def average_copies(call):
    """total and minor copies averaged over cells (the subclone's fraction plus the parent in the rest)"""
    n, b = STATES[call['state']].sum() * call['fraction'], STATES[call['state'], 1] * call['fraction']
    if call['parent'] is not None:
        n += STATES[call['parent']].sum() * (1 - call['fraction'])
        b += STATES[call['parent'], 1] * (1 - call['fraction'])
    return n, b


def call_segments(seg, model):
    """one call per segment: clonal state, subclonal mix (parent + subclone at a cell fraction), or uncertain"""
    cc_depth, cc_allelic = clonal_costs(seg, model, split=True)
    mc_depth, mc_allelic = mixture_costs(seg, model, split=True)
    cc, mc = cc_depth + cc_allelic, mc_depth + mc_allelic
    calls = []
    for k in range(len(seg['chr'])):
        order = np.argsort(cc[k])
        i, cost = order[0], cc[k, order[0]]
        call = dict(state=i, parent=None, fraction=1.0, cost=cost, margin=cc[k, order[1]] - cost, depth_only=None)
        if cost < MAX_COST:
            call['clonality'] = 'clonal'
        else:
            m = int(np.argmin(mc[k]))
            if mc[k, m] < MAX_COST:
                s1, s2, f = int(MIXTURES[m, 0]), int(MIXTURES[m, 1]), MIXTURES[m, 2]
                if parent_first(s2, s1, model['K']):
                    s1, s2, f = s2, s1, 1 - f
                call.update(state=s2, parent=s1, fraction=f, cost=mc[k, m], margin=cost - mc[k, m], clonality='subclonal')
                # if BAF / het ratio don't improve on the parent alone, only depth supports the subclone, and depth has
                # regional artifacts (e.g. GC) that BAF doesn't: keep the parent state, flagged uncertain
                if cc_allelic[k, s1] - mc_allelic[k, m] < DEPTH_ONLY_GAIN:
                    call.update(state=s1, parent=None, fraction=1.0, cost=cc[k, s1], clonality='uncertain',
                                depth_only=(s2, f, baf_can_see(s1, s2, f, model, seg['normal_cn'][k])))
            else:
                call['clonality'] = 'uncertain'
        N = seg['normal_cn'][k]
        high_log2 = model['r0'] + expected(HIGH_CN, 0, model['p'], model['K'], N)[0]
        call['high'] = STATES[call['state']].sum() >= HIGH_CN or seg['log2'][k] >= high_log2
        call['total_eff'], call['minor_eff'] = average_copies(call)
        call['expected_log2'] = max(model['r0'] + expected(call['total_eff'], call['minor_eff'], model['p'], model['K'], N)[0], LOG2_FLOOR)
        calls.append(call)
    return calls


def merge_calls(seg, calls):
    """join adjacent segments (no gap) that got the same clonal call"""
    rows = []
    for k, c in enumerate(calls):
        r = dict(chr=seg['chr'][k], start=int(seg['start'][k]), end=int(seg['end'][k]), log2=seg['log2'][k],
                 minor_baf=seg['minor_baf'][k], het_ratio=seg['het_ratio'][k], nhet=int(seg['nhet'][k]), nbins=seg['nbins'][k],
                 focal=bool(seg['focal'][k]), **c)
        p = rows[-1] if rows else None
        if (p is not None and p['chr'] == r['chr'] and p['end'] == r['start'] and p['clonality'] == r['clonality'] == 'clonal'
                and p['state'] == r['state'] and p['high'] == r['high'] and not p['focal'] and not r['focal']):
            w1, w2 = p['nbins'], r['nbins']
            for key in ('log2', 'minor_baf', 'het_ratio', 'cost'):
                vals = [(v, w) for v, w in ((p[key], w1), (r[key], w2)) if np.isfinite(v)]
                p[key] = sum(v * w for v, w in vals) / sum(w for _, w in vals) if vals else np.nan
            p['margin'] = min(p['margin'], r['margin'])
            p['end'], p['nbins'], p['nhet'] = r['end'], w1 + w2, p['nhet'] + r['nhet']
        else:
            rows.append(r)
    return rows


def call_sample(log2_by_chr, het_by_chr, het_info_by_chr, hom_by_chr, hom_info_by_chr, window_size, fit_chroms, bin_bp=BIN_BP,
                anchor=None, gc_by_chr=None, purity_range=PURITY_RANGE, sex=None, min_gq=MIN_GQ):
    """
    log2_by_chr:   per-window log2 coverage (NaN = masked), any normalization
    het_by_chr:    2 x N arrays of sorted positions / allele fractions of het calls (hom_by_chr: same for hom calls)
    het_info_by_chr: 4 x N arrays per het call: ref read count, alt read count (-1 if unknown), GQ (-1 if unknown), is SNV
    hom_info_by_chr: 2 x N arrays per hom call: GQ, is SNV
    min_gq:        only SNV calls with at least this GQ are used
    fit_chroms:    chromosomes allowed to vote on the scale (autosomes)
    anchor:        (chr, start, end, copies) to fix the scale, or None to choose a baseline automatically
    gc_by_chr:     per-window GC fraction (load_gc), or None for no GC correction
    sex:           'male' / 'female', or None to infer it from chrY coverage (only matters for purity < 1:
                   it sets how many copies of chrX / chrY the normal cells contribute)
    """
    log2_by_chr = {c: np.maximum(v, LOG2_FLOOR) for c, v in log2_by_chr.items()}
    fit_chroms = [c for c in fit_chroms if c in log2_by_chr]
    het_by_chr, hom_by_chr = dict(het_by_chr), dict(hom_by_chr)
    for c in log2_by_chr:
        het_by_chr[c], hom_by_chr[c] = select_sites(het_by_chr[c], het_info_by_chr[c], hom_by_chr[c], hom_info_by_chr[c], min_gq)
    sex = sex or infer_sex(log2_by_chr)
    seg, ctx = segment_sample(log2_by_chr, het_by_chr, hom_by_chr, window_size, fit_chroms, bin_bp, sex)
    if not seg:
        raise ValueError('no usable segments')
    curve = None
    if gc_by_chr is not None:
        curve = gc_curve(log2_by_chr, gc_by_chr, seg, window_size, fit_chroms)
        log2_by_chr = apply_gc(log2_by_chr, gc_by_chr, curve)
        seg, ctx = segment_sample(log2_by_chr, het_by_chr, hom_by_chr, window_size, fit_chroms, bin_bp, sex)
    seg = subset(seg, seg['normal_cn'] > 0)
    rho = estimate_rho(seg, het_by_chr, fit_chroms)
    counted = add_minor_baf(seg, het_by_chr, rho)
    use = np.isin(seg['chr'], fit_chroms) & (seg['mb'] >= MIN_FIT_MB)
    if not np.any(use):
        raise ValueError(f'no autosomal segments of at least {MIN_FIT_MB} Mb to fit the copy-number scale')
    fit = subset(seg, use)
    suggested, fits, tests = choose_baseline(fit, purity_range)
    if anchor is not None:
        a_chr, a_start, a_end, a_copies = anchor
        v = log2_by_chr[a_chr][a_start // window_size:-(-a_end // window_size)]
        v = v[np.isfinite(v)]
        if len(v) == 0:
            raise ValueError(f'anchor region {a_chr}:{a_start}-{a_end} has no usable windows')
        chosen = fit_scale(fit, a_copies, np.median(v), purity_range)
        mode = f'anchored ({a_chr}:{a_start}-{a_end} = {a_copies} copies)'
    else:
        chosen = fits[suggested]
        mode = 'auto'
    seg, n_focal = add_focal_events(seg, ctx, chosen['model'], rho)
    calls = merge_calls(seg, call_segments(seg, chosen['model']))
    n_het = sum(h.shape[1] for h in het_by_chr.values())
    n_hom = sum(h.shape[1] for h in hom_by_chr.values())
    if counted >= 0.5:
        baf_source = f'beta-binomial on read counts, overdispersion {rho}'
    else:
        baf_source = 'allele fractions (no read counts)'
    baf_model = f'{baf_source}; SNV calls with GQ >= {min_gq}: {n_het} het, {n_hom} hom'
    return dict(calls=calls, model=chosen['model'], pct=chosen['pct'], ploidy=chosen['ploidy'], mode=mode, sex=sex, baf_model=baf_model, n_focal=n_focal,
                rho=rho if counted >= 0.5 else None,
                suggested=suggested, fits=fits, tests=tests, fit=fit, gc_curve=curve)


# ---------------------------------------------------------------- output

def copies_at_level(level, model):
    """copy number implied by a log2 coverage level (e.g. 0 = the median, for the labeler's header)"""
    p, K = model['p'], model['K']
    return (2.0 ** (level - model['r0']) * (p * K + 2 * (1 - p)) - 2 * (1 - p)) / p


def call_columns(r):
    """chr start end major minor total clonality note, as in the labeler's export"""
    st = STATES[r['state']]
    if r['high']:
        major, minor, total = '.', '.', f'{HIGH_CN}+'
    else:
        major, minor, total = st[0], st[1], st.sum()
    if r['clonality'] == 'subclonal':
        note = f'{state_label(r["state"])} in {100 * r["fraction"]:.0f}% of cells, {state_label(r["parent"])} in the rest'
    elif r['depth_only'] is not None:
        sub, f, visible = r['depth_only']
        note = f'depth fits {state_label(sub)} in {100 * f:.0f}% of cells, but '
        if visible:
            note += f'BAF / het ratio fit {state_label(r["state"])} alone: likely a coverage artifact (e.g. GC)'
        else:
            note += f'BAF / het ratio cannot tell {state_label(sub)} from {state_label(r["state"])} here: a real subclone or a coverage artifact'
    elif r['clonality'] == 'uncertain':
        note = f'no clonal state or two-state mix fits (best: {state_label(r["state"])})'
    else:
        note = ''
    if r['focal']:
        note = f'focal event (found at {FOCAL_BIN_BP / 1e3:g} kb resolution)' + ('; ' + note if note else '')
    return [r['chr'], r['start'], r['end'], major, minor, total, r['clonality'], note]


def write_calls(fn, result, header):
    with open(fn, 'w') as f:
        f.write('# bam-qc-cnv copy-number calls\n')
        for k, v in header.items():
            f.write(f'# {k}: {v}\n')
        f.write('\t'.join(['chr', 'start', 'end', 'major', 'minor', 'total', 'clonality', 'note',
                           'parent', 'cell_fraction', 'log2', 'expected_log2', 'minor_baf', 'het_ratio', 'nhet', 'cost', 'margin']) + '\n')
        for r in result['calls']:
            extra = [state_label(r['parent']) if r['parent'] is not None else '.', f'{r["fraction"]:.2f}',
                     f'{r["log2"]:.3f}', f'{r["expected_log2"]:.3f}', f'{r["minor_baf"]:.3f}', f'{r["het_ratio"]:.3f}',
                     r['nhet'], f'{r["cost"]:.1f}', f'{r["margin"]:.1f}']
            f.write('\t'.join(str(x) for x in call_columns(r) + extra) + '\n')


def format_report(result, sample=''):
    m, fit = result['model'], result['fit']
    lines = [f'copy-number report{" for " + sample if sample else ""}',
             f'mode: {result["mode"]}',
             f'sex: {result["sex"]}',
             f'BAF: {result["baf_model"]}',
             f'chosen scale: {m["K"]} copies at log2 {m["r0"]:+.3f}, purity {m["p"]:.2f}, mean ploidy {result["ploidy"]:.2f}, '
             f'{result["pct"]:.1f}% of the fitted genome on clonal states',
             f'fitted on {len(fit["chr"])} autosomal segments >= {MIN_FIT_MB:g} Mb ({fit["mb"].sum():.0f} Mb)', '',
             'baseline K = copies at the most common coverage level:']
    for K, f in result['fits'].items():
        lines.append(f'  K={K}: {f["pct"]:5.1f}% clonal, mean ploidy {f["ploidy"]:.2f}, purity {f["model"]["p"]:.2f}, '
                     f'reference log2 {f["model"]["r0"]:+.3f}' + ('   <- suggested' if K == result['suggested'] else ''))
    for (lo, hi), t in result['tests'].items():
        lines.append(f'doubling test {lo} -> {hi}: {len(t["need"])} segment(s) clonal at {hi} but not at {lo}')
        for i, fr in zip(t['need'], t['fractions']):
            lines.append(f'    {fit["chr"][i]}:{fit["start"][i] / 1e6:.1f}-{fit["end"][i] / 1e6:.1f} Mb: mix fraction {fr:.2f} at baseline {lo}')
        verdict = 'supports doubling' if t['supports'] else 'does not support doubling'
        lines.append(f'    log-likelihood ratio (doubling vs subclones) = {t["llr"]:+.1f} -> {verdict}')
    if result['mode'] != 'auto' and result['suggested'] != m['K']:
        lines.append(f'note: the anchor sets {m["K"]} copies, but the data on its own suggests baseline {result["suggested"]}')
    if result['gc_curve'] is not None:
        g, r = result['gc_curve']
        lines += ['', 'GC correction (log2 residual by window GC):',
                  '  ' + '  '.join(f'{x:.2f}:{y:+.2f}' for x, y in list(zip(g, r))[::5])]
    counts = {}
    for r in result['calls']:
        counts[r['clonality']] = counts.get(r['clonality'], 0) + 1
    lines += ['', 'calls: ' + ', '.join(f'{v} {k}' for k, v in counts.items()) + f'; {result["n_focal"]} focal event(s) found at {FOCAL_BIN_BP / 1e3:g} kb']
    return '\n'.join(lines) + '\n'
