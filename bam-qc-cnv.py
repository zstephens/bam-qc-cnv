#!/usr/bin/env python
import argparse
import gzip
import math
import matplotlib.pyplot as mpl
import numpy as np
import pathlib
import sys
import time

from matplotlib import gridspec
from matplotlib.patches import Patch, Polygon
from matplotlib.collections import PatchCollection

from source.cn_caller        import call_sample, load_gc, write_calls, format_report, copies_at_level, select_sites, STATES, HIGH_CN, BIN_BP, PURITY_RANGE, MIN_GQ
from source.globals          import *
from source.ref_info         import REFFILE_NAMES, LEXICO_2_IND, PAR_REGIONS
from source.util             import process_bam_coverage, find_indices_in_range, makedir, mask_windows, masked_window_spans, n_windows, window_index, fit_to_length
from source.util             import get_allele_fraction, get_read_counts, get_genotype_quality, parse_genotype, baf_kde_matrix


def main(raw_args=None):
    parser = argparse.ArgumentParser(description='bam-qc-cnv.py')
    parser.add_argument('-i',  type=str, required=True,  help="* input.bam",   metavar='input.bam')
    parser.add_argument('-o',  type=str, required=True,  help="* output_dir/", metavar='output_dir/')
    parser.add_argument('-v',  type=str, required=False, help="input.vcf",                                      metavar='',          default='')
    parser.add_argument('-m',  type=str, required=False, help="5mc bedfile",                                    metavar='',          default='')
    parser.add_argument('-s',  type=str, required=False, help="sample name",                                    metavar='',          default='')
    parser.add_argument('-vw', type=str, required=False, help="variant filters (whitelist)",                    metavar='',          default='PASS,.')
    parser.add_argument('-vb', type=str, required=False, help="variant filters (blacklist)",                    metavar='',          default='weak_evidence,LowQual')
    parser.add_argument('-w',  type=int, required=False, help="window size for coverage",                       metavar='10000',     default=10000)
    parser.add_argument('-wc', type=int, required=False, help="bin size for cnv segmentation",                  metavar=str(BIN_BP), default=BIN_BP)
    parser.add_argument('-wv', type=int, required=False, help="window size for var density",                    metavar='10000',     default=10000)
    parser.add_argument('-wm', type=int, required=False, help="window size for methylation",                    metavar='1000000',   default=1000000)
    parser.add_argument('-mv', type=int, required=False, help="minimum CpG sites per window for 5mc plotting",  metavar='20',        default=20)
    parser.add_argument('-q',  type=int, required=False, help="minimum MAPQ for including read in coverage",    metavar='0',         default=0)
    parser.add_argument('-b',  type=str, required=False, help="bed file of targeted regions",                   metavar='',          default='')
    parser.add_argument('-r',  type=str, required=False, help="refname: t2t / hg38 / hg19 / mm10",              metavar='hg38',      default='hg38')
    parser.add_argument('-rt', type=str, required=False, help="read type: hifi / clr / ont",                    metavar='hifi',      default='hifi')
    parser.add_argument('-g',  type=str, required=False, help="GC npz (get_gc_from_fasta.py) for GC-correcting cnv calls", metavar='', default='')
    parser.add_argument('-cq', type=int, required=False, help="minimum GQ of the SNV calls used for cnv calling and BAF plots", metavar=str(MIN_GQ), default=MIN_GQ)
    parser.add_argument('--report-cnvs', required=False, help="call allele-specific copy number (requires -v)",  action='store_true')
    parser.add_argument('--purity', required=False, help="tumour purity range searched for cnv calling",        metavar=('min','max'), type=float, nargs=2, default=PURITY_RANGE)
    parser.add_argument('--renormalize', required=False, help="renormalize coverage using this region",         metavar=('chr','start','end','copynum'), type=str, nargs=4)
    args = parser.parse_args()

    IN_BAM = args.i

    READ_MODE = args.rt
    if READ_MODE not in ['hifi', 'clr', 'ont']:
        print('Error: -rt must be either hifi, clr, or ont')
        exit(1)

    OUT_DIR = args.o
    if OUT_DIR[-1] != '/':
        OUT_DIR += '/'
    makedir(OUT_DIR)
    PLOT_DIR = OUT_DIR + 'plots/'
    makedir(PLOT_DIR)

    MIN_MAPQ = max(0, args.q)
    WINDOW_SIZE = max(1, args.w)
    VAR_WINDOW = max(1, args.wv)
    CNV_WINDOW = max(1, args.wc)
    METHYL_WINDOW = max(1, args.wm)

    METHYL_MINSITES = max(1, args.mv)

    RENORMALIZE_TUPLE = None
    if args.renormalize:
        try:
            RENORMALIZE_TUPLE = (args.renormalize[0], int(args.renormalize[1]), int(args.renormalize[2]), int(args.renormalize[3]))
        except ValueError:
            print('Error: --renormalize expects: chr start end copynum (start / end / copynum must be integers)')
            exit(1)
        if RENORMALIZE_TUPLE[1] < 0 or RENORMALIZE_TUPLE[2] <= RENORMALIZE_TUPLE[1]:
            print('Error: --renormalize start must be >= 0 and end must be greater than start')
            exit(1)
        if RENORMALIZE_TUPLE[3] <= 0:
            print('Error: --renormalize copynum must be >= 1')
            exit(1)

    HOM_VAF_THRESH = 0.900

    REF_VERS  = args.r
    BED_FILE  = args.b
    BED_5MC   = args.m
    IN_VCF    = args.v
    GC_NPZ    = args.g
    SAMP_NAME = args.s

    VAR_FILT_WHITELIST = args.vw.split(',')
    VAR_FILT_BLACKLIST = args.vb.split(',')

    sim_path = str(pathlib.Path(__file__).resolve().parent)
    resource_dir = sim_path + '/resources/'

    REPORT_COPYNUM = args.report_cnvs
    if REPORT_COPYNUM and not(IN_VCF):
        print('Error: --report-cnvs requires an input vcf (-v)')
        exit(1)
    if GC_NPZ and not(REPORT_COPYNUM):
        print('Warning: -g only affects cnv calling, and will be ignored without --report-cnvs')
    if GC_NPZ and not pathlib.Path(GC_NPZ).is_file():
        print(f'Error: GC npz not found: {GC_NPZ}')
        exit(1)
    PURITY_MIN, PURITY_MAX = args.purity
    CNV_MIN_GQ = args.cq
    if CNV_MIN_GQ < 0:
        print('Error: -cq must be >= 0')
        exit(1)
    if not (0.0 < PURITY_MIN <= PURITY_MAX <= 1.0):
        print('Error: --purity expects 0 < min <= max <= 1')
        exit(1)

    OUT_NPZ = f'{OUT_DIR}cov.npz'
    VAF_NPZ = f'{OUT_DIR}vaf.npz'
    CNV_TSV = f'{OUT_DIR}cnv.tsv'
    CNV_REPORT = f'{OUT_DIR}cnv_report.txt'
    if SAMP_NAME:
        OUT_NPZ = f'{OUT_DIR}cov_{SAMP_NAME}.npz'
        VAF_NPZ = f'{OUT_DIR}vaf_{SAMP_NAME}.npz'
        CNV_TSV = f'{OUT_DIR}cnv_{SAMP_NAME}.tsv'
        CNV_REPORT = f'{OUT_DIR}cnv_report_{SAMP_NAME}.txt'

    #
    # targeted region bedfile for coverage computation, also will be plotted
    #
    bed_regions = {}
    if BED_FILE:
        with open(BED_FILE,'r') as f:
            for line in f:
                splt = line.strip().split('\t')
                if len(splt) < 3: # malformed or empty line
                    continue
                if len(splt) >= 4:
                    bed_annot = ','.join(splt[3:])
                else:
                    bed_annot = ''
                if bed_annot == '':
                    bed_annot = f'{splt[0]}:{splt[1]}-{splt[2]}'
                if splt[0] not in bed_regions:
                    bed_regions[splt[0]] = []
                (p1, p2) = sorted([int(splt[1]), int(splt[2])])
                bed_regions[splt[0]].append((p1, p2, bed_annot))

    if REF_VERS not in REFFILE_NAMES:
        print('Error: -r must be one of the following:')
        print(sorted(REFFILE_NAMES.keys()))
        exit(1)
    CONTIG_SIZES = REFFILE_NAMES[REF_VERS]

    #
    # process BAM to get coverage and QC metrics
    #
    if IN_BAM[-4:].lower() == '.bam':

        print(f'using reference: {REF_VERS}')
        # check renormalization contig up front, so a typo doesn't cost us a full pass over the bam
        if RENORMALIZE_TUPLE is not None and RENORMALIZE_TUPLE[0] not in CONTIG_SIZES:
            print(f'Error: --renormalize contig {RENORMALIZE_TUPLE[0]} is not in reference {REF_VERS}')
            exit(1)

        covdat_by_ref, all_bed_result, qc_metrics, rlen_by_zmw = process_bam_coverage(IN_BAM, CONTIG_SIZES, WINDOW_SIZE, bed_regions, MIN_MAPQ, READ_MODE)

        # qc
        qc_keys = ['total_reads', 'total_yield', 'bases_q20', 'readlength_mean', 'readlength_median', 'readlength_n50']
        with open(f'{OUT_DIR}qc.tsv', 'w') as f:
            f.write('\t'.join(qc_keys) + '\n')
            f.write('\t'.join([str(qc_metrics[n]) for n in qc_keys]) + '\n')

        # readlength histogram
        fig = mpl.figure(1,figsize=(10,3.5))
        logbins = np.geomspace(1000, 1000000, 60)
        mpl.hist(rlen_by_zmw, bins=logbins, color='gray')
        mpl.xscale('log')
        mpl.xlim(1000, 1000000)
        mpl.grid(which='both', linestyle='--', alpha=0.5)
        mpl.xlabel('read length (bp)')
        mpl.ylabel('read count')
        mpl.legend([f'{len(rlen_by_zmw)} total reads'])
        mpl.tight_layout()
        mpl.savefig(f'{PLOT_DIR}readlengths{IMAGE_SUFFIX}')
        mpl.close(fig)

        # save output
        sorted_chr = [n[1] for n in sorted([(LEXICO_2_IND[k],k) for k in covdat_by_ref.keys()])]
        bed_array_str = np.array([[str(x) for x in row] for row in all_bed_result], dtype=str)
        np.savez_compressed(OUT_NPZ, ref_vers=REF_VERS, window_size=WINDOW_SIZE, sorted_chr=sorted_chr, bed_result=bed_array_str, **covdat_by_ref)

    elif IN_BAM[-4:].lower() == '.npz':

        print('reading from an existing npz archive instead of bam...')
        in_npz = np.load(IN_BAM)
        REF_VERS = str(in_npz['ref_vers'])
        WINDOW_SIZE = int(in_npz['window_size'])
        sorted_chr = in_npz['sorted_chr'].tolist()
        covdat_by_ref = {k:in_npz[k] for k in sorted_chr}
        print(f' - ignoring -r and instead using: {REF_VERS}')
        print(f' - ignoring -w and instead using: {WINDOW_SIZE}')
        if REF_VERS not in REFFILE_NAMES:
            print(f'Error: npz was made with an unknown reference: {REF_VERS}')
            exit(1)
        CONTIG_SIZES = REFFILE_NAMES[REF_VERS]
        # pad or trim to the expected number of windows (padded windows are masked)
        for my_chr in sorted_chr:
            covdat_by_ref[my_chr] = fit_to_length(covdat_by_ref[my_chr], n_windows(CONTIG_SIZES[my_chr], WINDOW_SIZE), fill_value=-1.0)
        if BED_FILE:
            print('Warning: bed file input (-b) will be ignored because input is npz')
        bed_array_str = in_npz['bed_result']
        all_bed_result = [tuple(t(v) for t,v in zip([str, int, int, str, float, float, float], row)) for row in bed_array_str]
        if all_bed_result:
            print('Warning: using bed regions from the run that produced the input npz file')
    #
    else:
        print('Error: -i must be .bam or .npz')
        exit(1)

    #
    # everything below depends on the final reference / window size, which npz input can override
    #
    if RENORMALIZE_TUPLE is not None and RENORMALIZE_TUPLE[0] not in covdat_by_ref:
        print(f'Error: --renormalize contig {RENORMALIZE_TUPLE[0]} has no coverage data')
        exit(1)

    # don't plot coverage if we're <= this many windows away from unstable regions
    BUFFER_UNSTABLE_COV = max(int(1000000/WINDOW_SIZE), 1)

    #
    # cytobands (also defines unstable regions to mask)
    #
    CYTOBAND_BED = resource_dir + f'{REF_VERS}-cytoband.bed'
    cyto_by_chr = {}
    unstable_by_chr = {}
    if pathlib.Path(CYTOBAND_BED).is_file():
        with open(CYTOBAND_BED,'r') as f:
            for line in f:
                splt = line.strip().split('\t')
                if len(splt) < 5: # malformed or empty line
                    continue
                if splt[0] not in cyto_by_chr:
                    cyto_by_chr[splt[0]] = []
                    unstable_by_chr[splt[0]] = []
                cyto_by_chr[splt[0]].append((int(splt[1]), int(splt[2]), splt[3], splt[4]))
                if splt[4] in UNSTABLE_REGION:
                    unstable_by_chr[splt[0]].append((int(splt[1]), int(splt[2])))
    else:
        print(f'Warning: no cytoband file found for {REF_VERS} ({CYTOBAND_BED}), no unstable regions will be masked')

    #
    # pseudoautosomal regions to mask
    #
    par_by_chr = {}
    if MASK_PAR_REGIONS:
        par_by_chr = PAR_REGIONS.get(REF_VERS, {})

    #
    # READ VCFs
    # we're assuming vcfs are sorted. allele fraction is taken from AF, VAF, FREQ, or AD (see get_allele_fraction)
    #
    var_kde_by_chr = {}
    var_het_by_chr = {}      # 2 x N: position, allele fraction
    var_hom_by_chr = {}
    var_hetinfo_by_chr = {}  # 4 x N: ref reads, alt reads, GQ, is SNV
    var_hominfo_by_chr = {}  # 2 x N: GQ, is SNV
    het_dens_by_chr = {}
    hom_dens_by_chr = {}
    USING_VAR_NPZ = False
    if IN_VCF:
        if IN_VCF[-4:].lower() == '.vcf' or IN_VCF[-7:].lower() == '.vcf.gz':
            sys.stdout.write('reading input VCF...')
            sys.stdout.flush()
            tt = time.perf_counter()
            is_gzipped = True
            with gzip.open(IN_VCF, 'r') as fh:
                try:
                    fh.read(1)
                except OSError:
                    is_gzipped = False
            if is_gzipped:
                f = gzip.open(IN_VCF,'rt')
            else:
                f = open(IN_VCF,'r')
            num_passed_filters = 0
            num_no_af = 0
            num_hom_ref = 0
            for line in f:
                if line[0] != '#':
                    splt = line.strip().split('\t')
                    if len(splt) < 10: # sites-only vcf or malformed line, no sample data
                        continue
                    my_chr = splt[0]
                    my_pos = int(splt[1])
                    my_filt = splt[6].split(';')
                    # filters of interest:
                    # -- Clair3 / ClairS-TO: PASS,  NonSomatic
                    # -- Mutect2: germline, haplotype, panel_of_normals, weak_evidence
                    if any(n in VAR_FILT_BLACKLIST for n in my_filt):
                        continue
                    if any(n in VAR_FILT_WHITELIST for n in my_filt):
                        num_passed_filters += 1
                        fmt_split = splt[8].split(':')
                        dat_split = splt[9].split(':')
                        my_af = get_allele_fraction(fmt_split, dat_split)
                        if my_af is None:
                            num_no_af += 1
                            continue
                        my_gt = parse_genotype(dat_split[fmt_split.index('GT')] if 'GT' in fmt_split and fmt_split.index('GT') < len(dat_split) else None)
                        if my_gt == 'hom_ref':
                            num_hom_ref += 1
                            continue
                        my_alts = splt[4].split(',')
                        my_snv = int(len(splt[3]) == 1 and len(my_alts) == 1 and len(my_alts[0]) == 1)
                        my_gq = get_genotype_quality(fmt_split, dat_split)
                        if my_gt == 'hom_alt' or my_af >= HOM_VAF_THRESH:
                            if my_chr not in var_hom_by_chr:
                                var_hom_by_chr[my_chr] = [[], []]
                                var_hominfo_by_chr[my_chr] = [[], []]
                            var_hom_by_chr[my_chr][0].append(my_pos)
                            var_hom_by_chr[my_chr][1].append(my_af)
                            var_hominfo_by_chr[my_chr][0].append(my_gq)
                            var_hominfo_by_chr[my_chr][1].append(my_snv)
                        else:
                            my_ref_reads, my_alt_reads = get_read_counts(fmt_split, dat_split, my_af)
                            if my_chr not in var_het_by_chr:
                                var_het_by_chr[my_chr] = [[], []]
                                var_hetinfo_by_chr[my_chr] = [[], [], [], []]
                            var_het_by_chr[my_chr][0].append(my_pos)
                            var_het_by_chr[my_chr][1].append(my_af)
                            for i, v in enumerate((my_ref_reads, my_alt_reads, my_gq, my_snv)):
                                var_hetinfo_by_chr[my_chr][i].append(v)
            f.close()
            sys.stdout.write(f' ({int(time.perf_counter() - tt)} sec)\n')
            sys.stdout.flush()
            if num_hom_ref:
                print(f' - skipped {num_hom_ref} hom-ref (0/0) genotypes')
            if num_no_af:
                print(f'Warning: {num_no_af} of {num_passed_filters} variants passing filters had no AF / VAF / FREQ / AD field and were skipped')
            if num_passed_filters and num_no_af == num_passed_filters:
                print('Warning: no allele fractions could be read from the vcf, BAF plots will be empty')
            #
            # keep the raw calls for CNV prediction
            #
            for my_chr in sorted_chr:
                if my_chr in var_het_by_chr:
                    var_het_by_chr[my_chr] = np.array(var_het_by_chr[my_chr])
                    var_hetinfo_by_chr[my_chr] = np.array(var_hetinfo_by_chr[my_chr], dtype=np.int32)
                else:
                    var_het_by_chr[my_chr] = np.zeros((2, 0))
                    var_hetinfo_by_chr[my_chr] = np.zeros((4, 0), dtype=np.int32)
                if my_chr in var_hom_by_chr:
                    var_hom_by_chr[my_chr] = np.array(var_hom_by_chr[my_chr])
                    var_hominfo_by_chr[my_chr] = np.array(var_hominfo_by_chr[my_chr], dtype=np.int32)
                else:
                    var_hom_by_chr[my_chr] = np.zeros((2, 0))
                    var_hominfo_by_chr[my_chr] = np.zeros((2, 0), dtype=np.int32)
        #
        elif IN_VCF[-4:].lower() == '.npz':
            print('reading from an existing npz archive instead of vcf...')
            in_npz = np.load(IN_VCF)
            if 'vaf_format' not in in_npz.files:
                print("Error: old VAF npz provided")
                exit(1)
            if in_npz['extra_covwin'] != WINDOW_SIZE:
                print('Error: coverage window size in variant npz does not match.')
                exit(1)
            VAR_WINDOW = int(in_npz['extra_varwin'])
            VAR_FILT_WHITELIST = str(in_npz['var_filt_whitelist']).split(',')
            VAR_FILT_BLACKLIST = str(in_npz['var_filt_blacklist']).split(',')
            print(f' - ignoring -wv and instead using: {VAR_WINDOW}')
            print(f' - ignoring -vw and instead using: {VAR_FILT_WHITELIST}')
            print(f' - ignoring -vb and instead using: {VAR_FILT_BLACKLIST}')
            for k in sorted_chr:
                var_het_by_chr[k] = in_npz[f'het_{k}'] if f'het_{k}' in in_npz.files else np.zeros((2, 0))
                var_hom_by_chr[k] = in_npz[f'hom_{k}'] if f'hom_{k}' in in_npz.files else np.zeros((2, 0))
                var_hetinfo_by_chr[k] = in_npz[f'hetinfo_{k}'] if f'hetinfo_{k}' in in_npz.files else np.zeros((4, 0), dtype=np.int32)
                var_hominfo_by_chr[k] = in_npz[f'hominfo_{k}'] if f'hominfo_{k}' in in_npz.files else np.zeros((2, 0), dtype=np.int32)
            USING_VAR_NPZ = True
        #
        else:
            print('Error: -v must be .vcf or .vcf.gz or .npz')
            exit(1)

        #
        # compute het/hom variant densities
        #
        for my_chr in sorted_chr:
            n_var_win = n_windows(CONTIG_SIZES[my_chr], VAR_WINDOW)
            my_dens = np.zeros(n_var_win, dtype='float')
            for my_vpos in var_het_by_chr[my_chr][0,:]:
                my_dens[window_index(my_vpos, n_var_win, VAR_WINDOW)] += 1.0
            het_dens_by_chr[my_chr] = np.array(my_dens, copy=True)
            #
            my_dens = np.zeros(n_var_win, dtype='float')
            for my_vpos in var_hom_by_chr[my_chr][0,:]:
                my_dens[window_index(my_vpos, n_var_win, VAR_WINDOW)] += 1.0
            hom_dens_by_chr[my_chr] = np.array(my_dens, copy=True)

    #
    # everything below runs under one progress line. notes for the user are collected in deferred_msgs and printed
    # after it, errors start on a new line
    #
    sys.stdout.write('creating plots and calling CNVs...')
    sys.stdout.flush()
    tt_plots = time.perf_counter()
    deferred_msgs = []

    #
    # read 5mc bed file (currently expects pacbio cpgtools format where modscore is column 4)
    #
    methylation_dens = {}
    if BED_5MC:
        bed_methylation = {}
        with open(BED_5MC,'r') as f:
            for line in f:
                splt = line.strip().split('\t')
                if len(splt) <= 3: # malformed or empty line
                    continue
                if len(splt) >= 4:
                    my_modscore = float(splt[3])
                my_chr = splt[0]
                if my_chr not in bed_methylation:
                    bed_methylation[splt[0]] = [[], []]
                my_pos = int(splt[1])
                bed_methylation[my_chr][0].append(my_pos)
                bed_methylation[my_chr][1].append(my_modscore)
        #
        for my_chr in sorted_chr:
            my_dens = np.zeros(n_windows(CONTIG_SIZES[my_chr], METHYL_WINDOW), dtype='float')
            if my_chr in bed_methylation:
                for mi in range(0, CONTIG_SIZES[my_chr], METHYL_WINDOW):
                    start_coords = mi
                    end_coords = mi + METHYL_WINDOW
                    (m_lb, m_ub) = find_indices_in_range(bed_methylation[my_chr][0], start_coords, end_coords)
                    my_window_methyl = bed_methylation[my_chr][1][m_lb:m_ub]
                    if len(my_window_methyl) >= METHYL_MINSITES:
                        my_dens[start_coords//METHYL_WINDOW] = np.mean(my_window_methyl)
            methylation_dens[my_chr] = np.array(my_dens, copy=True)

    #
    # determine average coverage across whole genome
    # -- in normal samples this will correspond to 2 copies, but in tumors it might be 3+
    # -- use specified region for renormalizing coverage, if provided
    #
    all_win = []
    chr_avg_cov = {}
    masked_covdat_by_ref = {}
    masked_spans_by_chr = {}
    for my_chr in sorted_chr:
        if my_chr in UNSTABLE_CHR:
            masked_covdat_by_ref[my_chr] = covdat_by_ref[my_chr]
            continue
        # EXCLUDE_JUST_FROM_COV chromosomes are masked and plotted, but not used for the average
        cy = np.copy(covdat_by_ref[my_chr])
        is_masked = np.zeros(len(cy), dtype=bool)
        if my_chr in unstable_by_chr:
            mask_windows(is_masked, unstable_by_chr[my_chr], WINDOW_SIZE, buffer_windows=BUFFER_UNSTABLE_COV, mask_value=True)
        if my_chr in par_by_chr:
            mask_windows(is_masked, par_by_chr[my_chr], WINDOW_SIZE, mask_value=True)
        cy[is_masked] = -1.0
        masked_covdat_by_ref[my_chr] = np.copy(cy)
        masked_spans_by_chr[my_chr] = masked_window_spans(is_masked, WINDOW_SIZE, CONTIG_SIZES[my_chr])
        usable = cy[cy >= 0.0]
        chr_avg_cov[my_chr] = (np.mean(usable), np.median(usable), np.std(usable)) if len(usable) else (0.0, 0.0, 0.0)
        if my_chr not in EXCLUDE_JUST_FROM_COV:
            all_win.extend(usable.tolist())
    if all_win:
        all_avg_cov = (np.mean(all_win), np.median(all_win), np.std(all_win))
    else:
        deferred_msgs.append('Warning: no usable coverage windows for computing average coverage')
        all_avg_cov = (0.0, 0.0, 0.0)

    # use median as our first choice
    if all_avg_cov[1] > 0.0:
        avg_log2 = np.log2(all_avg_cov[1])

    # if median is zero, lets try mean instead
    elif all_avg_cov[0] > 0.0:
        avg_log2 = np.log2(all_avg_cov[0])

    # if both are zero, we received an empty or corrupt alignment
    else:
        avg_log2 = 0.0

    # renormalize
    if RENORMALIZE_TUPLE is not None:
        (norm_chr, norm_start, norm_end, norm_copy) = RENORMALIZE_TUPLE
        renorm_factor = 2.0/norm_copy
        cy = np.copy(covdat_by_ref[norm_chr])
        if norm_chr in unstable_by_chr:
            mask_windows(cy, unstable_by_chr[norm_chr], WINDOW_SIZE, buffer_windows=BUFFER_UNSTABLE_COV)
        if norm_chr in par_by_chr:
            mask_windows(cy, par_by_chr[norm_chr], WINDOW_SIZE)
        cy = cy[math.floor(norm_start/WINDOW_SIZE):math.ceil(norm_end/WINDOW_SIZE)]
        cy = cy[cy >= 0.0]
        renorm_log2 = None
        if len(cy) > 0:
            renorm_cov = (np.mean(cy), np.median(cy), np.std(cy))
            if renorm_cov[1] > 0.0:
                renorm_log2 = np.log2(renorm_cov[1]*renorm_factor)
            elif renorm_cov[0] > 0.0:
                renorm_log2 = np.log2(renorm_cov[0]*renorm_factor)
        if renorm_log2 is None:
            region_str = f'{norm_chr}:{norm_start}-{norm_end}'
            print('')
            if len(cy) == 0:
                print(f'Error: --renormalize region {region_str} has no usable windows (outside the contig, or entirely masked)')
            else:
                print(f'Error: --renormalize region {region_str} has zero coverage')
            if IN_BAM[-4:].lower() == '.bam':
                print(f' - coverage was saved to {OUT_NPZ}, rerun with -i {OUT_NPZ} to skip reprocessing the bam')
            exit(1)
        deferred_msgs.append(f'renormalized avg log2 cov from {avg_log2:.3f} --> {renorm_log2:.3f}')
        avg_log2 = renorm_log2

    fig = mpl.figure(1, figsize=(10,5))
    with np.errstate(divide='ignore', invalid='ignore'):
        mpl.hist(np.log2(all_win) - avg_log2, bins=300, range=[COV_YT[0], COV_YT[-1]])
    mpl.xticks(COV_YT, COV_YL)
    mpl.xlim([COV_YT[0], COV_YT[-1]])
    mpl.grid(which='both', linestyle='--', alpha=0.6)
    mpl.xlabel('normalized log2 depth')
    mpl.ylabel('bin count')
    mpl.tight_layout()
    mpl.savefig(f'{PLOT_DIR}depth-hist{IMAGE_SUFFIX}')
    mpl.close(fig)
    del all_win

    #
    #
    #

    fig_width_scalar = 11.5 / CONTIG_SIZES['chr1']
    fig_width_buffer = 0.5
    fig_width_min    = 2.0
    fig_height       = 5.0
    #
    plotted_cx_cy = {}

    for my_chr in sorted_chr:
        xt = np.arange(0,CONTIG_SIZES[my_chr],10000000)
        xl = [f'{n*10}M' for n in range(len(xt))]
        with np.errstate(divide='ignore', invalid='ignore'):
            #cy = np.log2(covdat_by_ref[my_chr]) - avg_log2
            cy = np.log2(masked_covdat_by_ref[my_chr]) - avg_log2
        cx = np.array([n*WINDOW_SIZE + WINDOW_SIZE/2 for n in range(len(cy))])
        plotted_cx_cy[my_chr] = (np.copy(cx), np.copy(cy))
        #
        if my_chr in UNSTABLE_CHR:
            Z = np.zeros((KDE_NUMPOINTS_VAF, n_windows(CONTIG_SIZES[my_chr], WINDOW_SIZE)), dtype='float')
            var_kde_by_chr[my_chr] = np.array(Z, copy=True)
            continue

        #
        # PLOTTING
        #
        my_width = max(CONTIG_SIZES[my_chr]*fig_width_scalar + fig_width_buffer, fig_width_min)
        fig = mpl.figure(1, figsize=(my_width,fig_height), dpi=200)
        gs = gridspec.GridSpec(3, 1, height_ratios=[4,4,1])
        ax1 = mpl.subplot(gs[0])
        mpl.scatter(cx, cy, s=1, c='black')
        for (span_start, span_end) in masked_spans_by_chr.get(my_chr, []):
            mpl.axvspan(span_start, span_end, color='gray', alpha=0.15, linewidth=0)
        mpl.xlim(0, CONTIG_SIZES[my_chr])
        mpl.ylim(COV_YT[0], COV_YT[-1])
        mpl.xticks(xt,xl)
        mpl.yticks(COV_YT, COV_YL)
        mpl.grid(which='both', linestyle='--', alpha=0.6)
        mpl.ylabel('log2 cov change')
        for tick in ax1.xaxis.get_major_ticks():
            tick.tick1line.set_visible(False)
            tick.tick2line.set_visible(False)
            tick.label1.set_visible(False)
            tick.label2.set_visible(False)
        #
        ax2 = mpl.subplot(gs[1])
        n_win = n_windows(CONTIG_SIZES[my_chr], WINDOW_SIZE)
        if my_chr in var_het_by_chr and my_chr in var_hetinfo_by_chr:
            # same sites as cnv calling: SNVs with GQ >= -cq (indel allele fractions are biased, low-GQ hets are noise)
            baf_sites, _ = select_sites(var_het_by_chr[my_chr], var_hetinfo_by_chr[my_chr], var_hom_by_chr[my_chr], var_hominfo_by_chr[my_chr], CNV_MIN_GQ)
            Z = baf_kde_matrix(baf_sites[0,:], baf_sites[1,:], n_win, WINDOW_SIZE, KDE_NUMPOINTS_VAF, KDE_STD_VAF, KDE_STD_POS)
        else:
            Z = np.zeros((KDE_NUMPOINTS_VAF, n_win), dtype='float')
        var_kde_by_chr[my_chr] = np.array(Z, copy=True)
        #
        mpl.imshow(Z, origin='lower', extent=(0, Z.shape[1], 0, Z.shape[0]), aspect='auto', interpolation='nearest')
        mpl.axis([0,len(Z[0]),0,len(Z)])
        mpl.yticks(KDE_YT, KDE_YL)
        mpl.ylabel('BAF')
        for tick in ax2.xaxis.get_major_ticks():
            tick.tick1line.set_visible(False)
            tick.tick2line.set_visible(False)
            tick.label1.set_visible(False)
            tick.label2.set_visible(False)
        #
        ax3 = mpl.subplot(gs[2])
        if my_chr in cyto_by_chr:
            polygons = []
            p_color  = []
            p_alpha  = []
            for cdat in cyto_by_chr[my_chr]:
                pq = cdat[2][0]
                my_type = cdat[3]
                xp = [cdat[0], cdat[1]]
                yp = [-1, 1]
                if my_type == 'acen':
                    if pq == 'p':
                        polygons.append(Polygon(np.array([[xp[0],yp[0]], [xp[0],yp[1]], [xp[1],0]]), closed=True))
                    else:
                        polygons.append(Polygon(np.array([[xp[0],0], [xp[1],yp[1]], [xp[1],yp[0]]]), closed=True))
                else:
                    polygons.append(Polygon(np.array([[xp[0],yp[0]], [xp[0],yp[1]], [xp[1],yp[1]], [xp[1],yp[0]]]), closed=True))
                p_color.append(CYTOBAND_COLORS[my_type])
                p_alpha.append(0.8)
            for j in range(len(polygons)):
                ax3.add_collection(PatchCollection([polygons[j]], color=p_color[j], alpha=p_alpha[j], linewidth=0))
        mpl.xticks(xt,xl,rotation=70)
        mpl.yticks([],[])
        mpl.xlim(0,CONTIG_SIZES[my_chr])
        mpl.ylim(-1,1)
        mpl.ylabel(my_chr)
        mpl.tight_layout()
        mpl.savefig(f'{PLOT_DIR}cov_{my_chr}{IMAGE_SUFFIX}')
        mpl.close(fig)

    #
    # save parsed vcf data
    #
    if IN_VCF and USING_VAR_NPZ is False:
        var_npz_outdict = {}
        var_npz_outdict['extra_covwin'] = WINDOW_SIZE
        var_npz_outdict['extra_varwin'] = VAR_WINDOW
        #
        for my_chr in var_kde_by_chr.keys():
            var_npz_outdict[f'kde_{my_chr}'] = var_kde_by_chr[my_chr]
        for my_chr in var_het_by_chr.keys():
            var_npz_outdict[f'het_{my_chr}'] = var_het_by_chr[my_chr]
            var_npz_outdict[f'hetinfo_{my_chr}'] = var_hetinfo_by_chr[my_chr]
        for my_chr in var_hom_by_chr.keys():
            var_npz_outdict[f'hom_{my_chr}'] = var_hom_by_chr[my_chr]
            var_npz_outdict[f'hominfo_{my_chr}'] = var_hominfo_by_chr[my_chr]
        # save it all together in a single npz
        np.savez_compressed(VAF_NPZ, vaf_format=2, var_filt_whitelist=','.join(VAR_FILT_WHITELIST), var_filt_blacklist=','.join(VAR_FILT_BLACKLIST), **var_npz_outdict)

    #
    # allele-specific copy number (see source/cn_caller.py for the model)
    #
    cnv_result = None
    if REPORT_COPYNUM:
        cnv_log2 = {c: plotted_cx_cy[c][1] for c in sorted_chr if c not in UNSTABLE_CHR}
        fit_chroms = [c for c in cnv_log2 if c not in EXCLUDE_JUST_FROM_COV]
        try:
            gc_by_chr = load_gc(GC_NPZ, WINDOW_SIZE, {c: len(v) for c, v in cnv_log2.items()}) if GC_NPZ else None
            cnv_result = call_sample(cnv_log2, var_het_by_chr, var_hetinfo_by_chr, var_hom_by_chr, var_hominfo_by_chr, WINDOW_SIZE,
                                     fit_chroms, bin_bp=CNV_WINDOW, anchor=RENORMALIZE_TUPLE, gc_by_chr=gc_by_chr,
                                     purity_range=(PURITY_MIN, PURITY_MAX), min_gq=CNV_MIN_GQ)
        except ValueError as e:
            deferred_msgs.append(f'Warning: copy-number calling failed: {e}')
        if cnv_result is not None:
            m = cnv_result['model']
            header = {'sample': SAMP_NAME, 'reference': REF_VERS, 'window_size': WINDOW_SIZE,
                      'median_coverage': f'{all_avg_cov[1]:.3f}',
                      'baseline_copies_at_median': f'{copies_at_level(0.0, m):.3f}',
                      'sex': {'male': 'M', 'female': 'F'}.get(cnv_result['sex'], 'unknown'), 'reviewed': '', 'notes': '',
                      'mode': cnv_result['mode'], 'purity': f'{m["p"]:.2f}',
                      'scale': f'{m["K"]} copies at log2 {m["r0"]:+.3f}', 'gc_corrected': 'yes' if GC_NPZ else 'no',
                      'coverage_at_baseline': f'{2.0 ** (avg_log2 + m["r0"]):.3f}',
                      'mean_ploidy': f'{cnv_result["ploidy"]:.3f}',
                      'overdispersion': cnv_result['rho'] if cnv_result['rho'] is not None else 'NA'}
            write_calls(CNV_TSV, cnv_result, header)
            with open(CNV_REPORT, 'w') as f:
                f.write(format_report(cnv_result, SAMP_NAME))
            deferred_msgs.append(f'copy number: baseline {m["K"]} ({cnv_result["mode"]}), purity {m["p"]:.2f}, mean ploidy {cnv_result["ploidy"]:.2f} -> {CNV_TSV}')

    #
    # whole genome plot (concatenated coverage)
    #
    plot_fn = f'{PLOT_DIR}cov_wholegenome{IMAGE_SUFFIX}'
    if SAMP_NAME:
        plot_fn = f'{PLOT_DIR}cov_wholegenome_{SAMP_NAME}{IMAGE_SUFFIX}'
    fig = mpl.figure(1, figsize=(30,10), dpi=200)
    gs = gridspec.GridSpec(4, 1, height_ratios=[4,4,4,3])
    #
    ax1 = mpl.subplot(gs[0])
    current_x_offset = 0
    current_color_ind = 0
    concat_var_matrix = None
    concat_het_dens = None
    concat_hom_dens = None
    concat_5mc_dens = None
    concat_dens_x = None # genome x-coordinates for the variant density track (same offsets as coverage)
    concat_5mc_x = None
    bed_region_polygons = []
    cnv_region_coords = []
    chrom_xticks_major = [0]
    chrom_xlabels_major = ['']
    chrom_xticks_minor = []
    chrom_xlabels_minor = []
    for my_chr in sorted_chr:
        if my_chr in UNSTABLE_CHR:
            continue
        my_color = CHROM_COLOR_CYCLE[current_color_ind % len(CHROM_COLOR_CYCLE)]
        (cx, cy) = plotted_cx_cy[my_chr]
        #
        if my_chr in var_kde_by_chr:
            Zvar = var_kde_by_chr[my_chr]
        else:
            Zvar = np.zeros((KDE_NUMPOINTS_VAF, n_windows(CONTIG_SIZES[my_chr], WINDOW_SIZE)), dtype='float')
        if my_chr in het_dens_by_chr:
            next_het_dens = het_dens_by_chr[my_chr]
        else:
            next_het_dens = np.zeros(n_windows(CONTIG_SIZES[my_chr], VAR_WINDOW), dtype='float')
        if my_chr in hom_dens_by_chr:
            next_hom_dens = hom_dens_by_chr[my_chr]
        else:
            next_hom_dens = np.zeros(n_windows(CONTIG_SIZES[my_chr], VAR_WINDOW), dtype='float')
        if my_chr in methylation_dens:
            next_5mc_dens = methylation_dens[my_chr]
        else:
            next_5mc_dens = np.zeros(n_windows(CONTIG_SIZES[my_chr], METHYL_WINDOW), dtype='float')
        # make sure every track spans exactly this chromosome's coverage windows
        Zvar = fit_to_length(Zvar, len(cx), axis=1, fill_value=0.0)
        next_dens_x = current_x_offset + VAR_WINDOW*np.arange(len(next_het_dens))
        next_5mc_x = current_x_offset + METHYL_WINDOW*np.arange(len(next_5mc_dens))
        #
        if concat_var_matrix is None:
            concat_var_matrix = Zvar
            concat_het_dens = next_het_dens
            concat_hom_dens = next_hom_dens
            concat_5mc_dens = next_5mc_dens
            concat_dens_x = next_dens_x
            concat_5mc_x = next_5mc_x
        else:
            concat_var_matrix = np.concatenate((concat_var_matrix, Zvar), axis=1)
            concat_het_dens = np.concatenate((concat_het_dens, next_het_dens), axis=0)
            concat_hom_dens = np.concatenate((concat_hom_dens, next_hom_dens), axis=0)
            concat_5mc_dens = np.concatenate((concat_5mc_dens, next_5mc_dens), axis=0)
            concat_dens_x = np.concatenate((concat_dens_x, next_dens_x), axis=0)
            concat_5mc_x = np.concatenate((concat_5mc_x, next_5mc_x), axis=0)
        #
        if my_chr in bed_regions:
            for (bed_start, bed_end, bed_annot) in bed_regions[my_chr]:
                xp = [bed_start + current_x_offset, bed_end + current_x_offset]
                yp = [-1, 1]
                bed_region_polygons.append(Polygon(np.array([[xp[0],yp[0]], [xp[0],yp[1]], [xp[1],yp[1]], [xp[1],yp[0]]]), closed=True))
        #
        if cnv_result is not None:
            for r in cnv_result['calls']:
                if r['chr'] == my_chr:
                    # lines at the parent state for subclonal calls (else the call's own state); boxes out to the cell average
                    line_state = r['parent'] if r['parent'] is not None else r['state']
                    if r['high']:
                        lines, box_ends = (HIGH_CN, None), None
                    else:
                        lines = (STATES[line_state].sum(), STATES[line_state, 1])
                        box_ends = (r['total_eff'], r['minor_eff']) if r['clonality'] == 'subclonal' else None
                    cnv_region_coords.append(([r['start'] + current_x_offset, r['end'] + current_x_offset], lines, box_ends, r['clonality']))
        #
        if my_chr in unstable_by_chr:
            mask_windows(cy, unstable_by_chr[my_chr], WINDOW_SIZE, mask_value=COV_YT[0] - 1.0)
        #
        mpl.scatter(cx + current_x_offset, cy, s=0.5, color=my_color)
        chrom_xticks_minor.append(current_x_offset + 0.5 * len(cx) * WINDOW_SIZE)
        chrom_xlabels_minor.append(my_chr)
        chrom_xticks_major.append(current_x_offset + len(cx) * WINDOW_SIZE)
        chrom_xlabels_major.append('')
        current_x_offset += len(cx) * WINDOW_SIZE
        current_color_ind += 1
    mpl.xticks(chrom_xticks_major, chrom_xlabels_major)
    mpl.xticks(chrom_xticks_minor, chrom_xlabels_minor, minor=True)
    mpl.xlim([0, current_x_offset])
    mpl.ylim(COV_YT[0], COV_YT[-1])
    mpl.grid(which='major', linestyle='--', alpha=0.6)
    mpl.ylabel('log2 cov change')
    # median is what the log2 values are normalized to (unless --renormalize was used)
    title_str = f'median coverage: {all_avg_cov[1]:0.3f} (mean: {all_avg_cov[0]:0.3f})'
    if RENORMALIZE_TUPLE is not None:
        title_str += f' - normalized to {RENORMALIZE_TUPLE[0]}:{RENORMALIZE_TUPLE[1]}-{RENORMALIZE_TUPLE[2]} = {RENORMALIZE_TUPLE[3]} copies'
    if cnv_result is not None:
        title_str += f' - copy number: baseline {cnv_result["model"]["K"]}, purity {cnv_result["model"]["p"]:.2f}, mean ploidy {cnv_result["ploidy"]:.2f}'
    if SAMP_NAME:
        title_str = f'{SAMP_NAME} - {title_str}'
    mpl.title(title_str)
    for tick in ax1.xaxis.get_minor_ticks():
        tick.tick1line.set_visible(False)
        tick.tick2line.set_visible(False)
    #
    ax2 = mpl.subplot(gs[1])
    Z = concat_var_matrix
    mpl.imshow(Z, origin='lower', extent=(0, Z.shape[1], 0, Z.shape[0]), aspect='auto', interpolation='nearest')
    mpl.axis([0,len(Z[0]),0,len(Z)])
    mpl.yticks(KDE_YT, KDE_YL)
    mpl.ylabel('BAF')
    for tick in ax2.xaxis.get_major_ticks():
        tick.tick1line.set_visible(False)
        tick.tick2line.set_visible(False)
        tick.label1.set_visible(False)
        tick.label2.set_visible(False)
    #
    ax3 = mpl.subplot(gs[2])
    scale_factor = 1000000 / VAR_WINDOW # variants per window --> variants per Mb
    if np.sum(concat_het_dens) > 0.0 or np.sum(concat_hom_dens) > 0.0:
        mpl.semilogy(concat_dens_x, concat_het_dens*scale_factor, color='blue', alpha=0.5)
        mpl.semilogy(concat_dens_x, concat_hom_dens*scale_factor, color='red', alpha=0.5)
    mpl.xticks(chrom_xticks_major, chrom_xlabels_major)
    #mpl.xticks(chrom_xticks_minor, chrom_xlabels_minor, minor=True)
    mpl.xlim(0, current_x_offset)
    mpl.ylim(min(10, scale_factor), 1000000) # lower bound: 1 variant per window
    mpl.grid(which='major', linestyle='--', alpha=0.6)
    mpl.ylabel('variants / Mb')
    for tick in ax3.xaxis.get_major_ticks():
        tick.tick1line.set_visible(False)
        tick.tick2line.set_visible(False)
    #
    ####ax4 = mpl.subplot(gs[3])
    ####mpl.scatter(concat_5mc_x, concat_5mc_dens, s=0.5, color='red', alpha=0.7)
    ####mpl.xlim(0, current_x_offset)
    ####mpl.ylim(0,100)
    ####mpl.ylabel('methylation %')
    ####ax4.xaxis.get_major_formatter().set_scientific(False)
    ####for tick in ax4.xaxis.get_major_ticks():
    ####    tick.tick1line.set_visible(False)
    ####    tick.tick2line.set_visible(False)
    ####    tick.label1.set_visible(False)
    ####    tick.label2.set_visible(False)
    #
    ####ax4 = mpl.subplot(gs[3])
    ####for bed_poly in bed_region_polygons:
    ####    ax4.add_collection(PatchCollection([bed_poly], color='green', alpha=0.8, linewidth=0))
    ####mpl.yticks([],[])
    ####mpl.xlim([0,current_x_offset])
    ####mpl.ylim([-1,1])
    ####ax4.xaxis.get_major_formatter().set_scientific(False)
    ####for tick in ax4.xaxis.get_major_ticks():
    ####    tick.tick1line.set_visible(False)
    ####    tick.tick2line.set_visible(False)
    ####    tick.label1.set_visible(False)
    ####    tick.label2.set_visible(False)
    #
    ax4 = mpl.subplot(gs[3])
    # total copies and minor allele copies as lines (no minor line where the total is 0). a subclonal call's lines are
    # at its parent state, with a box from there to the cell-averaged copy number: a box below the line is a loss, above
    # it a gain, and for a one-copy change its depth is the fraction of cells carrying it. uncertain calls: gray band
    for (cnv_x, (total, minor), box_ends, clonality) in cnv_region_coords:
        if clonality == 'uncertain':
            mpl.axvspan(cnv_x[0], cnv_x[1], color=CNV_UNCERTAIN_COLOR, linewidth=0, zorder=0)
        if box_ends is not None:
            for line_y, end_y, (box_color, box_alpha) in ((total, box_ends[0], CNV_TOTAL_BOX), (minor, box_ends[1], CNV_MINOR_BOX)):
                if abs(end_y - line_y) > 1e-6:
                    mpl.fill_between(cnv_x, [line_y, line_y], [end_y, end_y], color=box_color, alpha=box_alpha, linewidth=0, zorder=1)
        mpl.plot(cnv_x, [total, total], color=CNV_TOTAL_COLOR, linewidth=2, solid_capstyle='butt', zorder=3)
        if minor is not None and total > 0:
            mpl.plot(cnv_x, [minor, minor], color=CNV_MINOR_COLOR, linewidth=2, solid_capstyle='butt', zorder=2)
    if cnv_result is not None:
        legend_items = [mpl.Line2D([], [], color=CNV_TOTAL_COLOR, linewidth=2, label='total'),
                        mpl.Line2D([], [], color=CNV_MINOR_COLOR, linewidth=2, label='minor allele'),
                        Patch(color=CNV_TOTAL_BOX[0], alpha=CNV_TOTAL_BOX[1], label='subclonal change'),
                        Patch(color=CNV_UNCERTAIN_COLOR, label='uncertain')]
        mpl.legend(handles=legend_items, loc='upper right', ncol=4, fontsize=8, framealpha=0.8)
    mpl.xticks(chrom_xticks_major, chrom_xlabels_major)
    mpl.yticks(range(HIGH_CN + 1), [str(n) for n in range(HIGH_CN)] + [f'{HIGH_CN}+'])
    mpl.xlim([0, current_x_offset])
    mpl.ylim(-0.5, HIGH_CN + 0.5)
    mpl.grid(which='major', linestyle='--', alpha=0.6)
    mpl.ylabel('copies')
    for tick in ax4.xaxis.get_major_ticks():
        tick.tick1line.set_visible(False)
        tick.tick2line.set_visible(False)
    #
    mpl.tight_layout()
    mpl.savefig(plot_fn)
    mpl.close(fig)

    #
    # whole genome plot (stacked annotations)
    #
    pass

    with open(f'{OUT_DIR}region_coverage.tsv','w') as f:
        f.write('chr\tstart\tend\tregion\tmean_cov\tmedian_cov\tstd\n')
        f.write(f'-\t-\t-\twhole_genome\t{all_avg_cov[0]:0.3f}\t{all_avg_cov[1]:0.3f}\t{all_avg_cov[2]:0.3f}\n')
        for my_chr in sorted_chr:
            if my_chr in chr_avg_cov:
                (c_mean, c_median, c_std) = chr_avg_cov[my_chr]
                f.write(f'-\t-\t-\t{my_chr}\t{c_mean:0.3f}\t{c_median:0.3f}\t{c_std:0.3f}\n')
        for n in all_bed_result:
            f.write(f'{n[0]}\t{n[1]}\t{n[2]}\t{n[3]}\t{n[4]:0.3f}\t{n[5]:0.3f}\t{n[6]:0.3f}\n')

    sys.stdout.write(f' ({int(time.perf_counter() - tt_plots)} sec)\n')
    sys.stdout.flush()
    for msg in deferred_msgs:
        print(msg)


if __name__ == '__main__':
    main()
