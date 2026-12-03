#!/usr/bin/env python
import argparse
import joblib
import numpy as np
import pathlib

from source.bimodal_gaussian import fit_bimodal_gaussian
from source.ref_info         import REFFILE_NAMES
from source.util             import find_indices_in_range, makedir, n_windows, window_index


def depth_to_copy_number(depth, max_cn=5, deletion_threshold=-1.5):
    if depth < deletion_threshold:
        return 0
    expected = {cn: np.log2(cn / 2) for cn in range(1, max_cn + 1)}
    return min(expected, key=lambda cn: abs(expected[cn] - depth))


def main(raw_args=None):
    parser = argparse.ArgumentParser(description='call_cnv_from_npz.py')
    parser.add_argument('-i', type=str, required=True, help="* cov.npz",         metavar='')
    parser.add_argument('-v', type=str, required=True, help="* vaf.npz",         metavar='')
    parser.add_argument('-o', type=str, required=True, help="* output_dir/",     metavar='')
    parser.add_argument('-m', type=str, required=True, help="* hifi / illumina", metavar='')
    args = parser.parse_args()

    IN_COV = args.i
    IN_VAF = args.v
    OUT_DIR = args.o
    SVM_META = args.m
    if OUT_DIR[-1] != '/':
        OUT_DIR += '/'
    makedir(OUT_DIR)

    OUT_BED = OUT_DIR + 'cnv.bed'

    CNV_MINVAR = 1000000 # set arbitrarily high so only coverage is used. still need to iron out a new model for including variant data

    sim_path = str(pathlib.Path(__file__).resolve().parent)
    resource_dir = sim_path + '/resources/'

    if SVM_META not in ['hifi', 'illumina']:
        print('Error: -m must be hifi or illumina')
        exit(1)
    SVM_SCALAR = joblib.load(f'{resource_dir}svm_scaler_{SVM_META}.pkl')
    SVM_MODEL = joblib.load(f'{resource_dir}svm_classifier_{SVM_META}.pkl')

    #
    # read in coverage data
    #
    in_npz = np.load(IN_COV)
    REF_VERS = str(in_npz['ref_vers'])
    WINDOW_SIZE = int(in_npz['window_size'])
    sorted_chr = in_npz['sorted_chr'].tolist()
    covdat_by_ref = {k:in_npz[k] for k in sorted_chr}
    CONTIG_SIZES = REFFILE_NAMES[REF_VERS]
    bed_array_str = in_npz['bed_result']
    all_bed_result = [tuple(t(v) for t,v in zip([str, int, int, str, float, float, float], row)) for row in bed_array_str]
    if not all_bed_result:
        print('No BED data found, was one not specified when the npzs were generated?')
        exit(0)

    #
    # read in vaf data
    #
    in_npz = np.load(IN_VAF)
    VAR_WINDOW = int(in_npz['extra_varwin'])
    VAR_FILT_WHITELIST = str(in_npz['var_filt_whitelist']).split(',')
    VAR_FILT_BLACKLIST = str(in_npz['var_filt_blacklist']).split(',')
    var_kde_by_chr = {k:in_npz[f'kde_{k}'] for k in sorted_chr}
    var_het_by_chr = {k:in_npz[f'het_{k}'] for k in sorted_chr}
    var_hom_by_chr = {k:in_npz[f'hom_{k}'] for k in sorted_chr}

    #
    # compute het/hom variant densities
    #
    het_dens_by_chr = {}
    hom_dens_by_chr = {}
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
    # determine average coverage across bed regions
    #
    all_win = []
    for bed_tuple in all_bed_result:
        all_win.append(bed_tuple[4])
    all_avg_cov = (np.mean(all_win), np.median(all_win), np.std(all_win))
    if all_avg_cov[1] > 0.0:
        avg_log2 = np.log2(all_avg_cov[1])
    elif all_avg_cov[0] > 0.0:
        avg_log2 = np.log2(all_avg_cov[0])
    else:
        avg_log2 = 0.0

    #
    #
    #
    cnv_bed_out = []
    training_data_out = []

    for (my_chr, bed_pos_start, bed_pos_end, bed_annot, cov_mean, cov_median, cov_std) in all_bed_result:
        #
        sorted_het_coords = [int(n) for n in var_het_by_chr[my_chr][0,:]]
        sorted_het_vafs = [float(n) for n in var_het_by_chr[my_chr][1,:]]
        sorted_hom_coords = [int(n) for n in var_hom_by_chr[my_chr][0,:]]
        sorted_hom_vafs = [float(n) for n in var_hom_by_chr[my_chr][1,:]]
        #
        start_coords = bed_pos_start
        end_coords = bed_pos_end
        my_avg_cov = np.log2(cov_median) - avg_log2
        feature_cov = my_avg_cov
        if np.isneginf(feature_cov): # assume 0 copy region
            feature_cov = -2.0
        #
        (v_lb, v_ub) = find_indices_in_range(sorted_het_coords, start_coords, end_coords)
        my_window_hets = sorted_het_vafs[v_lb:v_ub]
        (v_lb_hom, v_ub_hom) = find_indices_in_range(sorted_hom_coords, start_coords, end_coords)
        my_window_homs = sorted_hom_vafs[v_lb_hom:v_ub_hom]
        if len(my_window_hets) + len(my_window_homs) > 0:
            my_hethom_frac = len(my_window_hets) / (len(my_window_hets) + len(my_window_homs))
        else:
            my_hethom_frac = -1.0
        #
        #print(my_chr, bed_pos_start, bed_pos_end, bed_annot, len(my_window_hets))
        #
        is_unstable = False
        svm_prediction = None
        have_variants = False
        if len(my_window_hets) >= CNV_MINVAR:
            have_variants = True
            with np.errstate(divide='ignore', invalid='ignore'):
                bimodal_fit = fit_bimodal_gaussian(np.array(my_window_hets))
            #print(bimodal_fit)
            if bimodal_fit is None or np.isnan(bimodal_fit['single_gaussian_log_likelihood']) or np.isnan(bimodal_fit['max_log_likelihood']) or np.isnan(bimodal_fit['single_gaussian_p-value']):
                is_unstable = True
            else:
                norm_ll_component_ratio = abs((bimodal_fit['component1_log_likelihood'] - bimodal_fit['component2_log_likelihood']) / len(my_window_hets))
            #
            # classification stuff
            #
            if is_unstable is False and bool(np.isnan(my_avg_cov)) is False:
                my_featurevec = [feature_cov,                                                         # log2_cov
                                 my_hethom_frac,                                                      # het_frac
                                 np.mean(my_window_hets),                                             # unimodal_u
                                 np.var(my_window_hets),                                              # unimodal_o2
                                 bimodal_fit['single_gaussian_log_likelihood'] / len(my_window_hets), # unimodal_nll
                                 abs(bimodal_fit['A']),                                               # bimodal_u_offset
                                 bimodal_fit['B'],                                                    # bimodal_o2
                                 bimodal_fit['max_log_likelihood'] / len(my_window_hets),             # bimodal_nll
                                 abs(norm_ll_component_ratio),                                        # nll_component_ratio
                                 bimodal_fit['single_gaussian_p-value']]                              # single_gaussian_pvalue
                training_data_out.append(['', my_chr, start_coords, end_coords] + my_featurevec)
                scaled_featurevec = SVM_SCALAR.transform(np.array(my_featurevec).reshape(1,-1)) # reshape to make a 2d matrix with a single sample
                svm_prediction = SVM_MODEL.predict(scaled_featurevec)[0]
                #print(my_chr, start_coords, end_coords, my_featurevec, svm_prediction)
        #
        # if not enough variants, just use coverage
        #
        else:
            svm_prediction = depth_to_copy_number(feature_cov)
        #
        if svm_prediction is not None:
            if svm_prediction == 6: # special case for LoH
                cnv_assignment = -1
            else:
                cnv_assignment = svm_prediction
            cnv_bed_out.append((my_chr, bed_pos_start, bed_pos_end, bed_annot, cnv_assignment, have_variants, feature_cov))

    with open(OUT_BED,'w') as f_out:
        for n in cnv_bed_out:
            my_gene = n[3].split(',')[0]
            f_out.write(f'{n[0]}\t{n[1]}\t{n[2]}\t{n[4]}\t{my_gene}\t{n[6]:0.3f}\n')


if __name__ == '__main__':
    main()
