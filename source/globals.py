
REF_CHAR = 'MX=D'

CYTOBAND_COLORS = {'gneg':(255,255,255),
                   'gpos25':(225,204,230),
                   'gpos33':(200,162,209),
                   'gpos50':(175,119,187),
                   'gpos66':(150,94,162),
                   'gpos75':(124,68,136),
                   'gpos100':(90,55,103),
                   'acen':(139,112,144),
                   'stalk':(139,112,144),
                   'gvar':(231,214,234),
                   'mappability_gneg':(230,230,230),
                   'mappability_gpos50':(170,170,170)}
CYTOBAND_COLORS = {k:(v[0]/255.,v[1]/255.,v[2]/255.) for k,v in CYTOBAND_COLORS.items()}

CHROM_COLOR_CYCLE = [(32, 119, 184),
                     (245, 126, 19),
                     (43, 159, 44),
                     (214, 37, 42),
                     (143, 103, 182),
                     (139, 85, 78),
                     (226, 120, 194),
                     (126, 126, 126),
                     (189, 188, 36),
                     (27, 189, 210)]
CHROM_COLOR_CYCLE = [(v[0]/255.,v[1]/255.,v[2]/255.) for v in CHROM_COLOR_CYCLE]

# whole-genome cnv track: total (dark purple) and minor allele (medium blue) copy number lines. subclonal calls get
# translucent boxes in the same hues, from the parent state's line to the cell-averaged copy number; uncertain calls
# get a light gray background band
CNV_TOTAL_COLOR     = (61/255., 31/255., 107/255.)
CNV_MINOR_COLOR     = (58/255., 120/255., 201/255.)
CNV_TOTAL_BOX       = ((154/255., 124/255., 196/255.), 0.5)   # (color, alpha)
CNV_MINOR_BOX       = ((58/255., 120/255., 201/255.), 0.3)
CNV_UNCERTAIN_COLOR = (243/255., 243/255., 243/255.)

# mask these regions when computing average coverage
#  - 'mappability' was manually added to the cytoband file for regions short reads were struggling with
UNSTABLE_REGION = ['acen', 'gvar', 'stalk', 'mappability_gneg', 'mappability_gpos50']
# chromosomes skipped entirely (no plots, not in average coverage)
UNSTABLE_CHR = ['chrM']
# chromosomes that are plotted, but not used for determining average (diploid) coverage
EXCLUDE_JUST_FROM_COV = ['chrX', 'chrY']
# PARs (see ref_info.PAR_REGIONS) are masked from plots and coverage calculations.
# unlike the cytoband-derived unstable regions, they are masked without a buffer so that
# the X/Y-specific sequence right next to the boundary (e.g. SRY on chrY) remains visible.
MASK_PAR_REGIONS = True

COV_YT = range(-3,3+1)
COV_YL = [str(n) for n in COV_YT]
KDE_NUMPOINTS_VAF = 50
KDE_STD_VAF = 0.020*KDE_NUMPOINTS_VAF
KDE_STD_POS = 20000
KDE_YT = [0.0, 0.25*KDE_NUMPOINTS_VAF, 0.50*KDE_NUMPOINTS_VAF, 0.75*KDE_NUMPOINTS_VAF, KDE_NUMPOINTS_VAF]
KDE_YL = ['0%', '25%', '50%', '75%', '100%']
KDE_YL = ['0', '.25', '.50', '.75', '1']

IMAGE_SUFFIX = '.png'
