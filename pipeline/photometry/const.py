BACKPHOT_PIPEMESH, BACKPHOT_UNCORR = "PIPEMESH", "UNCORR"  # BACKPHOT: mean correction of the catalog sky level
BACKPHOT_ANNULUS = "ANNULUS"
MESH_SKY_SEX_VARS = {"BACK_TYPE": "MANUAL", "BACK_VALUE": 0, "BACKPHOTO_TYPE": "GLOBAL"}  # a mean-mesh-subtracted coadd
LOCAL_SKY_SEX_VARS = {"BACK_TYPE": "AUTO", "BACK_VALUE": None, "BACKPHOTO_TYPE": "LOCAL"}

REFCATNAME = "GaiaXP"
QUERY_RADIUS = 1.0  # deg
MATCH_RADIUS = 1.0  # arcsec
PHOTFRACTION = 0.75
REF_MAG_LOWER = 12
REF_MAG_UPPER = 17.5

CLASS_STAR_CUT = 0.1  # source masks: CLASS_STAR below this is an extended source

# a single's estimator under 'mean': MEAN when R = D / D0 < ESTIMATOR_MAX_R; D0 [ADU] at SKYVAL [ADU], log-interpolated
ESTIMATOR_MAX_R, ESTIMATOR_MIN_BOXES = 2.0, 50
D0_SKYVAL = (0.36, 3.4, 6.3, 17, 26, 50, 100, 166, 4536)
D0_GAP = (0.55, 0.91, 1.22, 1.42, 1.56, 1.72, 1.81, 1.84, 1.92)

# single-frame annulus sky: radii in units of the 10" aperture radius, R_in = sqrt(R_0^2 + (K R_ext)^2)
ANNULUS_R0, ANNULUS_R1, ANNULUS_K = 1.5, 3.0, 4.0
ANNULUS_STAR_CLASS, ANNULUS_MIN_STARS = 0.9, 10
ANNULUS_MIN_PIXELS, ANNULUS_CLIP_SIGMA = 200, 10.0
ANNULUS_CORE_MIN_RADIUS, ANNULUS_GROWN_PX = 3.0, 1.0
ANNULUS_MAX_RIN = 128.0  # px, the mesh box scale: no annulus level beyond it
ANNULUS_NO_LEVEL, ANNULUS_EDGE, ANNULUS_GROWN, ANNULUS_KRON = 1, 2, 4, 8  # FLAGS_ANNULUS bits

HOTPANTS_NRX, HOTPANTS_NRY = 3, 2  # HOTPANTS -nrx -nry: independent kernel and background regions along x, y
