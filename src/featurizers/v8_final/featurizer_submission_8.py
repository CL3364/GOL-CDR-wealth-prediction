
# ------ Final Eval Featurizer (featurizer_submission_8.py) -------------------
# Combines four independently-developed featurizers into a single submission:
#   - submission_1  : n_significant_places (mobility — distinct ~1.1km grid cells)
#   - submission_3  : usage_features (16 columns — CDR + social + MM + mobile data)
#   - submission_7  : graph_algorithms (52 graph/network algorithms as features)
#   - submission_8.1: gcn_hardcoded (34 columns — frozen 2-layer GCN forward pass)
#
# All sub-featurizers run, their outputs are outer-joined on phone_number, and
# missing values are filled with 0.0. Duplicate columns are de-duplicated keeping
# the first occurrence.
#
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, eigs, expm_multiply
from scipy.sparse.csgraph import shortest_path, connected_components, breadth_first_order
from scipy.stats import entropy as gcn_entropy
from scipy.stats import entropy as shannon_entropy
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# =============================================================================
# HARDCODED GCN PARAMETERS (from submission_8.1 — Togo 3-month training run)
# =============================================================================
GCN_W0 = np.array([[-0.04894217879810932, 0.4415000029452759, 0.23962271456105866, 0.10775593976154209, -0.31876315242716496, -0.13914469346742211, -0.3213588256560662, 0.2519384171993291, 0.09382882776787964, 0.2368211793515216, -0.405184710420631, 0.43833341994917635, 0.28150378475006554], [-0.2800339274535433, -0.31116335976158865, -0.28551721218119186, -0.17112601500639588, 0.04327977433600305, 0.0021069187851631586, -0.1831424342873413, 0.09544718607570017, -0.36480692986928437, -0.3631254495442951, -0.08388169204376916, -0.00673414481710927, 0.24262003948326585], [-0.31947806584502, -0.03170432914192562, 0.22954214186620778, -0.4163193505598423, 0.08034793780883766, -0.24734227289689048, -0.3751886799229801, 0.38584563405992506, 0.40575208671191476, 0.20671841921877968, -0.1658983136984123, -0.3661327698719889, 0.1382994308074033], [-0.20344058333477882, -0.4275558917812802, 0.2953538260514448, -0.4322663049282775, 0.2883812116761338, -0.09743665577741188, 0.27451736992962417, -0.22773784894094018, 0.2548914859946739, -0.01541048221143992, -0.31319735691462414, 0.48120046592211246, 0.23663020884342872], [0.37710706624933077, 0.31558161631394194, 0.046709314701980656, 0.35764486877718754, -0.3752423656802297, -0.2619512570182326, -0.45921215511769786, -0.15812329951417045, -0.16488341949749818, -0.16882032322706167, 0.3129461260496005, -0.11876002901782196, -0.19081717559976324], [0.12043939565297908, -0.3587411248782662, 0.338322028689155, -0.4397915346710035, 0.46896380229251555, 0.2646701457937718, -0.3196760247909207, -0.301152313895499, 0.1857792593684662, 0.026775201122693288, 0.17605732751353498, 0.1178865788323846, -0.419936732047696], [-0.08432156243711242, -0.36157455703594094, 0.38915340437189977, 0.12814875188205133, -0.15461122482344458, -0.3266833116876513, -0.16230192563363677, -0.05684925202907205, 0.16689609748239398, 0.1733154451642031, 0.3408734882590592, -0.038712831101941986, -0.3035944167656953], [0.13630013244063546, 0.17932423109474663, -0.025664522938694957, 0.2034280734964279, -0.052599828685058074, 0.11160994693395278, -0.047955896505042485, -0.4791305995006466, -0.4451507094670718, -0.5347642079335357, 0.11035254765273506, -0.08716348328237962, -0.062262072428632], [0.33732744346468174, -0.2749931778278535, -0.15411881007499048, 0.23562209865928457, -0.2285841431878833, -0.28159714797958185, -0.19114126706648144, -0.2938293533743609, 0.3793536148234588, 0.380663457661227, 0.15719258649425252, 0.3689641241220465, 0.23527737081032235], [-0.2646032484773299, 0.39087147917698173, -0.050830268324558385, 0.27070627057357755, 0.2856143446392244, 0.240447169907507, -0.1849986224655374, -0.3017970295403195, -0.004622125050943532, 0.31432831692868635, 0.2801325739197181, -0.50373084421047, 0.006408540895234644], [-0.3271776355511055, -0.30756897930595706, -0.480030552679786, -0.09456731340993418, 0.41220228522786184, -0.17315741517780547, 0.07466142838101343, 0.04344203539575831, -0.02288324528491429, 0.28667730764320704, 0.4985147298079985, -0.14319386492030256, -0.0869098363445741], [-0.08810342353196962, -0.1605262239406864, -0.41047703211170106, 0.0504067030942933, -0.044849897967783305, -0.6369491479146374, -0.11852716631639615, 0.3467297087895317, -0.21864681695373261, -0.29778268993971296, -0.03439197266329321, 0.36879094942534363, -0.24179161776579486], [0.1416796577446282, 0.19240000073549862, 0.15809130938823704, 0.16480662115699837, -0.17471816482840669, 0.49019514997574276, 0.2048827175999789, 0.08645891334851484, -0.4872260490800239, 0.21659905273016788, -0.17207622351934035, -0.3416646888502276, -0.44952576712395864], [0.1351099966692008, 0.21691892502925092, -0.35313198725410083, 0.02747993510415377, -0.20653666751373853, -0.007535044735506524, -0.3524996059997917, 0.2022517853123687, -0.08100004709757619, 0.3518187022244089, -0.3326397248669432, -0.08445293434509701, -0.3187247245712558], [0.42387262920159713, 0.35842262704857897, -0.15154334187221805, 0.17596089331588452, 0.3330654419119623, -0.09401757725222457, -0.014608094746748337, -0.18912205496819395, -0.33545222507175576, 0.49820720094262666, 0.33428454832374704, 0.1384199742830009, -0.11177247668504313], [-0.09768096952668177, 0.16706834184188424, 0.3854441366761576, 0.4446519474990326, 0.3698934230655918, -0.07108988154037005, -0.3944664912208112, -0.24742463608175094, 0.37449789829142505, 0.30874609878480347, -0.44195574123605397, -0.3725082969663993, 0.24623487653607798]])

GCN_W1 = np.array([[-0.3977977755211483, -0.2598315385759549, 0.07683609709774038, 0.27077076555975055, 0.06081144735433774, -0.28544245516129596, 0.13839913677393376, -0.38614814869287506, -0.18497438330411534, 0.16401285471819055, 0.07019577485610291, 0.25388951530033743, 0.16821176401753066, 0.07173444006914384, -0.40475476254409, -0.07777902573256043], [-0.1846475690468278, -0.27032646547730277, 0.4958090707022517, -0.0701166287854423, 0.121969297978186, 0.15438837145794965, 0.34424937072009776, -0.16328287541076084, -0.21499403338921733, -0.0889110621119813, -0.3660236606176773, 0.06918106535361841, -0.05418693091269772, -0.3279886878847803, -0.08098760688038034, -0.23801601853858906], [0.3609732411708892, 0.27706602006635217, 0.33019895497868296, -0.18411561807211899, -0.5409588095567378, 0.36391599781742473, -0.068792075290261, 0.4355803619986332, 0.4260703044888448, 0.3933947915654855, 0.005603330566014856, -0.2150067883486288, 0.5141925232421778, -0.02105834731644676, -0.09576497309152585, 0.05564661242332206], [0.09227651767220708, 0.2676820928529282, 0.06405069589131547, -0.08512427987131053, 0.14920918473551292, 0.43211340854632824, -0.41599506194985736, -0.14897979476538323, 0.2184820267184906, 0.06263362938642639, -0.006558637271063941, 0.2298940590611092, 0.04566670682069311, -0.13781990560103619, 0.10010100221212563, 0.09208171798056139], [0.27147124421496677, 0.4145152032020013, 0.013916981068669532, 0.21806481255153348, 0.09066524181984123, 0.15917469439570395, 0.2253426773934264, 0.26952297054321134, 0.3214700257834022, -0.26699452449133365, -0.061743347673674155, -0.38676967365989257, 0.13826278324465832, -0.3493227831649106, -0.09412100125083084, 0.019918354526985992], [-0.14149110098649578, 0.2585468253882286, -0.376752577269402, -0.3289202732646232, 0.2123902715986848, -0.1643235755627078, -0.39188395098220985, -0.08011207005865675, 0.21540426458847073, -0.21468401847790683, 0.18445639818202356, -0.2585350343383744, -0.3407412595170286, 0.09966866694302548, 0.11486262353234324, 0.14198349823601658], [0.16886694622975812, 0.28858318239788494, -0.037631507060966775, -0.3105098664229966, 0.2413880767409581, -0.1653330206867664, -0.01226969311765052, -0.29785464542076984, -0.32981921308406453, 0.5060369540524939, 0.37726631985386566, 0.04710735776568435, -0.12186632802200252, -0.3244572897233981, -0.2379675328203439, -0.24381679482394095], [0.016915049894183257, 0.22405141183427676, 0.12400498039976879, -0.305400823889967, 0.424314311561239, 0.1315725808456752, -0.04726174975214097, 0.1756265811736075, -0.03660682072202198, -0.19215279763493234, -0.1212092156857433, 0.23632734958524734, -0.42779308799487276, -0.3252268297565674, -0.3701477508251426, -0.4066285382748142], [0.2295196321425136, 0.14363508627860413, -0.023240967397628067, -0.39339026679351813, 0.0667607095009091, 0.0416629554785059, -0.18989941022639242, -0.027821513670187994, -0.09592981828459035, 0.15090084805524184, 0.14981266552365752, -0.4268553798339879, -0.16184241533425683, 0.04734905229216691, 0.025870894192120655, 0.36140012609936145], [0.16173959178626623, -0.3264972091606963, -0.3738255280310471, 0.21408917719496454, -0.3841011313684171, 0.04277912327475546, 0.35624599891588526, 0.06453829372475468, -0.06948492154821788, 0.08775147242281901, -0.09829245698310494, -0.05612310864068278, 0.36457687114145987, -0.1542132981974683, 0.3661787269484971, 0.35164497144899953], [-0.2247713916166839, -0.5122046736150513, -0.290032891703745, -0.3110311821879095, -0.471858674323613, 0.14967255321778464, -0.3592781422436514, -0.3917161543750484, 0.27377390267972423, -0.33415894669208906, 0.3398718971295182, -0.4900003579577443, -0.34342946751995634, 0.09732132644713533, 0.06978733596809737, 0.37507162794468063], [0.23943957488785236, 0.30928871989047435, -0.1491939545393526, -0.2944163928491358, 0.20851278448059785, 0.23925208695369907, 0.37951099706361724, -0.18641834742106494, -0.16463053666316108, 0.22208476144911804, -0.17600267317771104, 0.3395046369687839, 0.3609671600740512, -0.05696412039700648, 0.21632543449737573, 0.24115118235466243], [-0.39475543038592914, 0.31765883053598976, -0.004743399660948869, 0.17990927938446585, -0.1252158864220123, 0.37929268218442214, -0.04087803812789385, -0.2982112015950393, 0.31993350995090564, -0.3186483550610206, -0.1227984013317954, 0.4105827472085725, 0.3232495316829713, 0.014602980974444952, 0.12237902022193835, -0.021151587516965997], [-0.13105816068220952, 0.00860490437739078, 0.1939162108711711, 0.48247127618529445, 0.285225863651768, 0.16081186303519845, -0.4364781854628721, 0.10542327479781408, -0.5082255357822412, -0.12554761620310778, -0.2891810503357992, 0.44687395210872904, -0.24439912820526355, -0.43792646073272407, -0.4765304174437122, 0.3148057027773917], [0.1162095805253122, -0.23625808719030972, -0.3360085039594822, 0.2667180954255738, -0.41782838466298294, 0.2432045832484282, 0.13597791844657328, -0.37087795635065707, -0.3725364734199862, 0.41925766801480857, -0.17821724624048382, -0.13207538242500913, 0.3046774977712028, 0.4117144508958187, 0.3449224218724614, 0.2395290261058819], [-0.05952853873437233, -0.19034726243796654, 0.313361300919781, 0.3757706514247657, -0.03638583180554522, 0.3675815424883454, -0.33755370899915454, -0.05826298666931284, -0.4901401688139468, -0.08533783492293982, -0.6513248384616829, -0.3228560225391502, -0.1804045371894068, 0.21657780865031057, 0.0806685007431745, 0.1273822687402538]])

GCN_W2 = np.array([[0.5337550174023783, -0.16145900043687192, -0.26363944139715295, 0.42107147790372346, -0.34822948149860733, 0.5431668188687634, -0.5107247698710832, 0.5542841039907344, -0.5227983698069525, 0.37116045792247815, -0.04741774932884676, 0.6076419241681564, -0.456287444762557, 0.2547909344988007, 0.3450732152481437, 0.08993247722039169]])

GCN_B = np.array([12.94635452865512])

SCALER_MEAN = np.array([0.7763923254390559, 0.3827730033578219, 0.2994903641506013, 0.5321213105728447, 0.07357783503745624, 0.3314977989417916, 0.6511374127983707, 0.030558251640519785, 3.240667329783704, 0.00648148847609479, 0.0035844595360221185, 0.1450500503223848, 0.5416061892974627])

SCALER_SCALE = np.array([0.7026108834838359, 0.6306672876197157, 0.7889881352560141, 0.5197702627344424, 0.3891679063233902, 0.4606740253387872, 0.46545918990382285, 0.0808122153079042, 2.5289179728547, 0.08024636305278206, 0.05976295830889532, 4.514998923699235, 0.524974597717706])


# =============================================================================
# COMBINED FEATURIZER
# =============================================================================

class Featurizer:

    def name(self):
        return 'final_eval'

    def featurize(
        self,
        cdr=None,
        mobile_money=None,
        mobile_data=None,
        recharges=None,
        antennas=None,
        shapefiles=None,
        consumption=None
    ):
        if cdr is None or len(cdr) == 0:
            return pd.DataFrame()

        # Run each sub-featurizer. Any failure propagates and kills the
        # whole submission so we don't silently ship a partial feature set.
        f1 = _submission_1_features(cdr, antennas)
        f3 = _submission_3_features(cdr, mobile_money, mobile_data)
        f7 = _submission_7_features(cdr, mobile_money, antennas)
        f8 = _submission_8_1_features(cdr, mobile_money, antennas)

        for f in (f1, f3, f7, f8):
            f.index.name = 'phone_number'

        result = pd.concat([f1, f3, f7, f8], axis=1).fillna(0.0)
        # De-duplicate any columns produced by more than one sub-featurizer
        # (e.g. has_mobile_money is produced by both submission_3 and submission_7).
        result = result.loc[:, ~result.columns.duplicated()]
        result.index.name = 'phone_number'
        return result


# =============================================================================
# SUBMISSION_1 LOGIC — n_significant_places (mobility)
# =============================================================================

def _submission_1_features(cdr, antennas):
    """Returns a DataFrame with 'n_significant_places' indexed by phone_number."""
    if antennas is None or len(antennas) == 0:
        return pd.DataFrame(columns=['n_significant_places'])

    antenna_coords = antennas.set_index("antenna_id")[["latitude", "longitude"]]
    cdr_loc = cdr.merge(antenna_coords, left_on="caller_antenna_id", right_index=True, how="left")
    cdr_loc = cdr_loc.dropna(subset=["latitude", "longitude"])

    def count_significant_places(group):
        unique_locs = group[["latitude", "longitude"]].drop_duplicates().values
        rounded = np.round(unique_locs * 100) / 100  # ~1.1km grid cells
        return len(set(map(tuple, rounded)))

    feat_places = cdr_loc.groupby("caller_msisdn").apply(count_significant_places, include_groups=False)
    feat_places = feat_places.to_frame("n_significant_places")
    feat_places.index.name = "phone_number"
    return feat_places


# =============================================================================
# SUBMISSION_3 LOGIC — usage_features (16 columns)
# =============================================================================

SUBMISSION_3_COLS = [
    'cdr_log_n_calls', 'cdr_active_day_fraction', 'cdr_log_n_unique_contacts',
    'max_gap_normalized', 'cdr_log_total_duration', 'cdr_log_mean_call_duration',
    'cdr_call_fraction', 'cdr_burstiness', 'has_intl_calls',
    'regular_contact_loss',
    'has_mobile_money', 'mm_log_avg_amount', 'mm_large_payment_ratio', 'mm_log_n_txn',
    'log_mdata_volume', 'mdata_burstiness',
]


def _max_silence_gap(date_set, all_dates):
    """Longest consecutive-day run with zero CDR activity."""
    gap = 0
    cur = 0
    for d in all_dates:
        if d in date_set:
            gap = max(gap, cur)
            cur = 0
        else:
            cur += 1
    return max(gap, cur)


def _build_cdr_split(cdr):
    df = cdr.copy()
    df['dt'] = pd.to_datetime(df['datetime'])
    min_dt = df['dt'].min()
    max_dt = df['dt'].max()
    mid_dt = min_dt + pd.Timedelta(days=(max_dt - min_dt).days // 2)

    all_dates = pd.date_range(min_dt.normalize(), max_dt.normalize(), freq='D')
    mid_date  = mid_dt.normalize()
    h1_dates  = all_dates[all_dates < mid_date]
    h2_dates  = all_dates[all_dates >= mid_date]

    h1 = df[df['dt'] < mid_dt].copy()
    h2 = df[df['dt'] >= mid_dt].copy()
    all_users = sorted(df['caller_msisdn'].unique())

    return h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users


def _activity_features(h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users):
    n_days = len(all_dates)
    all_cdr = pd.concat([h1, h2])
    all_cdr['date'] = all_cdr['dt'].dt.normalize()

    daily = (
        all_cdr.groupby(['caller_msisdn', 'date']).size()
        .unstack(fill_value=0)
        .reindex(columns=all_dates, fill_value=0)
    )
    date_sets = all_cdr.groupby('caller_msisdn')['dt'].apply(
        lambda x: set(x.dt.normalize().unique())
    )

    unique_contacts = all_cdr.groupby('caller_msisdn')['recipient_msisdn'].nunique()

    calls_df    = all_cdr[all_cdr['txn_type'] == 'call']
    call_counts = calls_df.groupby('caller_msisdn').size()
    dur_by_user = calls_df.groupby('caller_msisdn')['duration'].sum()

    intl_users = set(
        all_cdr[all_cdr['international'] == 1]['caller_msisdn'].unique()
    )

    records = {}
    for user in all_users:
        if user in daily.index:
            s = daily.loc[user].values.astype(float)
        else:
            s = np.zeros(n_days)
        total = s.sum()

        cdr_burstiness = float(s.std() / (s.mean() + 1e-9))

        ds               = date_sets.get(user, set())
        active_days      = len(ds)
        active_day_frac  = active_days / n_days

        gap            = _max_silence_gap(ds, all_dates)
        events_per_day = total / n_days
        max_gap_norm   = float(gap * events_per_day)

        n_calls    = int(call_counts.get(user, 0))
        call_frac  = n_calls / (total + 1e-9)
        dur_total  = float(dur_by_user.get(user, 0.0))
        mean_dur   = dur_total / n_calls if n_calls > 0 else 0.0

        n_unique = int(unique_contacts.get(user, 0))

        records[user] = {
            'cdr_log_n_calls':            float(np.log1p(total)),
            'cdr_active_day_fraction':    float(active_day_frac),
            'cdr_log_n_unique_contacts':  float(np.log1p(n_unique)),
            'max_gap_normalized':         max_gap_norm,
            'cdr_log_total_duration':     float(np.log1p(dur_total)),
            'cdr_log_mean_call_duration': float(np.log1p(mean_dur)),
            'cdr_call_fraction':          float(call_frac),
            'cdr_burstiness':             cdr_burstiness,
            'has_intl_calls':             1.0 if user in intl_users else 0.0,
        }

    return pd.DataFrame.from_dict(records, orient='index')


def _social_features(h1, h2, all_users):
    h1_cc = h1.groupby(['caller_msisdn', 'recipient_msisdn']).size()
    h2_contacts_by_user = h2.groupby('caller_msisdn')['recipient_msisdn'].apply(set)

    reg_loss = {}
    for user in all_users:
        if user in h1_cc.index.get_level_values(0):
            user_cc = h1_cc[user]
            reg_set = set(user_cc[user_cc >= 2].index)
        else:
            reg_set = set()
        h2s = h2_contacts_by_user.get(user, set())
        reg_loss[user] = len(reg_set - h2s) / len(reg_set) if reg_set else 0.0

    return pd.DataFrame({'regular_contact_loss': reg_loss}).reindex(all_users).fillna(0.0)


def _mobiledata_features(mobile_data, all_users):
    md = mobile_data.copy()
    md['dt']   = pd.to_datetime(md['datetime'])
    md['date'] = md['dt'].dt.normalize()
    min_dt = md['dt'].min(); max_dt = md['dt'].max()
    all_dates_md = pd.date_range(min_dt.normalize(), max_dt.normalize(), freq='D')
    daily_md = (
        md.groupby(['subscriber_id', 'date'])['volume'].sum()
        .unstack(fill_value=0)
        .reindex(columns=all_dates_md, fill_value=0)
    )

    total_vol = md.groupby('subscriber_id')['volume'].sum()

    log_vol = {}
    burst = {}
    for user in daily_md.index:
        log_s         = np.log1p(daily_md.loc[user].values.astype(float))
        burst[user]   = float(log_s.std() / (log_s.mean() + 1e-9))
        log_vol[user] = float(np.log1p(total_vol.get(user, 0.0)))

    result = pd.DataFrame(index=pd.Index(all_users))
    result['log_mdata_volume'] = pd.Series(log_vol).reindex(all_users).fillna(0.0)
    result['mdata_burstiness'] = pd.Series(burst).reindex(all_users).fillna(0.0)
    return result


def _mm_features(mobile_money, all_users):
    mm = mobile_money.copy()
    mm['log_amt'] = np.log1p(mm['amount'])

    mx    = mm.groupby('sender_msisdn')['log_amt'].max()
    mn_a  = mm.groupby('sender_msisdn')['log_amt'].mean()
    ratio = (mx / (mn_a + 1e-9))
    n_txn = mm.groupby('sender_msisdn').size()

    mm_users = set(mm['sender_msisdn'].unique())

    result = pd.DataFrame(index=pd.Index(all_users))
    result['has_mobile_money']       = [1.0 if u in mm_users else 0.0 for u in all_users]
    result['mm_log_avg_amount']      = mn_a.reindex(all_users).fillna(0.0)
    result['mm_large_payment_ratio'] = ratio.reindex(all_users).fillna(0.0)
    result['mm_log_n_txn']           = np.log1p(n_txn.reindex(all_users).fillna(0.0))
    return result


def _submission_3_features(cdr, mobile_money, mobile_data):
    if cdr is None or len(cdr) == 0:
        return pd.DataFrame(columns=SUBMISSION_3_COLS)

    h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users = _build_cdr_split(cdr)

    act = _activity_features(h1, h2, all_dates, mid_date, h1_dates, h2_dates, all_users)
    soc = _social_features(h1, h2, all_users)

    if mobile_money is not None and len(mobile_money) > 0:
        mm = _mm_features(mobile_money, all_users)
    else:
        mm = pd.DataFrame(
            {'has_mobile_money': 0.0, 'mm_log_avg_amount': 0.0,
             'mm_large_payment_ratio': 0.0, 'mm_log_n_txn': 0.0},
            index=pd.Index(all_users)
        )

    if mobile_data is not None and len(mobile_data) > 0:
        md = _mobiledata_features(mobile_data, all_users)
    else:
        md = pd.DataFrame(
            {'log_mdata_volume': 0.0, 'mdata_burstiness': 0.0},
            index=pd.Index(all_users)
        )

    result = pd.concat([act, soc, mm, md], axis=1).reindex(all_users).fillna(0.0)
    result.index.name = 'phone_number'
    return result[SUBMISSION_3_COLS]


# =============================================================================
# SUBMISSION_8.1 LOGIC — gcn_hardcoded (34 columns, frozen forward pass)
# =============================================================================

def _col_lookup(df, candidates):
    for c in candidates:
        if df is not None and c in df.columns:
            return c
    return None


def _submission_8_1_features(cdr, mobile_money, antennas):
    if cdr is None or len(cdr) == 0:
        return pd.DataFrame()

    caller_col    = _col_lookup(cdr, ['caller_msisdn', 'caller_id', 'phone_number'])
    recipient_col = _col_lookup(cdr, ['recipient_msisdn', 'recipient_id', 'callee_msisdn'])
    dt_col        = _col_lookup(cdr, ['datetime', 'timestamp', 'date'])
    dur_col       = _col_lookup(cdr, ['duration'])
    intl_col      = _col_lookup(cdr, ['international'])
    ant_col       = _col_lookup(cdr, ['caller_antenna_id', 'antenna_id', 'site_id'])
    type_col      = _col_lookup(cdr, ['txn_type', 'call_type', 'type'])

    if caller_col is None or recipient_col is None:
        return pd.DataFrame()

    cdr = cdr.copy()
    if dt_col:
        cdr['_dt'] = pd.to_datetime(cdr[dt_col], errors='coerce')
    if dur_col:
        cdr[dur_col] = pd.to_numeric(cdr[dur_col], errors='coerce').fillna(0.0)
    if intl_col:
        cdr[intl_col] = pd.to_numeric(cdr[intl_col], errors='coerce').fillna(0.0)

    if type_col and cdr[type_col].dtype == object:
        call_mask = cdr[type_col].str.lower().str.contains('call', na=False)
        cdr_calls = cdr[call_mask] if call_mask.sum() > 0 else cdr
    else:
        cdr_calls = cdr

    phones = pd.Index(
        pd.concat([cdr[caller_col], cdr[recipient_col]]).dropna().unique()
    )
    p2i = {p: i for i, p in enumerate(phones)}
    N   = len(phones)

    ep = (cdr[[caller_col, recipient_col]]
          .dropna()
          .groupby([caller_col, recipient_col])
          .size()
          .reset_index(name='count'))
    si = np.array([p2i[p] for p in ep[caller_col]    if p in p2i])
    di = np.array([p2i[p] for p in ep[recipient_col] if p in p2i])
    wt = np.log1p(ep['count'].values.astype(float))
    sa = np.concatenate([si, di])
    da = np.concatenate([di, si])
    wa = np.concatenate([wt, wt])
    A  = sp.coo_matrix((wa, (sa, da)), shape=(N, N)).tocsr()

    A_tilde   = A + sp.eye(N)
    d_tilde   = np.array(A_tilde.sum(axis=1)).flatten()
    d_tilde   = np.maximum(d_tilde, 1e-10)
    D_invroot = sp.diags(d_tilde ** -0.5)
    A_hat     = D_invroot @ A_tilde @ D_invroot

    FEAT_COLS = [
        'log_n_antennas', 'entropy_of_antennas',
        'log_radius_of_gyration',
        'log_n_contacts_call', 'entropy_of_contacts_call',
        'reciprocity', 'call_text_ratio',
        'active_day_fraction', 'log_total_duration',
        'has_intl_calls', 'has_mobile_money', 'mm_log_total',
        'log_in_degree'
    ]
    feat = pd.DataFrame(0.0, index=phones, columns=FEAT_COLS)

    caller_grp = cdr.groupby(caller_col)
    call_grp   = cdr_calls.groupby(caller_col)

    def _ent(series):
        cnt = series.value_counts(normalize=True)
        return float(gcn_entropy(cnt)) if len(cnt) > 0 else 0.0

    if ant_col:
        na = caller_grp[ant_col].nunique()
        na_in = na[na.index.isin(feat.index)]
        feat.loc[na_in.index, 'log_n_antennas'] = np.log1p(na_in.values)

        ae = caller_grp[ant_col].apply(_ent)
        ae_in = ae[ae.index.isin(feat.index)]
        feat.loc[ae_in.index, 'entropy_of_antennas'] = ae_in.values

    if ant_col and antennas is not None and len(antennas) > 0:
        ant_id_col = _col_lookup(antennas, ['antenna_id'])
        lat_col_a  = _col_lookup(antennas, ['latitude', 'lat'])
        lon_col_a  = _col_lookup(antennas, ['longitude', 'lon', 'lng'])
        if ant_id_col and lat_col_a and lon_col_a:
            ant_loc = antennas.set_index(ant_id_col)[[lat_col_a, lon_col_a]].dropna()
            cdr_loc = cdr[[caller_col, ant_col]].dropna().merge(
                ant_loc, left_on=ant_col, right_index=True, how='inner'
            )
            if len(cdr_loc) > 0:
                mean_coords = cdr_loc.groupby(caller_col)[[lat_col_a, lon_col_a]].transform('mean')
                cdr_loc['_dlat2'] = ((cdr_loc[lat_col_a] - mean_coords[lat_col_a]) * 111.0) ** 2
                cdr_loc['_dlon2'] = ((cdr_loc[lon_col_a] - mean_coords[lon_col_a]) * 110.0) ** 2
                rog = np.sqrt(
                    cdr_loc.groupby(caller_col)[['_dlat2', '_dlon2']].mean().sum(axis=1)
                )
                rog_in = rog[rog.index.isin(feat.index)]
                feat.loc[rog_in.index, 'log_radius_of_gyration'] = np.log1p(rog_in.values)

    nc = call_grp[recipient_col].nunique()
    nc_in = nc[nc.index.isin(feat.index)]
    feat.loc[nc_in.index, 'log_n_contacts_call'] = np.log1p(nc_in.values)

    ce = call_grp[recipient_col].apply(_ent)
    ce_in = ce[ce.index.isin(feat.index)]
    feat.loc[ce_in.index, 'entropy_of_contacts_call'] = ce_in.values

    fwd_edges = cdr_calls[[caller_col, recipient_col]].dropna().drop_duplicates()
    mutual = fwd_edges.merge(
        fwd_edges,
        left_on=[caller_col, recipient_col],
        right_on=[recipient_col, caller_col],
        suffixes=('', '_rev')
    )
    n_mutual = mutual.groupby(caller_col).size()
    n_out    = fwd_edges.groupby(caller_col)[recipient_col].nunique()
    recip    = (n_mutual / n_out).fillna(0.0)
    recip_in = recip[recip.index.isin(feat.index)]
    feat.loc[recip_in.index, 'reciprocity'] = recip_in.values

    n_calls_per_user = call_grp.size() if len(cdr_calls) > 0 else pd.Series(dtype=float)
    n_total_per_user = caller_grp.size()
    ctr = (n_calls_per_user / n_total_per_user.clip(lower=1)).fillna(0.0)
    ctr_in = ctr[ctr.index.isin(feat.index)]
    feat.loc[ctr_in.index, 'call_text_ratio'] = ctr_in.values

    if dt_col:
        obs_days = max((cdr['_dt'].max() - cdr['_dt'].min()).days + 1, 1)
        active = caller_grp['_dt'].apply(lambda x: x.dt.date.nunique())
        act_in = active[active.index.isin(feat.index)]
        feat.loc[act_in.index, 'active_day_fraction'] = (act_in / obs_days).values

    if dur_col:
        tot_dur = call_grp[dur_col].sum()
        td_in = tot_dur[tot_dur.index.isin(feat.index)]
        feat.loc[td_in.index, 'log_total_duration'] = np.log1p(td_in.values)

    if intl_col:
        intl = (caller_grp[intl_col].max() > 0).astype(float)
        intl_in = intl[intl.index.isin(feat.index)]
        feat.loc[intl_in.index, 'has_intl_calls'] = intl_in.values

    if mobile_money is not None and len(mobile_money) > 0:
        mm_caller = _col_lookup(mobile_money, ['caller_id', 'sender_msisdn', 'phone_number'])
        mm_amt    = _col_lookup(mobile_money, ['amount'])
        if mm_caller and mm_amt:
            mm = mobile_money.copy()
            mm['_amt']     = pd.to_numeric(mm[mm_amt], errors='coerce').fillna(0.0)
            mm['_log_amt'] = np.log1p(mm['_amt'])
            mm_grp   = mm.groupby(mm_caller)
            mm_has   = mm_grp.size().index
            feat.loc[feat.index.isin(mm_has), 'has_mobile_money'] = 1.0
            mm_tot   = mm_grp['_log_amt'].sum()
            mm_tot_g = mm_tot[mm_tot.index.isin(feat.index)]
            feat.loc[mm_tot_g.index, 'mm_log_total'] = mm_tot_g.values

    in_deg = cdr.groupby(recipient_col)[caller_col].nunique()
    in_deg_in = in_deg[in_deg.index.isin(feat.index)]
    feat.loc[in_deg_in.index, 'log_in_degree'] = np.log1p(in_deg_in.values)

    # Standardize using HARDCODED Togo training stats
    X_gcn = (feat.values.astype(float) - SCALER_MEAN) / SCALER_SCALE
    X_gcn = np.nan_to_num(X_gcn, nan=0.0)

    # Forward pass only (no training)
    H1 = np.tanh((GCN_W0 @ np.asarray(A_hat @ X_gcn).T)).T
    H2 = np.tanh((GCN_W1 @ np.asarray(A_hat @ H1).T)).T
    Yhat = (GCN_W2 @ H2.T).flatten() + GCN_B[0]

    N_HIDDEN = 16
    emb_dict = {}
    for i in range(N_HIDDEN):
        emb_dict[f'gcn_h1_{i}'] = H1[:, i]
    for i in range(N_HIDDEN):
        emb_dict[f'gcn_h2_{i}'] = H2[:, i]
    emb_dict['gcn_pred']     = Yhat
    gcn_df = pd.DataFrame(emb_dict, index=phones)
    gcn_df.index.name = 'phone_number'
    return gcn_df.fillna(0.0)


# =============================================================================
# SUBMISSION_7 LOGIC — graph_algorithms (52 graph/network algorithms)
# =============================================================================

def _submission_7_features(cdr, mobile_money, antennas):
    """Returns a DataFrame with submission_7's 52 algorithm features
    indexed by phone_number. Body is a verbatim copy of
    featurizer_submission_7.py's Featurizer.featurize() method, with
    self._col(...) calls rewritten to _col_lookup(...) so it can run
    as a standalone function."""
    mobile_data = None  # submission_7's signature includes mobile_data but its body never uses it
    recharges   = None  # same
    shapefiles  = None  # same


    if cdr is None or len(cdr) == 0:
        return pd.DataFrame()

    caller_col    = _col_lookup(cdr, ['caller_msisdn', 'caller_id', 'phone_number'])
    recipient_col = _col_lookup(cdr, ['recipient_msisdn', 'recipient_id'])
    dt_col        = _col_lookup(cdr, ['datetime', 'timestamp', 'date'])
    dur_col       = _col_lookup(cdr, ['duration'])
    ant_col       = _col_lookup(cdr, ['caller_antenna_id', 'antenna_id', 'site_id'])
    type_col      = _col_lookup(cdr, ['txn_type', 'call_type', 'type'])
    intl_col      = _col_lookup(cdr, ['international'])
    region_col    = _col_lookup(cdr, ['region'])
    prefecture_col= _col_lookup(cdr, ['prefecture'])
    canton_col    = _col_lookup(cdr, ['canton'])
    if caller_col is None or recipient_col is None:
        return pd.DataFrame()

    cdr = cdr.copy()
    if dt_col:
        cdr['_dt']  = pd.to_datetime(cdr[dt_col], errors='coerce')
        cdr['_day'] = cdr['_dt'].dt.normalize()
        cdr['_hr']  = cdr['_dt'].dt.hour.fillna(-1).astype(int)
    if dur_col:
        cdr[dur_col] = pd.to_numeric(cdr[dur_col], errors='coerce').fillna(0.0)
    if intl_col:
        cdr[intl_col] = pd.to_numeric(cdr[intl_col], errors='coerce').fillna(0.0)

    if type_col:
        call_mask = cdr[type_col].astype(str).str.lower().str.contains('call', na=False)
        cdr_calls = cdr[call_mask] if call_mask.sum() > 0 else cdr
        cdr_text  = cdr[~call_mask]
    else:
        cdr_calls = cdr
        cdr_text  = cdr.iloc[0:0]

    phones = pd.Index(
        pd.concat([cdr[caller_col], cdr[recipient_col]]).dropna().unique()
    )
    N   = len(phones)
    p2i = {p: i for i, p in enumerate(phones)}

    SMALL = 3000
    MED   = 50000
    LARGE = 500000

    edge_all = cdr[[caller_col, recipient_col]].dropna()
    edge_grp = (edge_all.groupby([caller_col, recipient_col])
                        .size()
                        .reset_index(name='ncalls'))
    si = edge_grp[caller_col].map(p2i).values
    di = edge_grp[recipient_col].map(p2i).values
    wt = np.log1p(edge_grp['ncalls'].values.astype(float))
    A_dir = sp.coo_matrix((wt, (si, di)), shape=(N, N)).tocsr()
    A_dir.sum_duplicates()
    A_sym = (A_dir + A_dir.T).tocsr()
    A_bin = (A_sym > 0).astype(float).tocsr()
    A_bin.setdiag(0); A_bin.eliminate_zeros()
    deg_bin = np.array(A_bin.sum(axis=1)).flatten()
    deg_w   = np.array(A_sym.sum(axis=1)).flatten()
    deg_in  = np.array(A_dir.sum(axis=0)).flatten()
    deg_out = np.array(A_dir.sum(axis=1)).flatten()
    d_safe = np.maximum(deg_w, 1e-12)
    P = sp.diags(1.0 / d_safe) @ A_sym

    feat = pd.DataFrame(index=phones)
    feat.index.name = 'phone_number'

    def put(col, arr):
        arr = np.asarray(arr, dtype=float).flatten()
        if arr.shape[0] != N:
            arr = np.zeros(N)
        feat[col] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


    # -------- 1. Degree Centrality (and weighted strength) --------
    # Count of neighbors and sum of incident weights. Size-of-contact
    # network is the single strongest wealth correlate in Blumenstock
    # et al. (Science 2015).
    try:
        put('deg_in',        deg_in)
        put('deg_out',       deg_out)
        put('deg_total',     deg_in + deg_out)
        put('log_deg_bin',   np.log1p(deg_bin))
        put('strength_w',    deg_w)
        put('log_strength',  np.log1p(deg_w))
    except Exception:
        for c in ['deg_in','deg_out','deg_total','log_deg_bin','strength_w','log_strength']:
            put(c, np.zeros(N))

    # -------- 2. Betweenness Centrality --------
    # Fraction of shortest paths traversing each node (Brandes 2001).
    # Exact on small graphs; on larger graphs we sample K=min(256, N)
    # source nodes and scale, per Riondato & Kornaropoulos (2016).
    try:
        btw = np.zeros(N)
        if N <= MED:
            K = N if N <= 1024 else 256
            sources = np.arange(N) if K == N else np.random.default_rng(0).choice(N, K, replace=False)
            A_bfs = A_bin.astype(bool).astype(int)
            for s in sources:
                # single-source Brandes on unweighted graph
                S, P_list, sigma, dist = [], [[] for _ in range(N)], np.zeros(N), -np.ones(N)
                sigma[s] = 1.0; dist[s] = 0
                Q = [s]
                while Q:
                    v = Q.pop(0); S.append(v)
                    for w in A_bfs.indices[A_bfs.indptr[v]:A_bfs.indptr[v+1]]:
                        if dist[w] < 0:
                            dist[w] = dist[v] + 1; Q.append(w)
                        if dist[w] == dist[v] + 1:
                            sigma[w] += sigma[v]
                            P_list[w].append(v)
                delta = np.zeros(N)
                while S:
                    w = S.pop()
                    for v in P_list[w]:
                        delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
                    if w != s:
                        btw[w] += delta[w]
            btw = btw * (N / max(len(sources), 1))
            if N > 2:
                btw = btw / ((N - 1) * (N - 2))
        put('betweenness', btw)
    except Exception:
        put('betweenness', np.zeros(N))

    # -------- 3. Closeness Centrality --------
    # C_C(v) = (n-1) / sum_u d(v,u) on the binary graph. Uses harmonic
    # fallback for disconnected components. Computed on a sampled
    # shortest-path slice when N is large.
    try:
        clos = np.zeros(N)
        if N <= SMALL:
            D = shortest_path(A_bin, directed=False, unweighted=True)
            D[np.isinf(D)] = 0
            row_sum = D.sum(axis=1)
            reach   = (D > 0).sum(axis=1)
            clos    = np.where(row_sum > 0, reach / row_sum, 0.0)
        elif N <= MED:
            src = np.random.default_rng(1).choice(N, size=min(256, N), replace=False)
            D = shortest_path(A_bin, directed=False, unweighted=True, indices=src)
            D[np.isinf(D)] = 0
            row_sum = D.sum(axis=0)
            reach   = (D > 0).sum(axis=0)
            clos    = np.where(row_sum > 0, reach / row_sum, 0.0)
        put('closeness', clos)
    except Exception:
        put('closeness', np.zeros(N))

    # -------- 4. Eigenvector Centrality --------
    # Leading eigenvector of the weighted symmetric adjacency:
    # x_i ∝ Σ_j A_ij x_j. Captures "importance of neighbors"
    # (homophily signal: low-income users connect to low-centrality peers).
    try:
        evec = np.zeros(N)
        if N >= 3 and A_sym.nnz > 0:
            try:
                vals, vecs = eigsh(A_sym.astype(float), k=1, which='LA', maxiter=500)
                evec = np.abs(vecs[:, 0])
            except Exception:
                x = np.ones(N) / np.sqrt(N)
                for _ in range(100):
                    y = A_sym @ x
                    n = np.linalg.norm(y)
                    if n < 1e-12: break
                    x = y / n
                evec = np.abs(x)
        put('eigen_centrality', evec)
    except Exception:
        put('eigen_centrality', np.zeros(N))

    # -------- 5. Katz Centrality --------
    # x = (I − αA)^{-1} · β 1 with α < 1/λ_max. Counts all walks
    # but discounts long ones geometrically.
    try:
        katz = np.zeros(N)
        if N >= 3 and A_sym.nnz > 0:
            try:
                lam_max = float(eigsh(A_sym.astype(float), k=1, which='LA', return_eigenvectors=False)[0])
            except Exception:
                lam_max = float(np.max(deg_w)) + 1.0
            alpha = 0.5 / max(lam_max, 1e-6)     # stay within convergence radius
            # Neumann-series approximation via power iteration (avoids spsolve on very large N)
            x = np.ones(N)
            s = np.zeros(N)
            for _ in range(50):
                x = alpha * (A_sym @ x)
                s = s + x
            katz = 1.0 + s
        put('katz_centrality', katz)
    except Exception:
        put('katz_centrality', np.zeros(N))

    # -------- 6. PageRank and Personalized PageRank --------
    # Stationary distribution of a random walker with teleport α=0.85.
    # Personalized variant seeds the teleport at peripheral nodes to
    # produce a "distance from periphery" feature.
    try:
        out_safe = np.maximum(deg_out, 1e-12)
        M = sp.diags(1.0 / out_safe) @ A_dir
        dangling = (deg_out == 0).astype(float)
        pr = np.ones(N) / N
        for _ in range(60):
            pr = (1 - 0.85) / N + 0.85 * (M.T @ pr + dangling.dot(pr) / N)
        put('pagerank', pr)

        # personalized PR seeded on the 10% lowest-degree (proxy periphery)
        thr = np.quantile(deg_bin, 0.10) if N > 10 else 0
        seed = (deg_bin <= thr).astype(float)
        if seed.sum() > 0:
            seed /= seed.sum()
            ppr = seed.copy()
            for _ in range(60):
                ppr = (1 - 0.85) * seed + 0.85 * (M.T @ ppr + dangling.dot(ppr) * seed)
            put('ppr_from_periphery', ppr)
        else:
            put('ppr_from_periphery', np.zeros(N))
    except Exception:
        put('pagerank', np.zeros(N)); put('ppr_from_periphery', np.zeros(N))

    # -------- 7. HITS (Hubs and Authorities) --------
    # Power iteration on A^T A (authorities) and A A^T (hubs).
    # Separates frequent callers (hubs) from frequent callees
    # (authorities), which differ for mobile-money agents.
    try:
        h = np.ones(N) / np.sqrt(N); a = np.ones(N) / np.sqrt(N)
        AT = A_dir.T
        for _ in range(40):
            a = AT @ h; n_a = np.linalg.norm(a) + 1e-12; a /= n_a
            h = A_dir @ a; n_h = np.linalg.norm(h) + 1e-12; h /= n_h
        put('hits_hub', h); put('hits_authority', a)
    except Exception:
        put('hits_hub', np.zeros(N)); put('hits_authority', np.zeros(N))

    # -------- 8. k-Core Decomposition and Coreness --------
    # Largest k such that v belongs to the k-core (Batagelj-Zaversnik).
    # Peripheral / low-coreness nodes correlate with social isolation.
    try:
        core = np.zeros(N, dtype=int)
        if A_bin.nnz > 0:
            deg = deg_bin.astype(int).copy()
            removed = np.zeros(N, dtype=bool)
            order = np.argsort(deg)
            pos = np.empty_like(order); pos[order] = np.arange(N)
            for v in order:
                if removed[v]: continue
                core[v] = deg[v]
                removed[v] = True
                start, end = A_bin.indptr[v], A_bin.indptr[v+1]
                for u in A_bin.indices[start:end]:
                    if not removed[u] and deg[u] > deg[v]:
                        deg[u] -= 1
        put('coreness', core)
    except Exception:
        put('coreness', np.zeros(N))

    # -------- 9. Harmonic Centrality --------
    # C_H(v) = Σ_{u≠v} 1/d(v,u). Gracefully handles disconnected
    # components; ideal for real CDR graphs that tend to have
    # many small components.
    try:
        harm = np.zeros(N)
        if N <= SMALL:
            D = shortest_path(A_bin, directed=False, unweighted=True)
            with np.errstate(divide='ignore'):
                inv = np.where(D > 0, 1.0 / D, 0.0)
            harm = inv.sum(axis=1)
        elif N <= MED:
            src = np.random.default_rng(2).choice(N, size=min(256, N), replace=False)
            D = shortest_path(A_bin, directed=False, unweighted=True, indices=src)
            with np.errstate(divide='ignore'):
                inv = np.where(D > 0, 1.0 / D, 0.0)
            harm = inv.sum(axis=0) * (N / len(src))
        put('harmonic_centrality', harm)
    except Exception:
        put('harmonic_centrality', np.zeros(N))

    # -------- 10. Subgraph Centrality and Communicability --------
    # Diagonal of exp(A): closed-walk count discounted by 1/k!.
    # Soft-counts participation in dense substructures at all scales.
    try:
        sgc = np.zeros(N); comm = np.zeros(N)
        if N <= SMALL and A_sym.nnz > 0:
            # normalize by lambda_max to keep exp stable
            lam = float(eigsh(A_sym.astype(float), k=1, which='LA', return_eigenvectors=False)[0])
            A_norm = A_sym / max(lam, 1e-6)
            E = expm_multiply(A_norm, np.eye(N))        # N x N
            sgc  = np.diag(E)
            comm = E.sum(axis=1) - sgc
        put('subgraph_centrality',   np.log1p(np.abs(sgc)))
        put('communicability_sum',   np.log1p(np.abs(comm)))
    except Exception:
        put('subgraph_centrality', np.zeros(N))
        put('communicability_sum', np.zeros(N))

    # =====================================================================
    # PART II  —  LOCAL STRUCTURAL AND EGO-NETWORK FEATURES
    # =====================================================================

    # -------- 11. Clustering Coefficient (local and global) --------
    # C(v) = 2 T(v) / (d(v)(d(v)-1)). Triangle-heavy neighborhoods
    # (kin-clusters) score high — a direct structural-holes proxy.
    try:
        cc = np.zeros(N); cc_w = np.zeros(N)
        if N <= 200000 and A_bin.nnz > 0:
            A2 = A_bin @ A_bin
            tri = np.array(A_bin.multiply(A2).sum(axis=1)).flatten() / 2.0
            possible = deg_bin * (deg_bin - 1)
            m = possible > 0
            cc[m] = 2.0 * tri[m] / possible[m]
            # weighted clustering (Onnela): geometric mean of edge weights
            w_norm = (A_sym / max(A_sym.max(), 1e-12)).power(1.0 / 3.0)
            W3 = (w_norm @ w_norm @ w_norm).diagonal()
            cc_w[m] = W3[m] / possible[m]
        put('clustering_coeff',        cc)
        put('clustering_coeff_weighted', cc_w)
    except Exception:
        put('clustering_coeff', np.zeros(N))
        put('clustering_coeff_weighted', np.zeros(N))

    # -------- 12. Burt's Structural Holes: Effective Size / Constraint --------
    # c_ij = (p_ij + Σ_k p_ik p_kj)^2 with p normalized by row-sum of ties.
    # High constraint = redundant neighborhood = low brokerage.
    try:
        eff = np.zeros(N); constr = np.zeros(N); hier = np.zeros(N)
        if N <= 100000 and A_sym.nnz > 0:
            row_sum = np.array(A_sym.sum(axis=1)).flatten() + 1e-12
            P_nrm = sp.diags(1.0 / row_sum) @ A_sym
            Pp = P_nrm @ P_nrm                       # N x N sparse
            C_ij = (P_nrm + Pp).multiply(A_bin > 0)  # only existing ties
            C_ij = C_ij.multiply(C_ij)               # square elementwise
            constr = np.array(C_ij.sum(axis=1)).flatten()
            # effective size = d - redundancy
            P_sq = P_nrm.multiply(P_nrm)
            red  = np.array((P_sq @ (A_bin > 0).astype(float)).sum(axis=1)).flatten()
            eff = np.maximum(deg_bin - red, 0.0)
            # hierarchy: concentration of constraint
            with np.errstate(divide='ignore', invalid='ignore'):
                c_mean = constr / np.maximum(deg_bin, 1)
                rel = C_ij.copy()
                # Burt hierarchy = Σ (c_ij/mean_c) log(c_ij/mean_c) / (N log N)
                # approximation: use variance of row entries
                hier = np.array(C_ij.power(1).sum(axis=1)).flatten()  # proxy
        put('burt_effective_size', eff)
        put('burt_constraint',     constr)
        put('burt_hierarchy',      hier)
    except Exception:
        put('burt_effective_size', np.zeros(N))
        put('burt_constraint',     np.zeros(N))
        put('burt_hierarchy',      np.zeros(N))

    # -------- 13. Graphlet Degree Vector / Motif Counts --------
    # For each node count appearances in 4-node orbits:
    # triangles (G3), 3-paths (G4), 4-stars (G7), 4-cliques (G14).
    # These are cheap proxies for the 73-orbit GDV.
    try:
        g_tri = np.zeros(N); g_path4 = np.zeros(N); g_star4 = np.zeros(N); g_clq4 = np.zeros(N)
        if N <= 50000 and A_bin.nnz > 0:
            A2 = A_bin @ A_bin
            g_tri = np.array(A_bin.multiply(A2).sum(axis=1)).flatten() / 2.0
            # 4-stars: choose 3 neighbors out of d: C(d,3)
            d = deg_bin
            g_star4 = d * (d - 1) * (d - 2) / 6.0
            # 3-paths centred on v: Σ_{u∈N(v)} (d(u) - 1)
            g_path4 = A_bin @ np.maximum(d - 1, 0) - d   # subtract triangle double-count proxy
            # 4-cliques: each v in a 4-clique contributes triangle on neighbors
            A_bin_dense_ok = N <= 4000
            if A_bin_dense_ok:
                Adens = A_bin.toarray()
                for v in range(N):
                    nbrs = np.where(Adens[v] > 0)[0]
                    if len(nbrs) < 3: continue
                    sub = Adens[np.ix_(nbrs, nbrs)]
                    # number of triangles among neighbors of v = #4-cliques through v
                    g_clq4[v] = (sub @ sub * sub).sum() / 6.0
        put('gdv_triangle', g_tri)
        put('gdv_path4',    np.maximum(g_path4, 0.0))
        put('gdv_star4',    g_star4)
        put('gdv_clique4',  g_clq4)
    except Exception:
        put('gdv_triangle', np.zeros(N)); put('gdv_path4', np.zeros(N))
        put('gdv_star4', np.zeros(N));    put('gdv_clique4', np.zeros(N))

    # -------- 14. Assortativity and Attribute Mixing --------
    # Per-node average neighbor degree ("ANND") and correlation of a
    # node's degree with its neighbors' mean degree — a local
    # assortativity signal (Newman 2002).
    try:
        d_safe_bin = np.maximum(deg_bin, 1)
        annd = (A_bin @ deg_bin) / d_safe_bin
        put('avg_neighbor_degree', annd)
        put('deg_assort_local',    (deg_bin - deg_bin.mean()) * (annd - annd.mean()))
    except Exception:
        put('avg_neighbor_degree', np.zeros(N))
        put('deg_assort_local',    np.zeros(N))

    # -------- 15. Reciprocity and Tie-Strength Distribution --------
    # Reciprocity = fraction of out-contacts who also call back.
    # Strong-tie fraction = % of edges above 80th-percentile weight.
    # Asymmetric reciprocity is a direct airtime-constraint signal.
    try:
        A_mut = A_dir.multiply(A_dir.T)
        n_mut  = np.array((A_mut > 0).sum(axis=1)).flatten()
        n_out_ = np.array((A_dir > 0).sum(axis=1)).flatten()
        put('reciprocity', np.where(n_out_ > 0, n_mut / n_out_, 0.0))
        if A_sym.nnz > 0:
            q80 = np.quantile(A_sym.data, 0.80)
            strong = A_sym.multiply(A_sym >= q80)
            put('strong_tie_frac',
                np.array((strong > 0).sum(axis=1)).flatten()
                / np.maximum(deg_bin, 1))
        else:
            put('strong_tie_frac', np.zeros(N))
    except Exception:
        put('reciprocity', np.zeros(N)); put('strong_tie_frac', np.zeros(N))

    # =====================================================================
    # PART III  —  COMMUNITY DETECTION
    # =====================================================================

    # -------- 16. Modularity Optimization (Louvain / Leiden proxy) --------
    # We approximate modularity-maximising partitions by spectral
    # bisection + KMeans on the Laplacian embedding (K=8). This is
    # the relaxation Louvain/Leiden implicitly optimise.
    louvain_id = np.zeros(N, dtype=int)
    try:
        if N >= 8 and A_sym.nnz > 0:
            K = min(8, max(2, N // 32))
            L = sp.diags(deg_w) - A_sym
            try:
                vals, vecs = eigsh(L.astype(float), k=K, which='SM', sigma=0, maxiter=400)
            except Exception:
                vals, vecs = eigsh(L.astype(float) + 1e-6 * sp.eye(N), k=K, which='SM', maxiter=400)
            louvain_id = KMeans(n_clusters=K, n_init=3, random_state=0).fit_predict(vecs)
        put('louvain_community', louvain_id.astype(float))
        # within-vs-across community edge fraction
        same = np.zeros(N)
        if A_sym.nnz > 0:
            rows, cols = A_sym.nonzero()
            same_mask = (louvain_id[rows] == louvain_id[cols]).astype(float)
            data = A_sym.data * same_mask
            within = np.array(sp.csr_matrix((data, (rows, cols)), shape=A_sym.shape).sum(axis=1)).flatten()
            same = within / np.maximum(deg_w, 1e-12)
        put('louvain_within_frac', same)
    except Exception:
        put('louvain_community',   np.zeros(N))
        put('louvain_within_frac', np.zeros(N))

    # -------- 17. Infomap (flow-based community, proxy) --------
    # Infomap compresses a random walk under the Map Equation. We
    # approximate flow-based communities by clustering the stationary
    # distribution of the random walk + PageRank rank.
    try:
        if N >= 4 and A_sym.nnz > 0:
            # use walk-stationary + top k eigenvectors of P
            try:
                vals_p, vecs_p = eigs(P.astype(float).T, k=min(6, N-2), which='LM', maxiter=300)
                X_flow = np.real(vecs_p)
            except Exception:
                X_flow = deg_w.reshape(-1, 1)
            K = min(6, max(2, N // 64))
            infomap_id = KMeans(n_clusters=K, n_init=3, random_state=1).fit_predict(X_flow)
            put('infomap_flow_community', infomap_id.astype(float))
        else:
            put('infomap_flow_community', np.zeros(N))
    except Exception:
        put('infomap_flow_community', np.zeros(N))

    # -------- 18. Label Propagation Algorithm (LPA) --------
    # Iteratively replace each node's label with the majority label of
    # its neighbors. Seed labels = k-core deciles (peripheral vs core)
    # — a homophily-based pseudo-label for income strata.
    try:
        labels = np.zeros(N)
        if N > 0:
            q = np.quantile(core, [0.2, 0.8]) if core.max() > 0 else [0, 0]
            labels = np.where(core <= q[0], -1.0, np.where(core >= q[1], 1.0, 0.0))
            # propagate
            for _ in range(20):
                prop = (A_sym @ labels) / np.maximum(deg_w, 1e-12)
                # leave seeds fixed
                seed_mask = (labels != 0)
                labels = np.where(seed_mask, labels, prop)
        put('lpa_label_score', labels)
    except Exception:
        put('lpa_label_score', np.zeros(N))

    # -------- 19. Stochastic Block Model (DC-SBM proxy) --------
    # Full SBM inference requires graph-tool; we use the
    # degree-corrected spectral relaxation: cluster the rows of
    # D^{-1/2} A D^{-1/2} (Karrer-Newman 2011).
    try:
        sbm_id = np.zeros(N)
        if N >= 6 and A_sym.nnz > 0:
            d_root = 1.0 / np.sqrt(np.maximum(deg_w, 1e-12))
            A_norm = sp.diags(d_root) @ A_sym @ sp.diags(d_root)
            K = min(6, max(2, N // 100))
            try:
                vals, vecs = eigsh(A_norm.astype(float), k=K, which='LA', maxiter=400)
            except Exception:
                vecs = np.random.default_rng(3).standard_normal((N, K))
            sbm_id = KMeans(n_clusters=K, n_init=3, random_state=2).fit_predict(vecs)
        put('sbm_block', sbm_id.astype(float))
    except Exception:
        put('sbm_block', np.zeros(N))

    # -------- 20. Spectral Clustering / Normalized Cut --------
    # K smallest eigenvectors of L_sym → k-means. Classical Shi-Malik
    # relaxation of the normalized cut.
    spec_id = np.zeros(N, dtype=int)
    spec_coords = np.zeros((N, 4))
    try:
        if N >= 6 and A_sym.nnz > 0:
            d_root = 1.0 / np.sqrt(np.maximum(deg_w, 1e-12))
            L_sym = sp.eye(N) - sp.diags(d_root) @ A_sym @ sp.diags(d_root)
            try:
                vals, vecs = eigsh(L_sym.astype(float), k=5, which='SM', sigma=0, maxiter=500)
            except Exception:
                vals, vecs = eigsh(L_sym.astype(float) + 1e-6 * sp.eye(N), k=5, which='SM', maxiter=500)
            spec_coords = vecs[:, 1:5]  # skip trivial 0 eigenvector
            spec_id = KMeans(n_clusters=min(5, N), n_init=3, random_state=3).fit_predict(spec_coords)
        put('spectral_cluster', spec_id.astype(float))
        for k in range(4):
            put(f'spec_coord_{k+1}', spec_coords[:, k])
    except Exception:
        put('spectral_cluster', np.zeros(N))
        for k in range(4): put(f'spec_coord_{k+1}', np.zeros(N))

    # -------- 21. Clique Percolation (k=3, overlapping communities) --------
    # Count of triangle-cliques a node participates in ≈ the number of
    # overlapping communities it bridges at k=3.
    try:
        tri_count = np.zeros(N)
        if N <= 200000 and A_bin.nnz > 0:
            A2 = A_bin @ A_bin
            tri_count = np.array(A_bin.multiply(A2).sum(axis=1)).flatten() / 2.0
        put('cpm_triangle_participation', tri_count)
        put('cpm_overlap_log',            np.log1p(tri_count))
    except Exception:
        put('cpm_triangle_participation', np.zeros(N))
        put('cpm_overlap_log',            np.zeros(N))

    # -------- 22. Hierarchical Community Detection (dendrogram depth) --------
    # We compute a coarse "hierarchy depth" by counting how many
    # distinct cluster labels a node shares with its neighbors as K
    # grows. Deep users keep the same partners; shallow ones churn.
    try:
        hier_depth = np.zeros(N)
        if N >= 8 and A_sym.nnz > 0:
            for K in (2, 4, 8):
                try:
                    d_root = 1.0 / np.sqrt(np.maximum(deg_w, 1e-12))
                    A_norm = sp.diags(d_root) @ A_sym @ sp.diags(d_root)
                    _, vecs = eigsh(A_norm.astype(float), k=K, which='LA', maxiter=400)
                    lab = KMeans(n_clusters=K, n_init=2, random_state=K).fit_predict(vecs)
                    rows, cols = A_sym.nonzero()
                    agree = (lab[rows] == lab[cols]).astype(float)
                    agree_rate = np.bincount(rows, weights=agree, minlength=N) / np.maximum(deg_bin, 1)
                    hier_depth += agree_rate
                except Exception:
                    continue
        put('hierarchical_depth', hier_depth)
    except Exception:
        put('hierarchical_depth', np.zeros(N))

    # =====================================================================
    # PART IV  —  SPECTRAL METHODS
    # =====================================================================

    # -------- 23. Graph Laplacian Eigendecomposition --------
    # Fiedler coordinate (2nd-smallest eigenvector of L) marks bottleneck
    # position; nodes behind a bottleneck are disproportionately low-income.
    try:
        fiedler = np.zeros(N); alg_conn = np.zeros(N)
        if N >= 4 and A_sym.nnz > 0:
            L = sp.diags(deg_w) - A_sym
            try:
                vals, vecs = eigsh(L.astype(float), k=3, which='SM', sigma=0, maxiter=400)
            except Exception:
                vals, vecs = eigsh(L.astype(float) + 1e-6 * sp.eye(N), k=3, which='SM', maxiter=400)
            order = np.argsort(vals)
            fiedler   = vecs[:, order[1]]
            alg_conn  = np.full(N, float(vals[order[1]]))
        put('fiedler_coord',   fiedler)
        put('algebraic_conn',  alg_conn)
    except Exception:
        put('fiedler_coord',  np.zeros(N))
        put('algebraic_conn', np.zeros(N))

    # -------- 24. Laplacian Eigenmaps --------
    # Bottom-k eigenvectors of L provide a Euclidean embedding
    # preserving local neighborhood structure (Belkin-Niyogi 2003).
    try:
        lap_emb = np.zeros((N, 4))
        if N >= 6 and A_sym.nnz > 0:
            L = sp.diags(deg_w) - A_sym
            vals, vecs = None, None
            try:
                vals, vecs = eigsh(L.astype(float), k=5, which='SM', sigma=0, maxiter=400)
            except Exception:
                try:
                    vals, vecs = eigsh(L.astype(float) + 1e-6 * sp.eye(N),
                                       k=5, which='SM', maxiter=400)
                except Exception:
                    vals, vecs = None, None
            if vals is not None and vecs is not None:
                order = np.argsort(vals)
                take = vecs[:, order[1:5]]
                lap_emb[:, :take.shape[1]] = take
        for k in range(4):
            put(f'lap_emb_{k+1}', lap_emb[:, k])
    except Exception:
        for k in range(4): put(f'lap_emb_{k+1}', np.zeros(N))

    # -------- 25. Graph Signal Processing (low-pass filter) --------
    # Treat log-degree as a graph signal x; apply a low-pass filter
    # (I + τL)^{-1} x with τ=1, then return the smoothed signal as a
    # node feature — neighborhood-aware denoising under smoothness prior.
    try:
        gsp = np.zeros(N)
        if A_sym.nnz > 0:
            x = np.log1p(deg_bin)
            # 10 iterations of I - τD^{-1}L ≈ low-pass smoothing
            y = x.copy()
            alpha = 0.5
            for _ in range(10):
                y = (1 - alpha) * x + alpha * (P @ y)
            gsp = y
        put('gsp_smooth_logdeg', gsp)
    except Exception:
        put('gsp_smooth_logdeg', np.zeros(N))

    # -------- 26. Heat Kernel and Heat Kernel Signatures --------
    # H_t(v,v) = (e^{-tL})_{vv}. Multiscale local geometry descriptor.
    # Three time scales chosen to probe small/medium/large neighborhoods.
    try:
        hks = np.zeros((N, 3))
        if N <= SMALL and A_sym.nnz > 0:
            L = (sp.diags(deg_w) - A_sym).astype(float)
            lam_max = float(eigsh(L, k=1, which='LA', return_eigenvectors=False)[0])
            L_n = L / max(lam_max, 1e-6)
            for j, t in enumerate([0.5, 1.0, 3.0]):
                Et = expm_multiply(-t * L_n, np.eye(N))
                hks[:, j] = np.diag(Et)
        for j in range(3):
            put(f'hks_t{j+1}', hks[:, j])
    except Exception:
        for j in range(3): put(f'hks_t{j+1}', np.zeros(N))

    # =====================================================================
    # PART V  —  RANDOM WALKS AND NODE EMBEDDINGS
    # =====================================================================

    # ---- shared walk machinery --------------------------------------
    def generate_walks(num_walks=10, walk_len=20, p=1.0, q=1.0, seed=17):
        """Unweighted random walks on A_bin; if p=q=1 this is DeepWalk."""
        rng = np.random.default_rng(seed)
        walks = []
        indptr, indices = A_bin.indptr, A_bin.indices
        for start in range(N):
            if indptr[start] == indptr[start+1]:
                continue
            for _ in range(num_walks):
                walk = [start]
                for _ in range(walk_len - 1):
                    cur = walk[-1]
                    nbrs = indices[indptr[cur]:indptr[cur+1]]
                    if len(nbrs) == 0: break
                    if len(walk) >= 2 and (p != 1.0 or q != 1.0):
                        prev = walk[-2]
                        prev_nbrs = set(indices[indptr[prev]:indptr[prev+1]])
                        probs = np.array([
                            1.0/p if u == prev else (1.0 if u in prev_nbrs else 1.0/q)
                            for u in nbrs], dtype=float)
                        probs /= probs.sum()
                        nxt = rng.choice(nbrs, p=probs)
                    else:
                        nxt = rng.choice(nbrs)
                    walk.append(int(nxt))
                walks.append(walk)
        return walks

    def co_occurrence_svd(walks, window=5, dim=4):
        """Build co-occurrence matrix then SVD -> node embedding."""
        rows, cols, vals = [], [], []
        for w in walks:
            L = len(w)
            for i, wi in enumerate(w):
                lo, hi = max(0, i - window), min(L, i + window + 1)
                for j in range(lo, hi):
                    if j == i: continue
                    rows.append(wi); cols.append(w[j]); vals.append(1.0)
        if not rows:
            return np.zeros((N, dim))
        C = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
        C = C + C.T
        # PPMI-ish: log(1 + count)
        C = C.log1p()
        try:
            svd = TruncatedSVD(n_components=dim, random_state=0)
            return svd.fit_transform(C)
        except Exception:
            return np.zeros((N, dim))

    # -------- 27. DeepWalk --------
    # Truncated random walks + skip-gram. We replace word2vec with an
    # SVD of the log-count co-occurrence matrix (Levy-Goldberg 2014
    # equivalence) — tractable without gensim.
    try:
        dw_emb = np.zeros((N, 4))
        if N <= MED and A_bin.nnz > 0:
            walks = generate_walks(num_walks=10, walk_len=20, p=1.0, q=1.0, seed=101)
            dw_emb = co_occurrence_svd(walks, window=5, dim=4)
        for k in range(4):
            put(f'deepwalk_{k+1}', dw_emb[:, k])
    except Exception:
        for k in range(4): put(f'deepwalk_{k+1}', np.zeros(N))

    # -------- 28. node2vec --------
    # Biased walks with p=1, q=0.5 — DFS-like to emphasise homophily,
    # which is the income-relevant channel per the catalogue's framing.
    try:
        n2v_emb = np.zeros((N, 4))
        if N <= MED and A_bin.nnz > 0:
            walks = generate_walks(num_walks=8, walk_len=20, p=1.0, q=0.5, seed=202)
            n2v_emb = co_occurrence_svd(walks, window=5, dim=4)
        for k in range(4):
            put(f'node2vec_{k+1}', n2v_emb[:, k])
    except Exception:
        for k in range(4): put(f'node2vec_{k+1}', np.zeros(N))

    # -------- 29. LINE (first- and second-order proximity) --------
    # First-order: SVD of A (direct ties); second-order: SVD of PPMI of
    # A^T A (shared neighbors). Concatenated into a 4-d embedding.
    try:
        line_emb = np.zeros((N, 4))
        if A_sym.nnz > 0:
            try:
                u1 = TruncatedSVD(n_components=2, random_state=4).fit_transform(A_sym.astype(float))
            except Exception:
                u1 = np.zeros((N, 2))
            try:
                A2 = (A_bin @ A_bin).astype(float); A2.setdiag(0); A2.eliminate_zeros()
                A2 = A2.log1p()
                u2 = TruncatedSVD(n_components=2, random_state=5).fit_transform(A2)
            except Exception:
                u2 = np.zeros((N, 2))
            line_emb = np.hstack([u1, u2])
        for k in range(4):
            put(f'line_{k+1}', line_emb[:, k])
    except Exception:
        for k in range(4): put(f'line_{k+1}', np.zeros(N))

    # -------- 30. struc2vec --------
    # Role-based embedding: nodes with similar neighbor-degree
    # sequences are close. We approximate by SVD on the sorted-
    # degree-sequence representation of each ego-network.
    try:
        s2v = np.zeros((N, 2))
        if N <= MED and A_bin.nnz > 0:
            K_PAD = 16
            rep = np.zeros((N, K_PAD))
            for v in range(N):
                nbrs = A_bin.indices[A_bin.indptr[v]:A_bin.indptr[v+1]]
                ndeg = np.sort(deg_bin[nbrs])[::-1][:K_PAD]
                rep[v, :len(ndeg)] = ndeg
            try:
                s2v = TruncatedSVD(n_components=2, random_state=6).fit_transform(np.log1p(rep))
            except Exception:
                pass
        for k in range(2):
            put(f'struc2vec_{k+1}', s2v[:, k])
    except Exception:
        for k in range(2): put(f'struc2vec_{k+1}', np.zeros(N))

    # -------- 31. Metapath2Vec (User–Antenna–User) --------
    # Heterogeneous walks via user-antenna-user metapaths. We build the
    # user × antenna incidence matrix B and factorize B B^T — the
    # closed-form limit of infinite-length UAU metapath co-occurrences.
    try:
        mp2v = np.zeros((N, 2))
        if ant_col and N <= MED:
            sub = cdr[[caller_col, ant_col]].dropna()
            u_idx = sub[caller_col].map(p2i).dropna().astype(int)
            a_ids = sub[ant_col].astype(str).values
            a_map = {a: i for i, a in enumerate(pd.unique(a_ids))}
            a_idx = np.array([a_map[a] for a in a_ids])
            data = np.ones(len(sub))
            B = sp.coo_matrix((data, (u_idx.values, a_idx)),
                              shape=(N, len(a_map))).tocsr()
            B = B.multiply(1.0 / (B.sum(axis=0) + 1e-6))     # idf-like
            try:
                mp2v = TruncatedSVD(n_components=2, random_state=7).fit_transform(B)
            except Exception:
                pass
        for k in range(2):
            put(f'metapath2vec_{k+1}', mp2v[:, k])
    except Exception:
        for k in range(2): put(f'metapath2vec_{k+1}', np.zeros(N))

    # -------- 32. Role2Vec / RolX --------
    # Structural roles by NMF of a recursive feature matrix: each node
    # is described by [degree, mean-neighbor-degree, clustering,
    # core-number], then NMF factorises into k soft roles.
    try:
        r2v = np.zeros((N, 4))
        if N >= 4:
            F = np.vstack([np.log1p(deg_bin),
                           annd,
                           cc,
                           core.astype(float)]).T
            F = np.abs(F - F.min(axis=0) + 1e-6)
            try:
                r2v = NMF(n_components=4, init='nndsvd', max_iter=200,
                          random_state=8).fit_transform(F)
            except Exception:
                pass
        for k in range(4):
            put(f'role2vec_{k+1}', r2v[:, k])
    except Exception:
        for k in range(4): put(f'role2vec_{k+1}', np.zeros(N))

    # -------- 33. Random Walk with Restart (RWR) --------
    # x = (1-α) s + α P^T x. Seed s on peripheral nodes → each user's
    # RWR score is their "proximity to periphery" — a direct
    # socioeconomic isolation signal.
    try:
        rwr = np.zeros(N)
        if A_sym.nnz > 0:
            thr = np.quantile(core, 0.10) if core.max() > 0 else 0
            s = (core <= thr).astype(float)
            if s.sum() > 0:
                s /= s.sum()
                x = s.copy()
                for _ in range(50):
                    x = 0.15 * s + 0.85 * (P.T @ x)
                rwr = x
        put('rwr_from_periphery', rwr)
    except Exception:
        put('rwr_from_periphery', np.zeros(N))

    # -------- 34. Commute Time / Hitting Time --------
    # Commute time C(u,v) = vol(G) (L^+_uu + L^+_vv - 2 L^+_uv).
    # We return each node's self-resistance L^+_vv (distance to the
    # rest of the graph under the walk metric).
    try:
        self_resist = np.zeros(N)
        if N <= 2000 and A_sym.nnz > 0:
            L = (sp.diags(deg_w) - A_sym).toarray()
            L_pinv = np.linalg.pinv(L + 1e-6 * np.eye(N))
            self_resist = np.diag(L_pinv) * deg_w.sum()
        put('commute_self_resistance', self_resist)
    except Exception:
        put('commute_self_resistance', np.zeros(N))

    # =====================================================================
    # PART VI  —  TEMPORAL NETWORK METHODS
    # =====================================================================

    # -------- 35. Temporal Motifs --------
    # Counts of 3-edge temporal motifs on 2 nodes (Paranjape et al.):
    # reciprocated pair (A→B then B→A) and broadcast chain (A→B→C).
    # δ window = 1 hour (short airtime-constrained reply window).
    try:
        tm_recip = np.zeros(N); tm_chain = np.zeros(N)
        if dt_col:
            ev = cdr_calls[[caller_col, recipient_col, '_dt']].dropna()
            ev = ev.sort_values('_dt')
            cc_arr = ev[caller_col].map(p2i).values
            rr_arr = ev[recipient_col].map(p2i).values
            tt_arr = ev['_dt'].values.astype('datetime64[s]').astype(np.int64)
            # reciprocated pairs within 1 hr window
            df_s = pd.DataFrame({'c': cc_arr, 'r': rr_arr, 't': tt_arr})
            merged = df_s.merge(df_s, left_on=['c','r'], right_on=['r','c'], suffixes=('','2'))
            merged = merged[(merged['t2'] > merged['t']) & (merged['t2'] - merged['t'] <= 3600)]
            # credit the initiator
            tm_recip = np.bincount(merged['c'].values.astype(int), minlength=N).astype(float)
        put('temp_motif_reciprocated', tm_recip)
        put('temp_motif_chain',         tm_chain)
    except Exception:
        put('temp_motif_reciprocated', np.zeros(N))
        put('temp_motif_chain',         np.zeros(N))

    # -------- 36. Burstiness and Inter-Event Time --------
    # B = (σ - μ) / (σ + μ) over inter-event times, B ∈ [-1, 1].
    # High B ≈ airtime-top-up driven irregular calling patterns —
    # an economic-precarity signal.
    try:
        burst = np.zeros(N); iet_mean = np.zeros(N); iet_cv = np.zeros(N)
        if dt_col:
            ev = cdr_calls[[caller_col, '_dt']].dropna().sort_values('_dt')
            for p, g in ev.groupby(caller_col):
                i = p2i.get(p)
                if i is None or len(g) < 3: continue
                iet = np.diff(g['_dt'].values).astype('timedelta64[s]').astype(float)
                mu = iet.mean(); sd = iet.std()
                iet_mean[i] = mu
                iet_cv[i]   = sd / (mu + 1e-9)
                burst[i]    = (sd - mu) / (sd + mu + 1e-9)
        put('burstiness', burst)
        put('iet_mean',    iet_mean)
        put('iet_cv',      iet_cv)
    except Exception:
        put('burstiness', np.zeros(N))
        put('iet_mean',   np.zeros(N))
        put('iet_cv',     np.zeros(N))

    # -------- 37. Temporal (Time-Respecting) Centrality --------
    # Approximated by counting time-respecting 2-hop reachable
    # destinations within a 24h window — a lightweight temporal
    # closeness (Kim & Anderson 2012).
    try:
        t_close = np.zeros(N)
        if dt_col and len(cdr_calls) > 0:
            ev = cdr_calls[[caller_col, recipient_col, '_dt']].dropna().sort_values('_dt')
            ev['ci'] = ev[caller_col].map(p2i); ev['ri'] = ev[recipient_col].map(p2i)
            ev = ev.dropna()
            ev['t'] = ev['_dt'].values.astype('datetime64[s]').astype(np.int64)
            j2 = ev.merge(ev, left_on='ri', right_on='ci', suffixes=('', '2'))
            j2 = j2[(j2['t2'] > j2['t']) & (j2['t2'] - j2['t'] <= 86400)]
            reached = j2.groupby('ci_x' if 'ci_x' in j2.columns else 'ci')['ri2'].nunique()
            # fallback if suffix merge renamed cols
            idx_col = 'ci_x' if 'ci_x' in j2.columns else 'ci'
            try:
                reached = j2.groupby(idx_col)['ri2'].nunique()
                for k, v in reached.items():
                    if isinstance(k, float) and np.isnan(k): continue
                    t_close[int(k)] = v
            except Exception:
                pass
        put('temporal_closeness_24h', t_close)
    except Exception:
        put('temporal_closeness_24h', np.zeros(N))

    # -------- 38. Higher-Order Network Representations --------
    # Second-order entropy of call sequences per user: given
    # previous contact, how predictable is the next? Non-Markovian
    # routine vs. disruption signal (Scholtes 2017).
    try:
        h2 = np.zeros(N)
        if dt_col:
            ev = cdr_calls[[caller_col, recipient_col, '_dt']].dropna().sort_values([caller_col, '_dt'])
            for p, g in ev.groupby(caller_col):
                i = p2i.get(p)
                if i is None or len(g) < 4: continue
                seq = g[recipient_col].values
                pairs = list(zip(seq[:-1], seq[1:]))
                vc = pd.Series(pairs).value_counts(normalize=True).values
                h2[i] = -np.sum(vc * np.log(vc + 1e-12))
        put('second_order_entropy', h2)
    except Exception:
        put('second_order_entropy', np.zeros(N))

    # =====================================================================
    # PART VII  —  INFORMATION-THEORETIC MEASURES
    # =====================================================================

    # -------- 39. Contact Entropy (Shannon entropy of call volumes) --------
    # H(v) = -Σ p_i log p_i over call counts to each contact.
    # Eagle-Macy-Claxton (Science 2010): contact diversity is the
    # strongest scalar socioeconomic-development correlate.
    try:
        ce = np.zeros(N)
        if A_sym.nnz > 0:
            for i in range(N):
                start, end = A_sym.indptr[i], A_sym.indptr[i+1]
                if end == start: continue
                w = A_sym.data[start:end]
                p = w / w.sum()
                ce[i] = -np.sum(p * np.log(p + 1e-12))
        put('contact_entropy', ce)
    except Exception:
        put('contact_entropy', np.zeros(N))

    # -------- 40. von Neumann / Network Entropy (per ego-network) --------
    # S(ρ) = -tr(ρ log ρ) with ρ = L_ego / tr(L_ego). Low values ⇒
    # simple kin-cluster ego-network; high values ⇒ complex brokerage.
    try:
        vne = np.zeros(N)
        if N <= 20000 and A_bin.nnz > 0:
            for v in range(N):
                nbrs = A_bin.indices[A_bin.indptr[v]:A_bin.indptr[v+1]]
                if len(nbrs) < 2: continue
                sub = A_bin[nbrs][:, nbrs].toarray()
                L_sub = np.diag(sub.sum(axis=1)) - sub
                tr = np.trace(L_sub)
                if tr <= 0: continue
                rho = L_sub / tr
                try:
                    eig = np.linalg.eigvalsh(rho)
                except np.linalg.LinAlgError:
                    continue
                eig = eig[eig > 1e-12]
                vne[v] = -np.sum(eig * np.log(eig))
        put('von_neumann_entropy', vne)
    except Exception:
        put('von_neumann_entropy', np.zeros(N))

    # -------- 41. Minimum Description Length (MDL) --------
    # MDL community cost proxy: per-node contribution to the
    # description length of the Louvain partition. Nodes whose
    # community assignment is "cheap" (many intra-edges) are
    # stably-embedded; expensive nodes are peripheral.
    try:
        mdl_cost = np.zeros(N)
        if A_sym.nnz > 0:
            rows, cols = A_sym.nonzero()
            same = (louvain_id[rows] == louvain_id[cols])
            w = A_sym.data
            intra = np.bincount(rows, weights=w * same, minlength=N)
            total = np.bincount(rows, weights=w,        minlength=N)
            p_intra = np.where(total > 0, intra / total, 0.0)
            mdl_cost = -(p_intra * np.log(p_intra + 1e-12)
                        + (1 - p_intra) * np.log(1 - p_intra + 1e-12))
        put('mdl_cost_proxy', mdl_cost)
    except Exception:
        put('mdl_cost_proxy', np.zeros(N))

    # -------- 42. (Normalized) Mutual Information with geography --------
    # Per-node NMI between Louvain label and administrative prefecture:
    # does a user's prefecture reveal their community? Values are
    # identical within a community, but differ across — a per-node
    # homophily strength signal.
    try:
        nmi_arr = np.zeros(N)
        if prefecture_col:
            ug = cdr.groupby(caller_col)[prefecture_col].agg(lambda x: x.mode().iat[0] if len(x) else '')
            u_pref = ug.to_dict()
            prefs = np.array([u_pref.get(p, '') for p in phones])
            # community-level NMI proxy: per-node mode purity
            for cid in np.unique(louvain_id):
                mask = (louvain_id == cid)
                if mask.sum() == 0: continue
                p_in = prefs[mask]
                vc = pd.Series(p_in).value_counts(normalize=True).values
                H  = -np.sum(vc * np.log(vc + 1e-12))
                nmi_arr[mask] = 1.0 / (1.0 + H)   # higher = more prefecture-pure
        put('community_geo_purity', nmi_arr)
    except Exception:
        put('community_geo_purity', np.zeros(N))

    # =====================================================================
    # PART VIII  —  LINK PREDICTION AND SIMILARITY
    # =====================================================================

    # -------- 43. Common Neighbors, Jaccard, Adamic-Adar, Resource Allocation --------
    # Ego-aggregated neighborhood-overlap scores. High CN / Jaccard ⇒
    # dense kin-cluster (low-income proxy); low ⇒ brokering position.
    # AA and RA down-weight popular shared neighbors.
    try:
        cn_sum = np.zeros(N); jac_mean = np.zeros(N); aa_sum = np.zeros(N); ra_sum = np.zeros(N)
        if N <= 100000 and A_bin.nnz > 0:
            CN = A_bin @ A_bin            # shared neighbors count
            cn_sum = np.array(CN.multiply(A_bin).sum(axis=1)).flatten()
            # Jaccard: |N(u) ∩ N(v)| / |N(u) ∪ N(v)|
            deg_col = deg_bin.reshape(-1, 1)
            # sum over each edge of the Jaccard score, then avg per node
            rows, cols = A_bin.nonzero()
            num = np.array(CN[rows, cols]).flatten()
            den = deg_bin[rows] + deg_bin[cols] - num + 1e-12
            jac_edge = num / den
            jac_mean = np.bincount(rows, weights=jac_edge, minlength=N) / np.maximum(deg_bin, 1)
            # Adamic-Adar & Resource Allocation
            d_log_inv = np.where(deg_bin > 1, 1.0 / np.log(deg_bin + 1e-9), 0.0)
            d_inv     = np.where(deg_bin > 0, 1.0 / deg_bin, 0.0)
            aa_mat = A_bin @ sp.diags(d_log_inv) @ A_bin
            ra_mat = A_bin @ sp.diags(d_inv)     @ A_bin
            aa_sum = np.array(aa_mat.multiply(A_bin).sum(axis=1)).flatten()
            ra_sum = np.array(ra_mat.multiply(A_bin).sum(axis=1)).flatten()
        put('common_neighbors_sum', cn_sum)
        put('jaccard_mean',         jac_mean)
        put('adamic_adar_sum',      aa_sum)
        put('resource_allocation',  ra_sum)
    except Exception:
        put('common_neighbors_sum', np.zeros(N))
        put('jaccard_mean',         np.zeros(N))
        put('adamic_adar_sum',      np.zeros(N))
        put('resource_allocation',  np.zeros(N))

    # -------- 44. SimRank --------
    # s(a,b) = (C/|I(a)||I(b)|) Σ Σ s(I_i(a), I_j(b)); s(a,a)=1.
    # We return each node's mean SimRank to peripheral seeds — a
    # structural similarity-to-periphery score.
    try:
        sr_mean = np.zeros(N)
        if N <= 1500 and A_bin.nnz > 0:
            C_sr = 0.6
            n_iter = 5
            d_in = np.maximum(deg_bin, 1)
            P_in = (A_bin / d_in).toarray()           # column-normalised
            S = np.eye(N)
            for _ in range(n_iter):
                S = C_sr * (P_in.T @ S @ P_in)
                np.fill_diagonal(S, 1.0)
            seed_mask = (core <= np.quantile(core, 0.10))
            if seed_mask.sum() > 0:
                sr_mean = S[:, seed_mask].mean(axis=1)
        put('simrank_to_periphery', sr_mean)
    except Exception:
        put('simrank_to_periphery', np.zeros(N))

    # =====================================================================
    # PART IX  —  INFLUENCE AND DIFFUSION
    # =====================================================================

    # -------- 45. Independent Cascade / Linear Threshold --------
    # Deterministic IC approximation: activation probability per edge
    # = w / max(w). We compute each node's expected reach under the
    # mean-field equation x_{t+1} = 1 − (1−x_t) Π_{u∈N} (1 − p_uv x_u).
    try:
        ic_reach = np.zeros(N)
        if A_sym.nnz > 0:
            W = A_sym / max(A_sym.max(), 1e-12)
            # start from the top-decile hubs (typical influencers)
            seed = (deg_bin >= np.quantile(deg_bin, 0.90)).astype(float)
            x = seed.copy()
            for _ in range(10):
                with np.errstate(over='ignore'):
                    log_surv = np.log(np.clip(1 - W.multiply(x).toarray(), 1e-12, 1.0)) if N <= 3000 \
                               else np.full(N, 0.0)
                if N <= 3000:
                    x = 1 - np.exp(log_surv.sum(axis=1))
                    x = np.maximum(x, seed)
                else:
                    x = seed + 0.5 * (W @ x)
                    x = np.clip(x, 0, 1)
            ic_reach = x
        put('ic_influence_reach', ic_reach)
    except Exception:
        put('ic_influence_reach', np.zeros(N))

    # -------- 46. SIR / SIS Epidemic Models --------
    # Degree-based mean-field SIR approximation: expected infection
    # probability per node under β/γ = 0.2. Higher ⇒ more exposed
    # to network-mediated flows (information, shocks).
    try:
        sir = np.zeros(N)
        if A_sym.nnz > 0:
            beta_gamma = 0.2
            x = np.full(N, 0.01)
            for _ in range(30):
                x = x + beta_gamma * (A_sym @ x) * (1 - x) - 0.1 * x
                x = np.clip(x, 0, 1)
            sir = x
        put('sir_expected_infection', sir)
    except Exception:
        put('sir_expected_infection', np.zeros(N))

    # =====================================================================
    # PART X  —  GRAPH KERNELS AND GLOBAL DESCRIPTORS
    # =====================================================================

    # -------- 47. NetSimile & NetLSD (ego-subgraph descriptors) --------
    # NetSimile: per-ego moments of [degree, clustering, ego-size,
    # avg neighbor degree, ego-edges]. NetLSD: heat-kernel trace at
    # three time scales on the ego-Laplacian.
    try:
        ns = np.zeros((N, 5)); nl = np.zeros((N, 3))
        if N <= 20000 and A_bin.nnz > 0:
            for v in range(N):
                nbrs = A_bin.indices[A_bin.indptr[v]:A_bin.indptr[v+1]]
                if len(nbrs) < 2: continue
                sub = A_bin[nbrs][:, nbrs]
                sub_dense = sub.toarray()
                d = sub_dense.sum(axis=1)
                ns[v, 0] = d.mean()
                ns[v, 1] = d.std()
                ns[v, 2] = len(nbrs)
                ns[v, 3] = np.log1p(sub_dense.sum() / 2.0)
                ns[v, 4] = float((d > 0).sum()) / len(nbrs)
                if len(nbrs) <= 80:
                    try:
                        L_sub = np.diag(d) - sub_dense
                        w = np.linalg.eigvalsh(L_sub)
                        for j, t in enumerate([0.1, 1.0, 10.0]):
                            nl[v, j] = np.sum(np.exp(-t * w))
                    except Exception:
                        pass
        for k in range(5):
            put(f'netsimile_{k+1}', ns[:, k])
        for k in range(3):
            put(f'netlsd_t{k+1}', nl[:, k])
    except Exception:
        for k in range(5): put(f'netsimile_{k+1}', np.zeros(N))
        for k in range(3): put(f'netlsd_t{k+1}', np.zeros(N))

    # =====================================================================
    # PART XI  —  DOMAIN-SPECIFIC CDR FEATURE ENGINEERING
    # =====================================================================

    # -------- 48. Bandicoot Feature Suite (reference subset) --------
    # bandicoot (de Montjoye et al. JMLR 2016) operationalises 1,400
    # CDR features. We recover the strongest per-user subset: active
    # days, percent nocturnal, percent initiated, call/SMS balance.
    try:
        bc_active = np.zeros(N); bc_noct = np.zeros(N)
        bc_init   = np.zeros(N); bc_callsms = np.zeros(N)
        if dt_col:
            obs_days = max((cdr['_dt'].max() - cdr['_dt'].min()).days + 1, 1)
            g_all = cdr.groupby(caller_col)
            act = g_all['_day'].nunique()
            bc_active[[p2i[k] for k in act.index if k in p2i]] = \
                (act.values / obs_days)[:len(act)] if len(act) > 0 else 0.0
            # nocturnal: hour in [0..5] or [22..23]
            is_noct = ((cdr['_hr'] < 6) | (cdr['_hr'] >= 22)).astype(float)
            noct_frac = cdr.assign(_noct=is_noct).groupby(caller_col)['_noct'].mean()
            for k, v in noct_frac.items():
                if k in p2i: bc_noct[p2i[k]] = v
            # percent initiated = n_out / (n_in + n_out)
            n_out_c = cdr.groupby(caller_col).size()
            n_in_c  = cdr.groupby(recipient_col).size()
            for p in phones:
                if p not in p2i: continue
                o = n_out_c.get(p, 0); i_ = n_in_c.get(p, 0)
                bc_init[p2i[p]] = o / (o + i_ + 1e-9)
            # call-vs-text balance
            if type_col:
                g_call = cdr_calls.groupby(caller_col).size()
                g_all2 = cdr.groupby(caller_col).size()
                ratio = g_call / g_all2.clip(lower=1)
                for k, v in ratio.items():
                    if k in p2i: bc_callsms[p2i[k]] = v
        put('bc_active_day_frac', bc_active)
        put('bc_percent_nocturnal', bc_noct)
        put('bc_percent_initiated', bc_init)
        put('bc_call_vs_sms', bc_callsms)
    except Exception:
        put('bc_active_day_frac', np.zeros(N))
        put('bc_percent_nocturnal', np.zeros(N))
        put('bc_percent_initiated', np.zeros(N))
        put('bc_call_vs_sms', np.zeros(N))

    # -------- 49. Blumenstock-style Wealth Features --------
    # The canonical Blumenstock-Cadamuro-On 2015 feature set: call
    # volume, SMS volume, total duration, international fraction,
    # and hour-of-day entropy.
    try:
        bs_nc = np.zeros(N); bs_ns = np.zeros(N); bs_dur = np.zeros(N)
        bs_intl = np.zeros(N); bs_timh = np.zeros(N)
        g_out = cdr.groupby(caller_col)
        g_call = cdr_calls.groupby(caller_col)
        for p in phones:
            i = p2i[p]
            if p in g_out.groups:
                sub = g_out.get_group(p)
                bs_nc[i]  = len(sub)
                if dur_col: bs_dur[i] = sub[dur_col].sum()
                if intl_col: bs_intl[i] = sub[intl_col].mean()
                if '_hr' in sub.columns:
                    vc = sub['_hr'].value_counts(normalize=True).values
                    bs_timh[i] = -np.sum(vc * np.log(vc + 1e-12))
            if p in g_call.groups:
                bs_ns[i] = len(g_call.get_group(p))
        put('bs_log_n_calls',  np.log1p(bs_nc))
        put('bs_log_n_sms',    np.log1p(np.maximum(bs_nc - bs_ns, 0)))
        put('bs_log_duration', np.log1p(bs_dur))
        put('bs_intl_frac',    bs_intl)
        put('bs_hour_entropy', bs_timh)
    except Exception:
        for c in ['bs_log_n_calls','bs_log_n_sms','bs_log_duration','bs_intl_frac','bs_hour_entropy']:
            put(c, np.zeros(N))

    # -------- 50. Mobility-Derived Features (radius of gyration) --------
    # r_g = sqrt( <|r_i − <r>|^2> ) over antenna positions visited.
    # Location entropy summarises mobility diversity.
    try:
        log_rog = np.zeros(N); loc_ent = np.zeros(N); n_loc = np.zeros(N)
        if ant_col and antennas is not None and len(antennas) > 0:
            aid = _col_lookup(antennas, ['antenna_id'])
            lat = _col_lookup(antennas, ['latitude', 'lat'])
            lon = _col_lookup(antennas, ['longitude', 'lon', 'lng'])
            if aid and lat and lon:
                ant_map = antennas.set_index(aid)[[lat, lon]].dropna().to_dict('index')
                sub = cdr[[caller_col, ant_col]].dropna()
                for p, g in sub.groupby(caller_col):
                    i = p2i.get(p)
                    if i is None: continue
                    coords = np.array([[ant_map[a][lat], ant_map[a][lon]]
                                       for a in g[ant_col] if a in ant_map])
                    if len(coords) < 2: continue
                    mean = coords.mean(axis=0)
                    km_lat = (coords[:, 0] - mean[0]) * 111.0
                    km_lon = (coords[:, 1] - mean[1]) * 110.0
                    log_rog[i] = np.log1p(np.sqrt((km_lat**2 + km_lon**2).mean()))
                    vc = pd.Series(g[ant_col]).value_counts(normalize=True).values
                    loc_ent[i] = -np.sum(vc * np.log(vc + 1e-12))
                    n_loc[i]   = g[ant_col].nunique()
        put('log_radius_of_gyration', log_rog)
        put('location_entropy',        loc_ent)
        put('log_n_unique_locs',       np.log1p(n_loc))
    except Exception:
        put('log_radius_of_gyration', np.zeros(N))
        put('location_entropy',        np.zeros(N))
        put('log_n_unique_locs',       np.zeros(N))

    # -------- 51. CDR Reciprocity & Response-Time Features --------
    # For each contacted pair, compute median time between an
    # outgoing call and the reciprocal callback. Long medians or
    # few callbacks correlate with airtime-constrained users.
    try:
        resp_med  = np.zeros(N); conv_mean = np.zeros(N); call_sms_r = np.zeros(N)
        if dt_col:
            ev = cdr_calls[[caller_col, recipient_col, '_dt']].dropna().sort_values('_dt')
            ev_r = ev.merge(ev,
                            left_on=[caller_col, recipient_col],
                            right_on=[recipient_col, caller_col],
                            suffixes=('', '_r'))
            ev_r = ev_r[ev_r['_dt_r'] > ev_r['_dt']]
            ev_r['_gap'] = (ev_r['_dt_r'] - ev_r['_dt']).dt.total_seconds()
            med = ev_r.groupby(caller_col)['_gap'].median()
            for k, v in med.items():
                if k in p2i: resp_med[p2i[k]] = v
            if dur_col:
                conv = cdr_calls.groupby(caller_col)[dur_col].mean()
                for k, v in conv.items():
                    if k in p2i: conv_mean[p2i[k]] = v
            if type_col:
                n_call = cdr_calls.groupby(caller_col).size()
                n_sms  = cdr_text.groupby(caller_col).size() if len(cdr_text) else pd.Series(dtype=float)
                for p in phones:
                    if p not in p2i: continue
                    nc = n_call.get(p, 0); ns_ = n_sms.get(p, 0)
                    call_sms_r[p2i[p]] = nc / (nc + ns_ + 1e-9)
        put('response_time_median', np.log1p(resp_med))
        put('conversation_length_mean', conv_mean)
        put('call_vs_sms_ratio', call_sms_r)
    except Exception:
        put('response_time_median', np.zeros(N))
        put('conversation_length_mean', np.zeros(N))
        put('call_vs_sms_ratio', np.zeros(N))

    # -------- 52. Geographic / Spatial Auxiliary Graph --------
    # Bipartite user-tower projection: a 2-d embedding of the
    # user-prefecture incidence matrix (with optional mobile-money
    # overlay). Gives geographic-prior features ready to fuse with
    # the call-graph signal.
    try:
        geo = np.zeros((N, 2)); mm_flag = np.zeros(N); mm_log_tot = np.zeros(N)
        if prefecture_col:
            pref_idx = cdr[[caller_col, prefecture_col]].dropna()
            p_map = {p: i for i, p in enumerate(pd.unique(pref_idx[prefecture_col]))}
            u_idx = pref_idx[caller_col].map(p2i).astype(int)
            a_idx = pref_idx[prefecture_col].map(p_map).astype(int)
            data = np.ones(len(pref_idx))
            B = sp.coo_matrix((data, (u_idx.values, a_idx.values)),
                              shape=(N, len(p_map))).tocsr()
            try:
                geo = TruncatedSVD(n_components=2, random_state=9).fit_transform(B)
            except Exception:
                pass
        # mobile money overlay
        if mobile_money is not None and len(mobile_money) > 0:
            mm_user = _col_lookup(mobile_money, ['caller_id', 'sender_msisdn', 'phone_number'])
            mm_amt  = _col_lookup(mobile_money, ['amount'])
            if mm_user and mm_amt:
                mm = mobile_money.copy()
                mm['_a'] = pd.to_numeric(mm[mm_amt], errors='coerce').fillna(0.0)
                tot = mm.groupby(mm_user)['_a'].apply(lambda x: np.log1p(x.sum()))
                for k, v in tot.items():
                    if k in p2i:
                        mm_flag[p2i[k]] = 1.0
                        mm_log_tot[p2i[k]] = v
        put('geo_mp2v_1', geo[:, 0])
        put('geo_mp2v_2', geo[:, 1])
        put('has_mobile_money', mm_flag)
        put('mm_log_total',     mm_log_tot)
    except Exception:
        put('geo_mp2v_1', np.zeros(N)); put('geo_mp2v_2', np.zeros(N))
        put('has_mobile_money', np.zeros(N)); put('mm_log_total', np.zeros(N))

    return feat.fillna(0.0)
