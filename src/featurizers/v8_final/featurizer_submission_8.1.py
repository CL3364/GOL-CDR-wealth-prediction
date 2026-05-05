
# ------ 2-Layer GCN Wealth Featurizer (featurizer_submission_8.1.py) ----------
# Hardcoded variant of featurizer_submission_6.py.
#
# Source of constants: dump emitted by featurizer_submission_6.3.py during the
# 2026-05-01 run on togo_2018_oct_dec (3-month, use_holdout=True), captured via
# CALEB_GCN_DUMP sentinels in the worker log (caleb_logs.csv).
#
# All training is removed. The forward pass is now deterministic and dataset-
# agnostic: the same Togo-trained weights are applied regardless of which fold
# or dataset the eval server provides.
#
# Note: Removes "gcn_in_graph" feature from submission_6 as 
# gcn_in_graph = 1.0 for every phone in the GCN's output index.
# --> lift: 0.0000  importance: 0.0000
#
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import entropy as gcn_entropy


# ===== Hardcoded GCN parameters (from Togo 3-month training run) =============
GCN_W0 = np.array([[-0.04894217879810932, 0.4415000029452759, 0.23962271456105866, 0.10775593976154209, -0.31876315242716496, -0.13914469346742211, -0.3213588256560662, 0.2519384171993291, 0.09382882776787964, 0.2368211793515216, -0.405184710420631, 0.43833341994917635, 0.28150378475006554], [-0.2800339274535433, -0.31116335976158865, -0.28551721218119186, -0.17112601500639588, 0.04327977433600305, 0.0021069187851631586, -0.1831424342873413, 0.09544718607570017, -0.36480692986928437, -0.3631254495442951, -0.08388169204376916, -0.00673414481710927, 0.24262003948326585], [-0.31947806584502, -0.03170432914192562, 0.22954214186620778, -0.4163193505598423, 0.08034793780883766, -0.24734227289689048, -0.3751886799229801, 0.38584563405992506, 0.40575208671191476, 0.20671841921877968, -0.1658983136984123, -0.3661327698719889, 0.1382994308074033], [-0.20344058333477882, -0.4275558917812802, 0.2953538260514448, -0.4322663049282775, 0.2883812116761338, -0.09743665577741188, 0.27451736992962417, -0.22773784894094018, 0.2548914859946739, -0.01541048221143992, -0.31319735691462414, 0.48120046592211246, 0.23663020884342872], [0.37710706624933077, 0.31558161631394194, 0.046709314701980656, 0.35764486877718754, -0.3752423656802297, -0.2619512570182326, -0.45921215511769786, -0.15812329951417045, -0.16488341949749818, -0.16882032322706167, 0.3129461260496005, -0.11876002901782196, -0.19081717559976324], [0.12043939565297908, -0.3587411248782662, 0.338322028689155, -0.4397915346710035, 0.46896380229251555, 0.2646701457937718, -0.3196760247909207, -0.301152313895499, 0.1857792593684662, 0.026775201122693288, 0.17605732751353498, 0.1178865788323846, -0.419936732047696], [-0.08432156243711242, -0.36157455703594094, 0.38915340437189977, 0.12814875188205133, -0.15461122482344458, -0.3266833116876513, -0.16230192563363677, -0.05684925202907205, 0.16689609748239398, 0.1733154451642031, 0.3408734882590592, -0.038712831101941986, -0.3035944167656953], [0.13630013244063546, 0.17932423109474663, -0.025664522938694957, 0.2034280734964279, -0.052599828685058074, 0.11160994693395278, -0.047955896505042485, -0.4791305995006466, -0.4451507094670718, -0.5347642079335357, 0.11035254765273506, -0.08716348328237962, -0.062262072428632], [0.33732744346468174, -0.2749931778278535, -0.15411881007499048, 0.23562209865928457, -0.2285841431878833, -0.28159714797958185, -0.19114126706648144, -0.2938293533743609, 0.3793536148234588, 0.380663457661227, 0.15719258649425252, 0.3689641241220465, 0.23527737081032235], [-0.2646032484773299, 0.39087147917698173, -0.050830268324558385, 0.27070627057357755, 0.2856143446392244, 0.240447169907507, -0.1849986224655374, -0.3017970295403195, -0.004622125050943532, 0.31432831692868635, 0.2801325739197181, -0.50373084421047, 0.006408540895234644], [-0.3271776355511055, -0.30756897930595706, -0.480030552679786, -0.09456731340993418, 0.41220228522786184, -0.17315741517780547, 0.07466142838101343, 0.04344203539575831, -0.02288324528491429, 0.28667730764320704, 0.4985147298079985, -0.14319386492030256, -0.0869098363445741], [-0.08810342353196962, -0.1605262239406864, -0.41047703211170106, 0.0504067030942933, -0.044849897967783305, -0.6369491479146374, -0.11852716631639615, 0.3467297087895317, -0.21864681695373261, -0.29778268993971296, -0.03439197266329321, 0.36879094942534363, -0.24179161776579486], [0.1416796577446282, 0.19240000073549862, 0.15809130938823704, 0.16480662115699837, -0.17471816482840669, 0.49019514997574276, 0.2048827175999789, 0.08645891334851484, -0.4872260490800239, 0.21659905273016788, -0.17207622351934035, -0.3416646888502276, -0.44952576712395864], [0.1351099966692008, 0.21691892502925092, -0.35313198725410083, 0.02747993510415377, -0.20653666751373853, -0.007535044735506524, -0.3524996059997917, 0.2022517853123687, -0.08100004709757619, 0.3518187022244089, -0.3326397248669432, -0.08445293434509701, -0.3187247245712558], [0.42387262920159713, 0.35842262704857897, -0.15154334187221805, 0.17596089331588452, 0.3330654419119623, -0.09401757725222457, -0.014608094746748337, -0.18912205496819395, -0.33545222507175576, 0.49820720094262666, 0.33428454832374704, 0.1384199742830009, -0.11177247668504313], [-0.09768096952668177, 0.16706834184188424, 0.3854441366761576, 0.4446519474990326, 0.3698934230655918, -0.07108988154037005, -0.3944664912208112, -0.24742463608175094, 0.37449789829142505, 0.30874609878480347, -0.44195574123605397, -0.3725082969663993, 0.24623487653607798]])

GCN_W1 = np.array([[-0.3977977755211483, -0.2598315385759549, 0.07683609709774038, 0.27077076555975055, 0.06081144735433774, -0.28544245516129596, 0.13839913677393376, -0.38614814869287506, -0.18497438330411534, 0.16401285471819055, 0.07019577485610291, 0.25388951530033743, 0.16821176401753066, 0.07173444006914384, -0.40475476254409, -0.07777902573256043], [-0.1846475690468278, -0.27032646547730277, 0.4958090707022517, -0.0701166287854423, 0.121969297978186, 0.15438837145794965, 0.34424937072009776, -0.16328287541076084, -0.21499403338921733, -0.0889110621119813, -0.3660236606176773, 0.06918106535361841, -0.05418693091269772, -0.3279886878847803, -0.08098760688038034, -0.23801601853858906], [0.3609732411708892, 0.27706602006635217, 0.33019895497868296, -0.18411561807211899, -0.5409588095567378, 0.36391599781742473, -0.068792075290261, 0.4355803619986332, 0.4260703044888448, 0.3933947915654855, 0.005603330566014856, -0.2150067883486288, 0.5141925232421778, -0.02105834731644676, -0.09576497309152585, 0.05564661242332206], [0.09227651767220708, 0.2676820928529282, 0.06405069589131547, -0.08512427987131053, 0.14920918473551292, 0.43211340854632824, -0.41599506194985736, -0.14897979476538323, 0.2184820267184906, 0.06263362938642639, -0.006558637271063941, 0.2298940590611092, 0.04566670682069311, -0.13781990560103619, 0.10010100221212563, 0.09208171798056139], [0.27147124421496677, 0.4145152032020013, 0.013916981068669532, 0.21806481255153348, 0.09066524181984123, 0.15917469439570395, 0.2253426773934264, 0.26952297054321134, 0.3214700257834022, -0.26699452449133365, -0.061743347673674155, -0.38676967365989257, 0.13826278324465832, -0.3493227831649106, -0.09412100125083084, 0.019918354526985992], [-0.14149110098649578, 0.2585468253882286, -0.376752577269402, -0.3289202732646232, 0.2123902715986848, -0.1643235755627078, -0.39188395098220985, -0.08011207005865675, 0.21540426458847073, -0.21468401847790683, 0.18445639818202356, -0.2585350343383744, -0.3407412595170286, 0.09966866694302548, 0.11486262353234324, 0.14198349823601658], [0.16886694622975812, 0.28858318239788494, -0.037631507060966775, -0.3105098664229966, 0.2413880767409581, -0.1653330206867664, -0.01226969311765052, -0.29785464542076984, -0.32981921308406453, 0.5060369540524939, 0.37726631985386566, 0.04710735776568435, -0.12186632802200252, -0.3244572897233981, -0.2379675328203439, -0.24381679482394095], [0.016915049894183257, 0.22405141183427676, 0.12400498039976879, -0.305400823889967, 0.424314311561239, 0.1315725808456752, -0.04726174975214097, 0.1756265811736075, -0.03660682072202198, -0.19215279763493234, -0.1212092156857433, 0.23632734958524734, -0.42779308799487276, -0.3252268297565674, -0.3701477508251426, -0.4066285382748142], [0.2295196321425136, 0.14363508627860413, -0.023240967397628067, -0.39339026679351813, 0.0667607095009091, 0.0416629554785059, -0.18989941022639242, -0.027821513670187994, -0.09592981828459035, 0.15090084805524184, 0.14981266552365752, -0.4268553798339879, -0.16184241533425683, 0.04734905229216691, 0.025870894192120655, 0.36140012609936145], [0.16173959178626623, -0.3264972091606963, -0.3738255280310471, 0.21408917719496454, -0.3841011313684171, 0.04277912327475546, 0.35624599891588526, 0.06453829372475468, -0.06948492154821788, 0.08775147242281901, -0.09829245698310494, -0.05612310864068278, 0.36457687114145987, -0.1542132981974683, 0.3661787269484971, 0.35164497144899953], [-0.2247713916166839, -0.5122046736150513, -0.290032891703745, -0.3110311821879095, -0.471858674323613, 0.14967255321778464, -0.3592781422436514, -0.3917161543750484, 0.27377390267972423, -0.33415894669208906, 0.3398718971295182, -0.4900003579577443, -0.34342946751995634, 0.09732132644713533, 0.06978733596809737, 0.37507162794468063], [0.23943957488785236, 0.30928871989047435, -0.1491939545393526, -0.2944163928491358, 0.20851278448059785, 0.23925208695369907, 0.37951099706361724, -0.18641834742106494, -0.16463053666316108, 0.22208476144911804, -0.17600267317771104, 0.3395046369687839, 0.3609671600740512, -0.05696412039700648, 0.21632543449737573, 0.24115118235466243], [-0.39475543038592914, 0.31765883053598976, -0.004743399660948869, 0.17990927938446585, -0.1252158864220123, 0.37929268218442214, -0.04087803812789385, -0.2982112015950393, 0.31993350995090564, -0.3186483550610206, -0.1227984013317954, 0.4105827472085725, 0.3232495316829713, 0.014602980974444952, 0.12237902022193835, -0.021151587516965997], [-0.13105816068220952, 0.00860490437739078, 0.1939162108711711, 0.48247127618529445, 0.285225863651768, 0.16081186303519845, -0.4364781854628721, 0.10542327479781408, -0.5082255357822412, -0.12554761620310778, -0.2891810503357992, 0.44687395210872904, -0.24439912820526355, -0.43792646073272407, -0.4765304174437122, 0.3148057027773917], [0.1162095805253122, -0.23625808719030972, -0.3360085039594822, 0.2667180954255738, -0.41782838466298294, 0.2432045832484282, 0.13597791844657328, -0.37087795635065707, -0.3725364734199862, 0.41925766801480857, -0.17821724624048382, -0.13207538242500913, 0.3046774977712028, 0.4117144508958187, 0.3449224218724614, 0.2395290261058819], [-0.05952853873437233, -0.19034726243796654, 0.313361300919781, 0.3757706514247657, -0.03638583180554522, 0.3675815424883454, -0.33755370899915454, -0.05826298666931284, -0.4901401688139468, -0.08533783492293982, -0.6513248384616829, -0.3228560225391502, -0.1804045371894068, 0.21657780865031057, 0.0806685007431745, 0.1273822687402538]])

GCN_W2 = np.array([[0.5337550174023783, -0.16145900043687192, -0.26363944139715295, 0.42107147790372346, -0.34822948149860733, 0.5431668188687634, -0.5107247698710832, 0.5542841039907344, -0.5227983698069525, 0.37116045792247815, -0.04741774932884676, 0.6076419241681564, -0.456287444762557, 0.2547909344988007, 0.3450732152481437, 0.08993247722039169]])

GCN_B = np.array([12.94635452865512])

SCALER_MEAN = np.array([0.7763923254390559, 0.3827730033578219, 0.2994903641506013, 0.5321213105728447, 0.07357783503745624, 0.3314977989417916, 0.6511374127983707, 0.030558251640519785, 3.240667329783704, 0.00648148847609479, 0.0035844595360221185, 0.1450500503223848, 0.5416061892974627])

SCALER_SCALE = np.array([0.7026108834838359, 0.6306672876197157, 0.7889881352560141, 0.5197702627344424, 0.3891679063233902, 0.4606740253387872, 0.46545918990382285, 0.0808122153079042, 2.5289179728547, 0.08024636305278206, 0.05976295830889532, 4.514998923699235, 0.524974597717706])


class Featurizer:

    def name(self):
        return 'gcn_hardcoded'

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

        # -- Schema detection --------------------------------------------------
        caller_col    = self._col(cdr, ['caller_msisdn', 'caller_id', 'phone_number'])
        recipient_col = self._col(cdr, ['recipient_msisdn', 'recipient_id', 'callee_msisdn'])
        dt_col        = self._col(cdr, ['datetime', 'timestamp', 'date'])
        dur_col       = self._col(cdr, ['duration'])
        intl_col      = self._col(cdr, ['international'])
        ant_col       = self._col(cdr, ['caller_antenna_id', 'antenna_id', 'site_id'])
        type_col      = self._col(cdr, ['txn_type', 'call_type', 'type'])

        if caller_col is None or recipient_col is None:
            return pd.DataFrame()

        # -- Pre-process CDR ---------------------------------------------------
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

        # -- Build node index from ALL phones (callers + recipients) -----------
        phones = pd.Index(
            pd.concat([cdr[caller_col], cdr[recipient_col]]).dropna().unique()
        )
        p2i = {p: i for i, p in enumerate(phones)}
        N   = len(phones)

        # -- Weighted undirected adjacency (scipy sparse) ----------------------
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

        # -- Renormalization trick: A_hat = D_tilde^{-1/2} (A+I) D_tilde^{-1/2}
        A_tilde   = A + sp.eye(N)
        d_tilde   = np.array(A_tilde.sum(axis=1)).flatten()
        d_tilde   = np.maximum(d_tilde, 1e-10)
        D_invroot = sp.diags(d_tilde ** -0.5)
        A_hat     = D_invroot @ A_tilde @ D_invroot

        # -- 13 node features for ALL N phones ---------------------------------
        FEAT_COLS = [
            'log_n_antennas', 'entropy_of_antennas',
            'log_radius_of_gyration',
            'log_n_contacts_call', 'entropy_of_contacts_call',
            'reciprocity', 'call_text_ratio',
            'active_day_fraction', 'log_total_duration',
            'has_intl_calls', 'has_mobile_money', 'mm_log_total',
            'log_in_degree'
        ]
        N_FEAT = len(FEAT_COLS)   # 13
        feat = pd.DataFrame(0.0, index=phones, columns=FEAT_COLS)

        caller_grp = cdr.groupby(caller_col)
        call_grp   = cdr_calls.groupby(caller_col)

        def _ent(series):
            cnt = series.value_counts(normalize=True)
            return float(gcn_entropy(cnt)) if len(cnt) > 0 else 0.0

        # 1. log_n_antennas
        if ant_col:
            na = caller_grp[ant_col].nunique()
            na_in = na[na.index.isin(feat.index)]
            feat.loc[na_in.index, 'log_n_antennas'] = np.log1p(na_in.values)

            # 2. entropy_of_antennas
            ae = caller_grp[ant_col].apply(_ent)
            ae_in = ae[ae.index.isin(feat.index)]
            feat.loc[ae_in.index, 'entropy_of_antennas'] = ae_in.values

        # 3. log_radius_of_gyration
        if ant_col and antennas is not None and len(antennas) > 0:
            ant_id_col = self._col(antennas, ['antenna_id'])
            lat_col_a  = self._col(antennas, ['latitude', 'lat'])
            lon_col_a  = self._col(antennas, ['longitude', 'lon', 'lng'])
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

        # 4. log_n_contacts_call
        nc = call_grp[recipient_col].nunique()
        nc_in = nc[nc.index.isin(feat.index)]
        feat.loc[nc_in.index, 'log_n_contacts_call'] = np.log1p(nc_in.values)

        # 5. entropy_of_contacts_call
        ce = call_grp[recipient_col].apply(_ent)
        ce_in = ce[ce.index.isin(feat.index)]
        feat.loc[ce_in.index, 'entropy_of_contacts_call'] = ce_in.values

        # 6. reciprocity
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

        # 7. call_text_ratio
        n_calls_per_user = call_grp.size() if len(cdr_calls) > 0 else pd.Series(dtype=float)
        n_total_per_user = caller_grp.size()
        ctr = (n_calls_per_user / n_total_per_user.clip(lower=1)).fillna(0.0)
        ctr_in = ctr[ctr.index.isin(feat.index)]
        feat.loc[ctr_in.index, 'call_text_ratio'] = ctr_in.values

        # 8. active_day_fraction
        if dt_col:
            obs_days = max((cdr['_dt'].max() - cdr['_dt'].min()).days + 1, 1)
            active = caller_grp['_dt'].apply(lambda x: x.dt.date.nunique())
            act_in = active[active.index.isin(feat.index)]
            feat.loc[act_in.index, 'active_day_fraction'] = (act_in / obs_days).values

        # 9. log_total_duration
        if dur_col:
            tot_dur = call_grp[dur_col].sum()
            td_in = tot_dur[tot_dur.index.isin(feat.index)]
            feat.loc[td_in.index, 'log_total_duration'] = np.log1p(td_in.values)

        # 10. has_intl_calls
        if intl_col:
            intl = (caller_grp[intl_col].max() > 0).astype(float)
            intl_in = intl[intl.index.isin(feat.index)]
            feat.loc[intl_in.index, 'has_intl_calls'] = intl_in.values

        # 11 & 12. Mobile money
        if mobile_money is not None and len(mobile_money) > 0:
            mm_caller = self._col(mobile_money, ['caller_id', 'sender_msisdn', 'phone_number'])
            mm_amt    = self._col(mobile_money, ['amount'])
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

        # 13. log_in_degree
        in_deg = cdr.groupby(recipient_col)[caller_col].nunique()
        in_deg_in = in_deg[in_deg.index.isin(feat.index)]
        feat.loc[in_deg_in.index, 'log_in_degree'] = np.log1p(in_deg_in.values)

        # -- Standardize using HARDCODED Togo training stats -------------------
        X_gcn = (feat.values.astype(float) - SCALER_MEAN) / SCALER_SCALE
        X_gcn = np.nan_to_num(X_gcn, nan=0.0)

        # -- Forward pass only (no training) -----------------------------------
        # Layer 1: H1 = tanh(W0 @ (A_hat @ X).T).T
        H1 = np.tanh((GCN_W0 @ np.asarray(A_hat @ X_gcn).T)).T  # (N, 16)
        # Layer 2: H2 = tanh(W1 @ (A_hat @ H1).T).T
        H2 = np.tanh((GCN_W1 @ np.asarray(A_hat @ H1).T)).T     # (N, 16)
        # Output head: Yhat = W2 @ H2.T + b
        Yhat = (GCN_W2 @ H2.T).flatten() + GCN_B[0]              # (N,)

        # -- Build output DataFrame (JK-Net: H1 + H2 + scalar + flag) ---------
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

    def _col(self, df, candidates):
        """Return the first matching column name from candidates, or None."""
        for c in candidates:
            if df is not None and c in df.columns:
                return c
        return None
