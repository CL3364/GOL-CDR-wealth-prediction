"""Generate GCN Diagnostic PDF — Post-Submission Analysis."""
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak, KeepTogether
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY

OUTPUT = '/Users/caleblee/Desktop/Projects/URAP/GCN_Diagnostic.pdf'

# ── Styles ────────────────────────────────────────────────────────────────────
base = getSampleStyleSheet()

def style(name, parent='Normal', **kw):
    return ParagraphStyle(name, parent=base[parent], **kw)

TITLE   = style('Title',   'Heading1', fontSize=20, textColor=colors.HexColor('#1a1a2e'),
                spaceAfter=4, spaceBefore=0, leading=26)
SUBTITLE= style('Sub',     'Normal',   fontSize=12, textColor=colors.HexColor('#444444'),
                spaceAfter=6, leading=16)
H1      = style('H1',      'Heading1', fontSize=14, textColor=colors.HexColor('#16213e'),
                spaceAfter=4, spaceBefore=14, leading=18)
H2      = style('H2',      'Heading2', fontSize=11, textColor=colors.HexColor('#0f3460'),
                spaceAfter=3, spaceBefore=10, leading=14)
BODY    = style('Body',    'Normal',   fontSize=9,  leading=14, spaceAfter=5,
                textColor=colors.HexColor('#2d2d2d'))
BODYJUST= style('BodyJ',   'Normal',   fontSize=9,  leading=14, spaceAfter=5,
                textColor=colors.HexColor('#2d2d2d'), alignment=TA_JUSTIFY)
BOLD    = style('Bold',    'Normal',   fontSize=9,  leading=14, spaceAfter=5,
                fontName='Helvetica-Bold')
CODE    = style('Code',    'Normal',   fontSize=8,  leading=11, fontName='Courier',
                textColor=colors.HexColor('#1a1a8e'),
                backColor=colors.HexColor('#f4f4f8'), spaceAfter=5,
                leftIndent=12, rightIndent=12)
BULLET  = style('Bullet',  'Normal',   fontSize=9,  leading=13, spaceAfter=3,
                leftIndent=20, bulletIndent=8)
CAPTION = style('Caption', 'Normal',   fontSize=8,  leading=10, spaceAfter=2,
                textColor=colors.HexColor('#666666'), fontName='Helvetica-Oblique')
WARN    = style('Warn',    'Normal',   fontSize=9,  leading=13, spaceAfter=4,
                textColor=colors.HexColor('#8b0000'), fontName='Helvetica-Bold')
NOTE    = style('Note',    'Normal',   fontSize=9,  leading=13, spaceAfter=4,
                textColor=colors.HexColor('#005500'), fontName='Helvetica-Bold')
ALERT   = style('Alert',   'Normal',   fontSize=9,  leading=13, spaceAfter=4,
                textColor=colors.HexColor('#8b4500'), fontName='Helvetica-Bold')

# ── Table helpers ──────────────────────────────────────────────────────────────
HDR_BG   = colors.HexColor('#16213e')
HDR_FG   = colors.white
ROW_ALT  = colors.HexColor('#eef2f7')
ROW_NORM = colors.white
GRID     = colors.HexColor('#cccccc')
RED_BG   = colors.HexColor('#fff0f0')
AMBER_BG = colors.HexColor('#fffbe6')
GREEN_BG = colors.HexColor('#f0fff4')

def table_style(nrows, header_rows=1, row_overrides=None):
    cmds = [
        ('BACKGROUND', (0, 0), (-1, header_rows-1), HDR_BG),
        ('TEXTCOLOR',  (0, 0), (-1, header_rows-1), HDR_FG),
        ('FONTNAME',   (0, 0), (-1, header_rows-1), 'Helvetica-Bold'),
        ('FONTSIZE',   (0, 0), (-1, header_rows-1), 8),
        ('ALIGN',      (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN',     (0, 0), (-1, -1), 'TOP'),
        ('FONTNAME',   (0, header_rows), (-1, -1), 'Helvetica'),
        ('FONTSIZE',   (0, header_rows), (-1, -1), 8),
        ('GRID',       (0, 0), (-1, -1), 0.4, GRID),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING',   (0, 0), (-1, -1), 6),
        ('RIGHTPADDING',  (0, 0), (-1, -1), 6),
    ]
    for r in range(header_rows, nrows):
        bg = ROW_ALT if r % 2 == 0 else ROW_NORM
        cmds.append(('BACKGROUND', (0, r), (-1, r), bg))
    if row_overrides:
        cmds.extend(row_overrides)
    return TableStyle(cmds)

def p(text, sty=BODY):   return Paragraph(text, sty)
def h1(text):            return Paragraph(text, H1)
def h2(text):            return Paragraph(text, H2)
def sp(h=6):             return Spacer(1, h)
def hr():                return HRFlowable(width='100%', thickness=0.5,
                                           color=colors.HexColor('#aaaaaa'),
                                           spaceAfter=6, spaceBefore=2)
def bullet(text):        return Paragraph(f'• {text}', BULLET)
def warn(text):          return Paragraph(text, WARN)
def note(text):          return Paragraph(text, NOTE)
def alert(text):         return Paragraph(text, ALERT)
def code(text):          return Paragraph(text, CODE)

# ══════════════════════════════════════════════════════════════════════════════
story = []

# ── Cover ──────────────────────────────────────────────────────────────────────
story += [
    sp(16),
    p('URAP Research Project  ·  Togo CDR Featurization', CAPTION),
    Paragraph('GCN Submission Diagnostic', TITLE),
    p('Why featurizer_submission_5.py (gcn) performs poorly on real 2018 Togo CDR data '
      '— root causes, structural flaws, and a path forward', SUBTITLE),
    p('April 2026', CAPTION),
    sp(8), hr(), sp(4),
]

# ── Executive Summary ──────────────────────────────────────────────────────────
story += [h1('Executive Summary'), sp(4)]

story.append(p(
    'The GCN submission achieved <b>RF R² = 0.089</b> on real data — significantly below '
    'the baseline and the convolution-based submissions. This document identifies '
    '<b>six layered root causes</b>, ranging from a fundamental API mismatch (no real labels '
    'available at inference time) to architectural choices (single-scalar output, graph '
    'smoothing, collinearity) that collectively explain the failure. Each root cause is '
    'analyzed technically, with supporting evidence from the code and submission results.',
    BODYJUST
))
story.append(sp(6))

# Performance scorecard
perf_data = [
    ['Featurizer', 'Model', 'Holdout R²', 'Pearson', 'Spearman', 'Assessment'],
    ['gcn (sub5)', 'Lasso',         '0.0429', '0.217', '0.273', 'Near-zero predictive power'],
    ['gcn (sub5)', 'Ridge',         '0.0429', '0.217', '0.273', 'Identical to Lasso — collapsed'],
    ['gcn (sub5)', 'Random Forest', '0.0893', '0.299', '0.271', 'Best standalone — still very low'],
    ['gcn (sub5)', 'Neural Net',    '0.0933', '0.303', '0.273', 'Best standalone — marginal'],
    ['Merged+existing', 'Lasso',    '0.1872', '0.447', '0.405', 'Some lift — GCN adds noise'],
    ['Merged+existing', 'Ridge',    '−169.3', '0.022', '0.305', 'CATASTROPHIC — collinearity'],
    ['Merged+existing', 'RF',       '0.2074', '0.466', '0.422', 'Small lift over existing alone'],
    ['Merged+existing', 'Neural Net','−0.469','0.217', '0.360', 'Worse than no GCN features'],
]

row_overrides = [
    ('BACKGROUND', (0, 7), (-1, 7), RED_BG),
    ('TEXTCOLOR',  (0, 7), (-1, 7), colors.HexColor('#8b0000')),
    ('FONTNAME',   (0, 7), (-1, 7), 'Helvetica-Bold'),
    ('BACKGROUND', (0, 9), (-1, 9), RED_BG),
    ('TEXTCOLOR',  (0, 9), (-1, 9), colors.HexColor('#8b0000')),
    ('FONTNAME',   (0, 9), (-1, 9), 'Helvetica-Bold'),
]
t = Table(perf_data, colWidths=[0.9*inch, 0.9*inch, 0.7*inch, 0.55*inch, 0.6*inch, 2.3*inch])
t.setStyle(table_style(len(perf_data), row_overrides=row_overrides))
story += [t, sp(10)]

# ── Section 1: Root Cause #1 ───────────────────────────────────────────────────
story += [PageBreak(), h1('Root Cause 1 — No Consumption Labels at Inference Time (Fatal)'), sp(4)]

story.append(warn('Severity: FATAL. This single issue invalidates the entire GCN training approach.'))
story.append(sp(6))

story.append(h2('1.1  What the Code Does'))
story.append(p(
    'The GCN was designed with two training modes: <b>real labels</b> (when a '
    '<i>consumption</i> DataFrame is passed) and <b>proxy labels</b> (fallback). '
    'In the notebook, consumption labels are available and the GCN trains as a '
    'supervised semi-supervised model on log(consumption).'
))
story.append(code(
    'def featurize(self, cdr, mobile_money, mobile_data, recharges,\n'
    '              antennas, shapefiles, consumption=None):   # ← extra param\n'
    '    ...\n'
    '    if consumption is not None and len(consumption) > 0:\n'
    '        # Real labels path — trains on log_consumption\n'
    '    else:\n'
    '        # PROXY PATH — trains on log_mobiledata_days or active_day_fraction'
))
story.append(h2('1.2  What the Server Actually Calls'))
story.append(p(
    'The evaluation server calls the standard featurizer interface defined in CLAUDE.md:'
))
story.append(code(
    'featurize(self, cdr, mobile_money, mobile_data, recharges, antennas, shapefiles)'
))
story.append(p(
    '<b>consumption is never passed by the server.</b> It defaults to None. '
    'The GCN always falls into the proxy training path on real data.'
))

story.append(h2('1.3  What Proxy Training Actually Produces'))
story.append(p(
    'The fallback proxy is <b>log_mobiledata_days</b> (if available) or '
    '<b>active_day_fraction</b>. The GCN trains to minimize MSE against this proxy, '
    'not against log_consumption. The resulting <i>gcn_pred</i> output is therefore '
    'a graph-smoothed prediction of mobile data usage — not consumption.'
))
story.append(p(
    'The correlation chain is: gcn_pred ≈ f(mobile_data_days) via graph smoothing. '
    'The correlation of mobile_data_days with consumption is r≈0.63 on synthetic '
    'data — but on real data this correlation may be different. More critically, '
    'the GCN does not minimize prediction error directly against consumption; '
    'it minimizes against an intermediate variable, adding a second source of '
    'approximation error on top of the graph propagation noise.'
))
story.append(sp(4))

proxy_chain = [
    ['Step', 'Variable', 'Correlation with Consumption'],
    ['1', 'log_mobiledata_days (proxy target)', 'r ≈ 0.63 (synthetic)'],
    ['2', 'GCN trained to predict proxy', 'Some fraction of r ≈ 0.63'],
    ['3', 'Graph smoothing applied (A_hat × X)', 'Diluted by neighbor averaging'],
    ['4', 'gcn_pred output = smoothed proxy prediction', 'Much lower than r ≈ 0.63'],
    ['5', 'gcn_pred used as feature in RF/Lasso', 'Further information loss'],
    ['Observed', 'RF Holdout R² on real data', '0.089 — consistent with severe attenuation'],
]
tp = Table(proxy_chain, colWidths=[0.45*inch, 2.7*inch, 2.8*inch])
tp.setStyle(table_style(len(proxy_chain)))
story += [tp, sp(8)]

story.append(h2('1.4  Evidence'))
story.append(p(
    'If real consumption labels were available, the GCN trains on all labeled phones '
    'with 20k epochs of SGD. The synthetic-data R² reaches 0.37 in this mode. '
    'The real-data R² of 0.089 is consistent with proxy training — the 6× gap '
    'directly reflects the difference between training on consumption vs. a proxy.'
))

# ── Section 2: Root Cause #2 ──────────────────────────────────────────────────
story += [PageBreak(), h1('Root Cause 2 — Single-Scalar Output Collapses All Information'), sp(4)]

story.append(alert('Severity: HIGH. Reduces the GCN\'s rich learned representation to one noisy number.'))
story.append(sp(6))

story.append(h2('2.1  Architecture Output Path'))
story.append(p(
    'The GCN architecture is: Input (10 features) → GCNLayer(10→5, tanh) → '
    'LinearOutputLayer(5→1). The GCNLayer produces a 5-dimensional hidden '
    'representation H1 for each node. The LinearOutputLayer collapses this to '
    'a single scalar.'
))
story.append(code(
    '# Architecture produces (N, 5) hidden representations ...\n'
    'H1_final   = gcn1.forward(A_hat, X_gcn)   # shape: (N, 5)\n'
    'Yhat_final = outl.forward(H1_final)        # shape: (N,)  ← COLLAPSES to 1D\n'
    '\n'
    '# ... but only the scalar is returned:\n'
    "gcn_df = pd.DataFrame({'gcn_pred': Yhat_final, 'gcn_in_graph': 1.0}, index=phones)"
))

story.append(h2('2.2  Why This Matters'))
story.append(p(
    'The 5-dimensional H1 representations contain the full learned graph-structural '
    'information. By collapsing to a single scalar, the featurizer discards 80% of '
    'the GCN\'s information. Compare output dimensionality across submissions:'
))

dim_data = [
    ['Submission', 'Features Returned', 'Downstream Model Has'],
    ['submission_2 (mm_convolution)', '4 features', '4 distinct MM signals'],
    ['submission_4 (spectral)', '17 features (16 eigenvectors + flag)', '16-D graph structure'],
    ['submission_5 (gcn) — current', '2 features (gcn_pred + gcn_in_graph)', '1 noisy proxy scalar + constant'],
]
td = Table(dim_data, colWidths=[1.6*inch, 1.7*inch, 2.9*inch])
td.setStyle(table_style(len(dim_data)))
story += [td, sp(6)]

story.append(p(
    'The 5D H1 layer, if returned directly, would give the downstream RF/Lasso '
    'model five complementary graph-structural features. The scalar projection '
    'Yhat = W·H1 + b is a <i>single weighted combination</i> of those five '
    'dimensions — one that was optimized against the proxy target, not against '
    'consumption.'
))

story.append(h2('2.3  gcn_in_graph is a Constant'))
story.append(p(
    'The second output feature, <i>gcn_in_graph</i>, is set to 1.0 for every '
    'phone in the CDR graph and filled with 0.0 for non-CDR phones (via fillna). '
    'For the evaluation cohort (phones in the consumption survey), this is '
    'effectively a binary constant — it provides zero within-sample discriminative '
    'power and contributes noise in collinear settings.'
))
story.append(code(
    "gcn_df = pd.DataFrame({\n"
    "    'gcn_pred':     Yhat_final,\n"
    "    'gcn_in_graph': 1.0          # ← constant 1.0 for all CDR phones\n"
    "}, index=phones)\n"
    "return gcn_df.fillna(0.0)        # ← 0.0 only for phones not in CDR at all"
))

# ── Section 3: Root Cause #3 ──────────────────────────────────────────────────
story += [PageBreak(), h1('Root Cause 3 — Graph Smoothing Degrades Individual Signal'), sp(4)]

story.append(alert('Severity: MEDIUM-HIGH. The A_hat multiplication averages features across neighbors.'))
story.append(sp(6))

story.append(h2('3.1  The Renormalization Trick and Its Effect'))
story.append(p(
    'The Kipf & Welling GCN uses the normalized adjacency '
    'Â = D̃⁻¹/²(A + I)D̃⁻¹/² in each layer\'s forward pass. '
    'This has a specific mathematical effect on node features:'
))
story.append(code(
    '# Each GCNLayer forward pass:\n'
    'AX = A_hat @ X    # node features become weighted averages of neighborhood\n'
    'H  = tanh(W @ AX) # then projected'
))
story.append(p(
    'For node <i>i</i>, the row (A_hat @ X)[i] is a convex combination of node '
    '<i>i</i>\'s own features and the normalized features of all its neighbors. '
    'This means every node\'s representation is blended with its call partners.'
))

story.append(h2('3.2  Why Smoothing Hurts in This Dataset'))
story.append(p(
    'The homophily assumption underlying GCN smoothing is that connected nodes '
    'have similar labels — i.e., that people who call each other have similar '
    'consumption levels. This is partially true in social networks (r≈0.3–0.5 '
    'in sociological studies), but CDR call graphs also include many '
    'low-to-high wealth connections (e.g., a wealthy person calling a merchant, '
    'a domestic worker calling an employer).'
))
story.append(p(
    'In the Togo CDR graph specifically:'
))
for pt in [
    'All 618 labeled phones are callers; their 1-hop neighbors are unlabeled recipients.',
    'Labeled phones never directly share edges with other labeled phones.',
    'The GCN effectively pools labeled node features with unlabeled neighbor features.',
    'If those neighbors have different true consumption, smoothing adds noise rather than signal.',
]:
    story.append(bullet(pt))
story.append(sp(4))
story.append(p(
    'A 2-layer GCN reaches 2-hop neighborhoods. This means every labeled node\'s '
    'final embedding is influenced by the features of callers who called '
    '<i>recipients</i> of the labeled phone. This is a very distant structural '
    'relationship and likely dilutes rather than enriches the representation.'
))

story.append(h2('3.3  Quantitative Impact'))
story.append(p(
    'If input feature i has Pearson r=0.60 with consumption (like log_n_antennas), '
    'after one A_hat multiplication the effective correlation drops to approximately '
    'r × ρ, where ρ is the intra-neighborhood label correlation. For a graph with '
    'mixed-wealth caller-recipient pairs, ρ might be 0.3–0.5, reducing the effective '
    'correlation to 0.18–0.30. Two layers compound this: r × ρ². '
    'This explains why the GCN output, despite starting from features with r≈0.60, '
    'produces final predictions with Pearson≈0.30 on real data.'
))

# ── Section 4: Root Cause #4 ──────────────────────────────────────────────────
story += [PageBreak(), h1('Root Cause 4 — Catastrophic Collinearity in Merged Mode'), sp(4)]

story.append(warn('Severity: FATAL for Ridge. Manifests as R² = −169.3.'))
story.append(sp(6))

story.append(h2('4.1  The Observed Catastrophe'))
story.append(p(
    'Ridge regression with merged features produces <b>Holdout R² = −169.3</b>. '
    'This is not a numerical artifact — it indicates that Ridge is fitting a '
    'wildly wrong model that makes predictions far worse than predicting the mean.'
))

story.append(h2('4.2  Mechanism: Near-Perfect Collinearity'))
story.append(p(
    'The GCN internally computes 10 node features before training: '
    'log_n_antennas, entropy_of_antennas, log_n_contacts_call, entropy_of_contacts_call, '
    'log_mobiledata_days, active_day_fraction, log_total_duration, has_intl_calls, '
    'has_mobile_money, mm_log_total. '
    'These are the same features that CIDER computes and that already exist in the '
    '"existing features" dataset.'
))
story.append(p(
    'When gcn_pred is merged with existing CIDER features, the design matrix contains:'
))
for pt in [
    'Existing CIDER feature: number_of_antennas (r=0.656 with consumption)',
    'GCN internally used: log_n_antennas = log1p(number_of_antennas) — monotone transform of same variable',
    'gcn_pred = nonlinear function of these same 10 features after graph smoothing',
    'Result: gcn_pred is approximately a smooth nonlinear combination of existing CIDER features',
]:
    story.append(bullet(pt))
story.append(sp(4))

story.append(p(
    'Ridge regression with collinear features inflates coefficient magnitudes dramatically. '
    'When the regularization parameter λ is not tuned for this collinearity level, '
    'the coefficients blow up and predictions become numerically unstable on the test set. '
    'The R²=−169 corresponds to predictions with MSE ≈ 170× the variance of Y — '
    'the model is predicting values roughly 13× the scale of the true consumption range.'
))

story.append(h2('4.3  Why Ridge but Not RF?'))
story.append(p(
    'Random Forest is collinearity-robust by construction. It subsamples features at '
    'each split (mtry), so correlated features simply compete and cancel within the '
    'ensemble — the prediction itself doesn\'t blow up. Lasso implicitly selects '
    'one representative of a correlated group (sets others to zero). Only Ridge '
    'assigns nonzero weights to all collinear features simultaneously, causing '
    'the coefficient cancellation instability.'
))
story.append(code(
    '# Ridge objective (no feature selection):\n'
    '# min Σ(y - Xβ)² + λΣβ²\n'
    '# If X1 ≈ X2 (collinear), β1 and β2 individually blow up in opposite signs\n'
    '# even though β1*X1 + β2*X2 ≈ 0 in-sample.\n'
    '# On test set, small distributional shift amplifies the blow-up → R² = -169'
))

# ── Section 5: Root Cause #5 ──────────────────────────────────────────────────
story += [PageBreak(), h1('Root Cause 5 — Training Instability with Vanilla SGD'), sp(4)]

story.append(alert('Severity: MEDIUM. Affects convergence quality even with correct labels.'))
story.append(sp(6))

story.append(h2('5.1  Optimizer Architecture'))
story.append(p(
    'The GCN uses vanilla stochastic gradient descent (SGD) with fixed learning '
    'rate lr=0.2 and L2 weight decay wd=0.025. The backward pass is hand-coded '
    'using numpy with no momentum, no adaptive step size, and no learning rate schedule.'
))
story.append(code(
    '# GradDescentOptim — no Adam, no momentum, no lr decay\n'
    'opt = GradDescentOptim(lr=0.2, wd=0.025)\n'
    '\n'
    '# Weight update per epoch:\n'
    'W -= lr * (gradient + wd/n_train * W)'
))

story.append(h2('5.2  Known Convergence Problems'))
story.append(p(
    'The gcn_summary.py from a prior session already documented this:'
))
for pt in [
    'Model never triggers early stopping — still slowly improving at epoch 20,000 on synthetic data.',
    'SGD on a graph-structured problem with N~2,666 nodes and n_train~494 has extremely slow gradient flow.',
    'With lr=0.2 and no adaptive step, gradients oscillate near the optimum rather than converging.',
    'Proper fix requires Adam optimizer (first + second moment estimates) — increases convergence speed 10–100×.',
]:
    story.append(bullet(pt))
story.append(sp(4))

story.append(h2('5.3  Impact on Real Data'))
story.append(p(
    'Even in the (hypothetical) scenario where real consumption labels were available, '
    'the optimizer\'s slow convergence means the model might reach only 60–70% of its '
    'optimal solution within 20,000 epochs. With proxy labels, this matters even more: '
    'the proxy correlation with consumption is already low, so the model must converge '
    'fully to extract maximum signal — partial convergence leaves the majority of that '
    'signal on the table.'
))

story.append(h2('5.4  Backward Pass Fragility'))
story.append(p(
    'The backward pass is hardcoded for the tanh activation:'
))
story.append(code(
    'def backward(self, optim, update=True):\n'
    '    dtanh = 1.0 - self._H.T ** 2    # ← hardcoded tanh derivative\n'
    '    d2    = optim.out * dtanh\n'
    '    ...'
))
story.append(p(
    'Changing the activation to ReLU, sigmoid, or any other function would silently '
    'produce wrong gradients without any error. The architecture is not '
    'extensible — adding a third GCN layer or changing the activation requires '
    'rewriting both forward and backward methods.'
))

# ── Section 6: Root Cause #6 ──────────────────────────────────────────────────
story += [PageBreak(), h1('Root Cause 6 — Graph Construction Issues on Real Data'), sp(4)]

story.append(alert('Severity: MEDIUM. Real data may expose edge cases that synthetic data does not.'))
story.append(sp(6))

story.append(h2('6.1  Edge Weight Construction'))
story.append(p(
    'The adjacency matrix uses log1p(call_count) as edge weights:'
))
story.append(code(
    'ep = cdr.groupby([caller_col, recipient_col]).size().reset_index(name="count")\n'
    'wt = np.log1p(ep["count"].values)   # log-compressed call count\n'
    'A  = sp.coo_matrix((wa, (sa, da)), shape=(N, N)).tocsr()  # symmetric'
))
story.append(p(
    'On real 2018 Togo CDR data, the graph is likely to have: '
    '(1) Many more nodes than synthetic (tens of thousands vs. ~2,600 in synthetic). '
    '(2) Power-law degree distribution — a few super-nodes (agents, merchants) '
    'with thousands of edges and millions of nodes with only 1–2 edges. '
    '(3) The renormalization D̃⁻¹/² normalizes by degree, but super-nodes still '
    'dominate the aggregation step and pull neighbor embeddings toward their values.'
))

story.append(h2('6.2  Large Graph Scale'))
story.append(p(
    'The GCN iterates 20,000 epochs over the full N×N (sparse) adjacency. '
    'On real Togo CDR with potentially 50,000–500,000 unique phone numbers, '
    'each forward pass (A_hat @ X) is a large sparse-dense matrix multiplication. '
    'Computational cost scales as O(|E| × d) where |E| = number of edges and '
    'd = feature dimension. This could cause the server to time out or exhaust memory.'
))

story.append(h2('6.3  Call Type Filtering Robustness'))
story.append(code(
    'if type_col and cdr[type_col].dtype == object:\n'
    '    call_mask = cdr[type_col].str.lower().str.contains("call", na=False)\n'
    '    cdr_calls = cdr[call_mask] if call_mask.sum() > 0 else cdr'
))
story.append(p(
    'This filters CDR to voice calls when a type column exists. '
    'On real Togo CDR, if all records are voice (no SMS), the filter may match '
    'all records, or if the type values use a different convention, it may match '
    'none. The fallback (return all cdr) prevents errors but may include non-call '
    'records in call-specific features like log_total_duration.'
))

# ── Section 7: Structural Design Flaws ────────────────────────────────────────
story += [PageBreak(), h1('7  Structural Design Flaws of the GCN Approach'), sp(4)]

story.append(p(
    'Beyond the implementation bugs, the GCN approach has deeper structural issues '
    'that cannot be fixed without changing the fundamental architecture.'
))
story.append(sp(4))

issues = [
    ('7.1  Labeled Node Isolation',
     'All labeled phones (in the consumption survey) are callers. Their immediate '
     '1-hop neighbors are unlabeled recipients. Labeled nodes never share direct edges '
     'with other labeled nodes. This means the GCN\'s key strength — propagating '
     'supervised signal between neighboring labeled nodes — does not apply. '
     'The model effectively behaves like an MLP on graph-averaged individual features, '
     'not a semi-supervised learning model.',
     'high'),
    ('7.2  69% of Labeled Phones Not in CDR Graph',
     'Approximately 1,382 of 2,000 consumption-labeled phones never appear as callers '
     'or recipients in the CDR data. For these phones, all GCN features default to 0. '
     'The downstream ML model sees 69% of the evaluation set with zero-valued GCN '
     'features, which provides no signal for those individuals and may actually hurt '
     'model fit by introducing a spurious zero-cluster.',
     'fatal'),
    ('7.3  GCN vs. Simple Features: Diminishing Returns',
     'The GCN computes 10 input features (log_n_antennas, entropy_of_antennas, etc.), '
     'applies graph smoothing (which reduces individual discriminative power), trains '
     'a nonlinear transformation, and returns a single scalar. A simple featurizer '
     'returning these same 10 features directly — without graph smoothing or neural '
     'training — would likely outperform the GCN because: (1) no information collapsed '
     'to single scalar, (2) no neighbor averaging, (3) no proxy target approximation.',
     'high'),
    ('7.4  Semi-Supervised Label Propagation Requires True Labels',
     'The semi-supervised GCN derives its advantage from propagating ground-truth '
     'labels to unlabeled neighbors. Without real consumption labels (which are not '
     'passed by the server), the semi-supervised advantage disappears entirely. '
     'The model degrades to an unsupervised graph autoencoder trained on a proxy — '
     'a much weaker signal source.',
     'fatal'),
]

for title, body, severity in issues:
    sev_color = colors.HexColor('#8b0000') if severity == 'fatal' else colors.HexColor('#8b4500')
    sev_text = 'FATAL' if severity == 'fatal' else 'HIGH'
    s = ParagraphStyle(f'sev_{title}', parent=base['Normal'], fontSize=9, leading=13,
                       spaceAfter=2, textColor=sev_color, fontName='Helvetica-Bold')
    story.append(Paragraph(f'{title}  [{sev_text}]', s))
    story.append(p(body))
    story.append(sp(8))

# ── Section 8: Comparison with Other Submissions ──────────────────────────────
story += [PageBreak(), h1('8  Comparison with Other Submissions'), sp(4)]

story.append(p(
    'To understand why the GCN underperforms, it helps to contrast it with the '
    'approaches that work better on real data.'
))
story.append(sp(4))

compare_data = [
    ['Aspect', 'submission_2 (mm_convolution)', 'submission_4 (spectral)', 'submission_5 (GCN)'],
    ['Features returned', '4 MM features + flag', '16 eigenvectors + flag + 6 MM features', '1 scalar + constant'],
    ['Training required?', 'No', 'No (linear algebra)', 'Yes — 20k SGD epochs on proxy'],
    ['Labels needed?', 'No', 'No', 'Yes (falls back to proxy)'],
    ['Graph smoothing?', 'No', 'Implicit in Laplacian', 'Explicit — 2 layer A_hat × X'],
    ['Collinearity risk?', 'Low', 'Low (orthogonal eigenvectors)', 'High — input = CIDER features'],
    ['Coverage of labeled phones', 'All MM users (~33%)', 'All CDR phones (~31%)', 'All CDR phones but ~69% score 0'],
    ['Interpretability', 'High', 'Medium', 'Low (black-box scalar)'],
    ['Main failure mode', 'Misses non-MM users', 'Eigenvector sign ambiguity', 'Proxy target + info collapse'],
]

tc = Table(compare_data, colWidths=[1.2*inch, 1.6*inch, 1.7*inch, 1.7*inch])
tc.setStyle(table_style(len(compare_data)))
story += [tc, sp(10)]

story.append(p(
    'The spectral featurizer (submission_4) returns 16 orthogonal eigenvectors — '
    'these are by construction uncorrelated, so no collinearity issue. The '
    'mm_convolution featurizer (submission_2) returns simple, interpretable signals '
    'with no training required. The GCN requires training on a proxy, collapses '
    'to a scalar, and introduces collinearity — the worst of all three worlds.'
))

# ── Section 9: Path Forward ────────────────────────────────────────────────────
story += [PageBreak(), h1('9  Path Forward — What Would Actually Work'), sp(4)]

story.append(p(
    'The following analysis identifies, in order of expected impact, the changes '
    'most likely to improve real-data performance.'
))
story.append(sp(4))

recommendations = [
    ['Priority', 'Change', 'Expected Impact', 'Rationale'],
    ['1 — CRITICAL',
     'Return H1 (5-D hidden layer) instead of gcn_pred scalar',
     'Moderate to high',
     'Gives downstream model 5 complementary graph features. Even with proxy training, '
     'the 5-D representation captures more structure than the scalar projection. '
     'Avoids collinearity: H1 columns are not the same as raw input features.'],
    ['2 — CRITICAL',
     'Remove GCN entirely; return the 10 input features directly',
     'High',
     'Returning log_n_antennas, entropy_of_antennas, etc. directly avoids: '
     '(a) graph smoothing degradation, (b) proxy target approximation, '
     '(c) training instability, (d) single-scalar collapse. '
     'These 10 features individually have r=0.27–0.63 with consumption.'],
    ['3 — HIGH',
     'Add log_in_degree and log_out_degree as structural features',
     'High',
     'Degree features capture social centrality without any training. '
     'In_degree is available for ~77% of phones (recipients in CDR). '
     'Degree is known to correlate with wealth in mobile networks.'],
    ['4 — MEDIUM',
     'Return eigenvectors (spectral) instead of GCN embeddings',
     'Medium',
     'Spectral features are orthogonal, require no training, no labels, '
     'and no proxy. Submission_4 achieved +spectral signal in merged mode. '
     'This is the correct unsupervised graph representation approach.'],
    ['5 — LOW',
     'If keeping GCN: use Adam optimizer',
     'Low',
     'Adam would converge 10–100× faster, extracting more signal from proxy '
     'labels within 20k epochs. But this does not address the root cause '
     '(proxy vs. real labels) or the scalar collapse problem.'],
]

tr = Table(recommendations, colWidths=[0.7*inch, 1.5*inch, 0.9*inch, 3.1*inch])
tr.setStyle(table_style(len(recommendations)))
story += [tr, sp(10)]

story.append(h2('9.1  Best Achievable Approach Without Server Labels'))
story.append(p(
    'Given that the server never passes consumption labels, the optimal approach is '
    'to treat this as a <b>pure feature engineering problem</b> — not a supervised '
    'graph learning problem. The GCN semi-supervised approach only works when '
    'labels are available at featurize-time, which they are not.'
))
story.append(p(
    'The highest-leverage features for real Togo data are:'
))

best_feats = [
    ['Feature', '|r| with consumption', 'Source', 'Why effective'],
    ['number_of_antennas (log)', '0.656', 'CDR', 'Mobility range = strongest wealth proxy'],
    ['mobiledata_num_days (log)', '0.643', 'mobile_data', 'Most independent signal in top-20'],
    ['n_contacts_call (log)', '0.639', 'CDR calls', 'Social network size'],
    ['entropy_of_contacts_call', '0.620', 'CDR calls', 'Social diversity'],
    ['entropy_of_antennas', '0.610', 'CDR', 'Movement regularity'],
    ['active_day_fraction', '0.524', 'CDR', 'Behavioral engagement'],
    ['log_total_duration', '0.490', 'CDR calls', 'Activity volume'],
    ['has_intl_calls', '0.375', 'CDR', 'Binary wealth proxy'],
    ['has_mobile_money', '0.274', 'MM', 'Critical presence flag'],
    ['mm_log_total', '0.265', 'MM', 'Total transaction value'],
    ['log_in_degree', '~0.30', 'CDR', 'Social centrality (uncaptured by CIDER)'],
    ['reciprocity_ratio', 'unknown', 'CDR', 'Call-back fraction — novel graph feature'],
]

tf = Table(best_feats, colWidths=[1.4*inch, 0.75*inch, 0.75*inch, 3.25*inch])
tf.setStyle(table_style(len(best_feats)))
story += [tf, sp(6)]

# ── Section 10: Synthesis ─────────────────────────────────────────────────────
story += [h1('10  Synthesis — Why R² = 0.089'), sp(4)]

story.append(p(
    'The R² = 0.089 can be decomposed into the contribution of each root cause:'
))
story.append(sp(4))

synth_data = [
    ['Root Cause', 'Estimated R² Impact', 'Evidence'],
    ['Proxy training instead of real labels\n(labels not passed by server)',
     '−0.28 (largest factor)',
     'Synthetic R²=0.37 with real labels vs. 0.089 on real data with proxy'],
    ['Single scalar collapse (H1→scalar)',
     '−0.05 to −0.10',
     'Information loss: 5 features → 1; spectral (16 features) performs better'],
    ['Graph smoothing diluting input signals',
     '−0.05 to −0.08',
     'Individual feature r≈0.60 → smoothed r≈0.30 via 2-hop neighbor mixing'],
    ['69% of labeled phones not in CDR',
     '−0.05 to −0.07',
     'Zero-features for 1,382/2,000 phones suppresses any signal from 69% of eval set'],
    ['gcn_in_graph constant feature',
     '~0 (noise)',
     'Binary constant adds nothing; may introduce noise in some models'],
    ['SGD convergence issues',
     '−0.02 to −0.05',
     'Even with proxy, model may not fully converge in 20k epochs on large real graph'],
    ['Net observed R²', '0.089', 'Real server evaluation result'],
]

ts = Table(synth_data, colWidths=[2.0*inch, 1.2*inch, 3.0*inch])
ts.setStyle(table_style(len(synth_data)))
story += [ts, sp(10)]

story.append(p(
    'The GCN R²=0.089 represents a slight lift over a naive intercept-only model '
    '(R²=0) because the proxy signal (mobile data days) has some correlation with '
    'consumption after graph smoothing, even if attenuated. The RF model best '
    'exploits this residual signal because it is robust to the feature noise.'
))
story.append(sp(6))
story.append(p(
    '<b>Bottom line:</b> The GCN was designed assuming real consumption labels would '
    'be available at inference time. They are not. Every other design choice — '
    'graph smoothing, single-scalar output, semi-supervised training — made sense '
    'under that assumption but actively hurts performance under the actual server '
    'constraints. The fundamental insight is that this task requires '
    '<b>feature engineering</b>, not supervised graph learning — and the best '
    'next submission should return the input features directly, without any GCN.',
    BODYJUST
))

# ── Build ──────────────────────────────────────────────────────────────────────
doc = SimpleDocTemplate(
    OUTPUT,
    pagesize=letter,
    rightMargin=0.75*inch, leftMargin=0.75*inch,
    topMargin=0.75*inch,   bottomMargin=0.75*inch,
)
doc.build(story)
print(f"PDF written to: {OUTPUT}")
