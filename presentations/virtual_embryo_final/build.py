"""Deck final: as três submissões E12.5 da Task 1 (1ª E080, 2ª E110 γ2, extra E094 pela conta do orientador).

Não treina, não pontua e não lê .h5ad: a composição vem de data/composicao.csv (gerado por compose.py);
notas do LB e diagnósticos são copiados de docs/EXPERIMENTS.md (E080, E086, E110–E112, E121, E122, E127, E128).
Segue o padrão visual de presentations/virtual_embryo_E60 (CSS base e navegação copiados do E32).
Paleta: verde/vermelho para bom/ruim; azul só para células.
"""
from pathlib import Path
import csv, hashlib, json, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
(OUT/'assets').mkdir(exist_ok=True); (OUT/'data').mkdir(exist_ok=True)
sources = {}
def track(path):
    p = ROOT/path; sources[path] = hashlib.sha256(p.read_bytes()).hexdigest(); return p
def csvout(name, rows):
    with (OUT/'data'/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def br(v, n=2): return f'{v:.{n}f}'.replace('.', ',')

green, red, ink, grey, soft = '#218477', '#b23a3a', '#243444', '#8a99a6', '#c3ced6'
cell, cell_light = '#215b86', '#9db8d0'  # azul = células
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 14, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.labelcolor': ink, 'text.color': ink,
                     'xtick.color': ink, 'ytick.color': ink, 'axes.edgecolor': '#bec9d2',
                     'svg.fonttype': 'none', 'svg.hashsalt': 've-final'})
def figure(name, fig):
    path = OUT/'assets'/f'{name}.svg'
    fig.savefig(path, bbox_inches='tight', facecolor='white'); plt.close(fig)
    text = path.read_text(); return text[text.index('<svg'):]

track('docs/EXPERIMENTS.md'); track('docs/STATUS.md')
comp = {r['populacao']: r for r in csv.DictReader((OUT/'data'/'composicao.csv').open())}
sources['presentations/virtual_embryo_final/data/composicao.csv'] = hashlib.sha256((OUT/'data'/'composicao.csv').read_bytes()).hexdigest()

# ---------------------------------------------------------------- dados (docs/EXPERIMENTS.md)
SUBS = ['1ª', '2ª', 'extra']
SUBCOL = {'1ª': grey, '2ª': red, 'extra': green}
COMPN = ['DE', 'direção', 'MMD', 'variograma']
lb = {'1ª': (68.93, 65.8, 73.5, 68.0, 68.5),       # E080
      '2ª': (65.09, 61.9, 71.2, 69.1, 55.4),       # E110 γ2 (E112)
      'extra': (70.66, 64.9, 74.2, 74.7, 67.3)}    # E094 (E127)
csvout('leaderboard.csv', [{'submissao': k, 'total': v[0], **dict(zip(COMPN, v[1:]))} for k, v in lb.items()])
COMP_KEYS = [('E8.5 real', 'E8.5'), ('E9.5 real', 'E9.5'), ('E10.5 real', 'E10.5'),
             ('1a submissao (E080)', '1ª'), ('2a submissao (E110 g2)', '2ª'), ('extra (E094)', 'extra')]
CLS = [('cardiac', 'coração', cell), ('blood', 'sangue', red), ('surrounding', 'tecido ao redor', grey), ('ambiguous', 'ambíguos', soft)]
share = {lab: [float(comp[k][c]) for c, _, _ in CLS] for k, lab in COMP_KEYS}
# sangue "pintado": % de células com globina ≥5% das contagens (E086, E121) vs % classificadas como sangue (composicao.csv)
globin = {'E10.5': 15.3, '1ª': 35.6, '2ª': 15.5, 'extra': 17.3}
dirty = {'E10.5': 0.2, '1ª': 32.0, '2ª': 0.9, 'extra': 12.1}  # fora do sangue com globina ≥5% (E111, E121)
proxy = {'1ª': 55.14, '2ª': 61.63, 'extra': 58.48}  # ensaio 2 passos E8.5→E10.5 (E081/E109, E110/E112, E085)
proxy1 = {'1ª': 58.62, '2ª': 69.53, 'extra': 61.69}  # ensaio 1 passo E9.5→E10.5 (E109/E122; extra = E130)

# ---------------------------------------------------------------- figuras
# s1: totais
fig, ax = plt.subplots(figsize=(11.4, 4.3))
bars = [('piso\n(copiar E10.5)', 50.0, soft, grey)] + [(f'{s} submissão' if s != 'extra' else 'extra', lb[s][0], SUBCOL[s], SUBCOL[s] if s != '1ª' else ink) for s in SUBS]
for i, (lab, v, col, tcol) in enumerate(bars):
    ax.barh(3 - i, v, color=col, height=0.64)
    ax.text(v + 0.6, 3 - i, br(v), va='center', fontsize=21, fontweight='bold', color=tcol)
ax.set_yticks([3, 2, 1, 0], [b[0] for b in bars], fontsize=16)
ax.set_xlim(0, 80); ax.set_xticks([0, 25, 50, 75]); ax.set_xlabel('nota no leaderboard (E12.5)')
ax.axvline(50, color=grey, lw=1.2, ls=':')
ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
fig_totais = figure('totais', fig)

# s6: composição empilhada
def stacked(name, keys, figsize, labels=None):
    fig, ax = plt.subplots(figsize=figsize)
    ys = np.arange(len(keys))[::-1]
    for y, k in zip(ys, keys):
        left = 0
        for j, (_, lab, col) in enumerate(CLS):
            v = share[k][j]; ax.barh(y, v, left=left, color=col, height=0.66, edgecolor='white', linewidth=1.5)
            if v >= 4.5:
                ax.text(left + v/2, y, f'{v:.0f}', ha='center', va='center', fontsize=14, fontweight='bold',
                        color='white' if j < 3 else ink)
            left += v
    ax.set_yticks(ys, labels or keys, fontsize=15); ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel('% das células'); ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
    ax.axhline(2.5, color=ink, lw=1.2, ls=':')
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in CLS], [l for _, l, _ in CLS], frameon=False,
              ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=14)
    return figure(name, fig)
fig_comp = stacked('composicao', [k for _, k in COMP_KEYS], (11.4, 3.15),
                   ['E8.5 real', 'E9.5 real', 'E10.5 real', '1ª (E12.5)', '2ª (E12.5)', 'extra (E12.5)'])

# s7: tendência do tecido ao redor
fig, ax = plt.subplots(figsize=(7.2, 3.9))
days = [8.5, 9.5, 10.5]; sur = [share[k][2] for k in ['E8.5', 'E9.5', 'E10.5']]
a, b = np.polyfit(days, sur, 1); xs = np.array([10.5, 12.5])
ax.plot(days, sur, color=ink, lw=3, marker='o', ms=10, zorder=3)
ax.plot(xs, a*xs + b, color=ink, lw=2, ls='--', zorder=2)
for d, v in zip(days, sur): ax.annotate(f'{v:.0f}%', (d, v), textcoords='offset points', xytext=(0, 11), ha='center', fontsize=15, fontweight='bold')
for s, (dy, va) in [('1ª', (0, 'center')), ('2ª', (-2.2, 'top')), ('extra', (2.2, 'bottom'))]:
    v = share[s][2]; ax.scatter(12.5, v, s=130, color=SUBCOL[s], zorder=4, edgecolor='white', linewidth=1.5)
    ax.text(12.68, v + dy*0.3, f'{s} {v:.0f}%', ha='left', va=va, fontsize=14, fontweight='bold', color=SUBCOL[s] if s != '1ª' else ink)
ax.text(11.45, a*11.45 + b + 2.5, 'reta', fontsize=13, color=ink, ha='left')
ax.set_xticks([8.5, 9.5, 10.5, 11.5, 12.5], ['E8.5', 'E9.5', 'E10.5', 'E11.5', 'E12.5'])
ax.set_ylim(0, 45); ax.set_ylabel('% de tecido ao redor')
ax.axvspan(11.0, 13.6, color='#eaf4f2', zorder=0); ax.set_xlim(8.2, 13.6)
fig_trend = figure('tendencia_ao_redor', fig)

# s4: sangue de verdade vs "pintado"
fig, ax = plt.subplots(figsize=(7.0, 3.7))
keys = ['E10.5', '1ª', '2ª', 'extra']; x = np.arange(4)
real_blood = [share[k][1] for k in keys]
ax.bar(x - 0.2, [globin[k] for k in keys], width=0.38, color=red, label='têm hemoglobina ≥ 5%')
ax.bar(x + 0.2, real_blood, width=0.38, color=cell, label='são sangue (classificador)')
for i, k in enumerate(keys):
    ax.text(i - 0.2, globin[k] + 0.8, f'{globin[k]:.0f}', ha='center', fontsize=15, fontweight='bold', color=red)
    ax.text(i + 0.2, real_blood[i] + 0.8, f'{real_blood[i]:.0f}', ha='center', fontsize=15, fontweight='bold', color=cell)
ax.set_xticks(x, ['E10.5 real', '1ª', '2ª', 'extra'], fontsize=15); ax.set_ylabel('% das células'); ax.set_ylim(0, 42)
ax.legend(frameon=False, fontsize=13, loc='upper right')
fig_blood = figure('sangue', fig)

# s8: componentes
fig, ax = plt.subplots(figsize=(7.6, 3.7))
x = np.arange(4); w = 0.26
for j, s in enumerate(SUBS):
    vals = lb[s][1:]
    ax.bar(x + (j - 1)*w, vals, width=w*0.92, color=SUBCOL[s], label=s)
ax.set_xticks(x, COMPN, fontsize=15); ax.set_ylim(50, 78); ax.set_ylabel('nota do componente')
for i, comp_i in enumerate(range(1, 5)):
    if i == 2: ax.annotate('+6,7', (i + w, lb['extra'][3]), textcoords='offset points', xytext=(0, 6), ha='center', color=green, fontweight='bold', fontsize=15)
    if i == 3: ax.annotate('−13,1', (i, lb['2ª'][4] + 0.3), xytext=(i, 72.5), ha='center', color=red, fontweight='bold', fontsize=15, arrowprops=dict(arrowstyle='->', color=red, lw=1.8))
ax.legend(frameon=False, fontsize=14, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0))
fig_compo = figure('componentes', fig)

# s9: ensaio local (1 e 2 passos) vs LB
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for s_ in SUBS:
    ys = [proxy1[s_], proxy[s_], lb[s_][0]]; tc = SUBCOL[s_] if s_ != '1ª' else ink
    xs_ = [i for i, v in enumerate(ys) if v is not None]; vs_ = [v for v in ys if v is not None]
    ax.plot(xs_, vs_, color=SUBCOL[s_], lw=3.5, marker='o', ms=11)
    for xi, v in zip(xs_, vs_):
        if xi == 1 and s_ == '2ª': ax.text(0.94, v - 0.7, br(v, 1), ha='right', va='top', fontsize=14, fontweight='bold', color=tc)
        elif xi == 1 and s_ == 'extra': ax.text(1.0, v - 0.8, br(v, 1), ha='center', va='top', fontsize=14, fontweight='bold', color=tc)
        else: ax.text(xi + 0.1, v, br(v, 1), ha='left', va='center', fontsize=14, fontweight='bold', color=tc)
    ax.text(2.48, lb[s_][0], s_, ha='left', va='center', fontsize=15, fontweight='bold', color=tc)
ax.set_xlim(-0.3, 2.85); ax.set_xticks([0, 1, 2], ['teste\n1 passo', 'teste\n2 passos', 'leaderboard\nE12.5'], fontsize=14)
ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_ylim(53, 72)
fig_slope = figure('ensaio_vs_lb', fig)

csvout('sangue.csv', [{'populacao': k, 'globina_ge5_pct': globin[k], 'classificado_sangue_pct': round(share[k][1], 2),
                       'fora_do_sangue_globina_ge5_pct': dirty[k]} for k in keys])
csvout('ensaio_vs_lb.csv', [{'submissao': s, 'ensaio_1_passo': proxy1[s] if proxy1[s] is not None else '', 'ensaio_2_passos': proxy[s], 'lb': lb[s][0]} for s in SUBS])

# ---------------------------------------------------------------- diagramas SVG
MARK = [0]
def arrowdefs(*colors):
    MARK[0] += 1
    return '<defs>' + ''.join(f'<marker id="ah{MARK[0]}{c[1:]}" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="18" markerHeight="18" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for c in colors) + '</defs>'
def arrow(x1, y1, x2, y2, c, w=3, dash=''):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"{d} marker-end="url(#ah{MARK[0]}{c[1:]})"/>'
def text(x, y, s, size=18, c=ink, anchor='middle', weight='normal'):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{weight}" font-family="Arial, Helvetica, sans-serif">{s}</text>'

# s2: desenho do experimento (treino, previsão, teste interno)
XS = {'E8.5': 330, 'E9.5': 530, 'E10.5': 730, 'E11.5': 930, 'E12.5': 1110}
def node(day, y, kind):
    x = XS[day]
    if kind == 'real': return f'<circle cx="{x}" cy="{y}" r="17" fill="{cell}"/>'
    return f'<circle cx="{x}" cy="{y}" r="15" fill="white" stroke="{green}" stroke-width="4"/>'
def link(d1, d2, y, c, dash=''):
    return arrow(XS[d1] + 22, y, XS[d2] - 24, y, c, 3.5, dash)
def lane(y, title, sub, tint):
    return (f'<rect x="0" y="{y - 38}" width="1168" height="76" rx="10" fill="{tint}"/>'
            + text(18, y - 3, title, 21, ink, 'start', 'bold') + text(18, y + 21, sub, 15, '#526474', 'start'))
svg_exp = f'<svg viewBox="0 0 1168 520" xmlns="http://www.w3.org/2000/svg">{arrowdefs(cell, green, red)}'
for d, x in XS.items():
    svg_exp += text(x, 24, d, 21, ink, weight='bold')
svg_exp += f'<line x1="0" y1="290" x2="1168" y2="290" stroke="{soft}" stroke-width="2" stroke-dasharray="6 6"/>'
svg_exp += text(0, 318, 'TESTE INTERNO (a nota local)', 15, '#526474', 'start', 'bold')
# treino
y = 82; svg_exp += lane(y, 'Treino', 'pares de dias reais', '#f0f4f7')
svg_exp += link('E8.5', 'E9.5', y, cell) + link('E9.5', 'E10.5', y, cell)
svg_exp += node('E8.5', y, 'real') + node('E9.5', y, 'real') + node('E10.5', y, 'real')
svg_exp += text(430, y - 14, 'passo', 15, cell) + text(630, y - 14, 'passo', 15, cell)
# previsão E12.5
y = 190; svg_exp += lane(y, 'Previsão E12.5', 'o que foi submetido', '#eaf4f2')
svg_exp += link('E10.5', 'E11.5', y, green) + link('E11.5', 'E12.5', y, green)
svg_exp += node('E10.5', y, 'real') + node('E11.5', y, 'pred') + node('E12.5', y, 'pred')
svg_exp += text(830, y - 14, 'passo 1', 15, green, weight='bold') + text(1020, y - 14, 'passo 2', 15, green, weight='bold')
# teste 1 passo e 2 passos
def compare(y):
    x = XS['E10.5']
    return (f'<circle cx="{x}" cy="{y + 38}" r="11" fill="{cell}"/>' + f'<line x1="{x}" y1="{y + 17}" x2="{x}" y2="{y + 27}" stroke="{red}" stroke-width="3"/>'
            + text(x + 22, y + 44, 'compara com o E10.5 real', 15, red, 'start', 'bold'))
y = 370; svg_exp += lane(y, '1 passo', 'treino só com E8.5 → E9.5', '#f7f9fa')
svg_exp += link('E9.5', 'E10.5', y, green) + node('E9.5', y, 'real') + node('E10.5', y, 'pred')
svg_exp += f'<rect x="{XS["E11.5"] - 70}" y="{y - 22}" width="290" height="44" rx="8" fill="white" stroke="{soft}"/>' + text(XS['E11.5'] + 75, y + 7, 'nota no E10.5 real', 17, red, weight='bold')
svg_exp += arrow(XS['E10.5'] + 24, y, XS['E11.5'] - 74, y, red, 2.5, '5 5')
y = 470; svg_exp += lane(y, '2 passos', 'mesmo treino; imita o E12.5', '#f7f9fa')
svg_exp += link('E8.5', 'E9.5', y, green) + link('E9.5', 'E10.5', y, green)
svg_exp += node('E8.5', y, 'real') + node('E9.5', y, 'pred') + node('E10.5', y, 'pred')
svg_exp += f'<rect x="{XS["E11.5"] - 70}" y="{y - 22}" width="290" height="44" rx="8" fill="white" stroke="{soft}"/>' + text(XS['E11.5'] + 75, y + 7, 'nota no E10.5 real', 17, red, weight='bold')
svg_exp += arrow(XS['E10.5'] + 24, y, XS['E11.5'] - 74, y, red, 2.5, '5 5')
svg_exp += '</svg>'
legend = (f'<div class="legend"><span><svg viewBox="0 0 20 20" width="20" height="20"><circle cx="10" cy="10" r="8" fill="{cell}"/></svg> dia real</span>'
          f'<span><svg viewBox="0 0 20 20" width="20" height="20"><circle cx="10" cy="10" r="7" fill="white" stroke="{green}" stroke-width="3"/></svg> dia previsto</span></div>')

# s3: estratégia em desenho (codificador → K-means → Transformer → decodificador)
rng3 = np.random.default_rng(7)
CL = ['#215b86', '#5b8db8', '#2f6f9e', '#9db8d0', '#173f5f']
cent = np.array([[0.22, 0.30], [0.70, 0.25], [0.45, 0.72], [0.82, 0.70], [0.15, 0.78]])
sizes = [26, 20, 18, 12, 9]
pts = [(k, c + rng3.normal(0, 0.065, (n, 2))) for k, (c, n) in enumerate(zip(cent, sizes))]
def scatter(x0, y0, w, h, colored, r=4.2):
    out = ''
    for k, P in pts:
        col = CL[k] if colored else cell_light
        out += ''.join(f'<circle cx="{x0 + w*px:.1f}" cy="{y0 + h*(1 - py):.1f}" r="{r}" fill="{col}" opacity="0.85"/>' for px, py in np.clip(P, 0.03, 0.97))
    return out
def diamond(x, y, r, c, fill=None):
    return f'<path d="M{x:.1f},{y - r:.1f} L{x + r:.1f},{y:.1f} L{x:.1f},{y + r:.1f} L{x - r:.1f},{y:.1f} z" fill="{fill or c}" stroke="{c}" stroke-width="2.5"/>'
def trap(x, y, w, h1, h2, c):  # trapézio: altura h1 à esquerda, h2 à direita
    return f'<path d="M{x},{y - h1/2} L{x + w},{y - h2/2} L{x + w},{y + h2/2} L{x},{y + h1/2} z" fill="{c}" fill-opacity="0.18" stroke="{c}" stroke-width="2.5"/>'
def panel(x, y, w, h):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#f7f9fa" stroke="#d8e1e7"/>'
svg_strat = f'<svg viewBox="0 0 1168 470" xmlns="http://www.w3.org/2000/svg">{arrowdefs(ink, green)}'
# linha 1 ----------------------------------------------------------
Y1 = 105
# matriz de expressão
svg_strat += panel(10, 20, 190, 170)
for i in range(9):
    for j in range(7):
        v = rng3.random()
        svg_strat += f'<rect x="{30 + j*21}" y="{36 + i*14}" width="18" height="11" fill="{cell}" opacity="{0.08 + 0.8*v**3:.2f}"/>'
svg_strat += text(105, 225, 'E10.5 real', 19, ink, weight='bold') + text(105, 247, 'células × 32.285 genes', 15, '#526474')
# codificador
svg_strat += trap(240, Y1, 80, 120, 40, green) + text(280, 225, 'codificador', 19, ink, weight='bold') + text(280, 247, 'autoencoder', 15, '#526474')
svg_strat += arrow(206, Y1, 234, Y1, ink, 2.5) + arrow(326, Y1, 356, Y1, ink, 2.5)
# espaço latente
svg_strat += panel(362, 20, 250, 170) + scatter(372, 28, 230, 154, False)
svg_strat += text(487, 225, 'cada célula = 48 números', 19, ink, weight='bold') + text(487, 247, '(desenho em 2D)', 15, '#526474')
# K-means
svg_strat += arrow(620, Y1, 700, Y1, ink, 2.5) + text(660, Y1 - 12, 'K-means', 17, ink, weight='bold')
svg_strat += panel(708, 20, 250, 170) + scatter(718, 28, 230, 154, True)
for k, c in enumerate(cent):
    svg_strat += diamond(718 + 230*c[0], 28 + 154*(1 - c[1]), 9, ink, 'white')
svg_strat += text(833, 225, '32 grupos', 19, ink, weight='bold') + text(833, 247, 'cada um: centro ◇ + fração', 15, '#526474')
# fichas (tokens)
svg_strat += arrow(966, Y1, 1000, Y1, ink, 2.5)
tot = sum(sizes)
for k, n in enumerate(sizes):
    y = 30 + k*32
    svg_strat += f'<rect x="1008" y="{y}" width="150" height="26" rx="5" fill="white" stroke="#d8e1e7"/>'
    svg_strat += diamond(1024, y + 13, 7, CL[k]) + f'<rect x="1040" y="{y + 8}" width="{100*n/tot*2.4:.0f}" height="10" rx="3" fill="{CL[k]}"/>'
svg_strat += text(1083, 225, 'fichas', 19, ink, weight='bold') + text(1083, 247, '1 ficha por grupo', 15, '#526474')
# ligação para a linha 2
svg_strat += f'<path d="M1083,258 L1083,275 L120,275 L120,292" fill="none" stroke="{ink}" stroke-width="2.5" marker-end="url(#ah{MARK[0]}{ink[1:]})"/>'
# linha 2 ----------------------------------------------------------
Y2 = 370
svg_strat += f'<rect x="10" y="300" width="330" height="140" rx="12" fill="#eaf4f2" stroke="#c6dcda"/>'
for k in range(5):
    for kk in range(5):
        if k != kk:
            svg_strat += f'<line x1="70" y1="{318 + k*25}" x2="280" y2="{318 + kk*25}" stroke="{green}" stroke-width="1.3" opacity="0.35"/>'
for k in range(5):
    svg_strat += diamond(60, 318 + k*25, 8, CL[k]) + diamond(290, 318 + k*25, 8, CL[k])
svg_strat += text(175, 466, 'Transformer (atenção entre grupos)', 17, ink, weight='bold')
svg_strat += arrow(346, Y2, 380, Y2, ink, 2.5)
# grupos se movem
svg_strat += panel(386, 300, 300, 140)
moves = [((430, 400), (470, 380), 16, 13), ((520, 340), (570, 330), 13, 18), ((610, 405), (640, 365), 11, 15),
         ((470, 335), (450, 360), 8, 6), ((560, 415), (520, 420), 7, 10)]
for k, ((x0, y0), (x1, y1), r0, r1) in enumerate(moves):
    svg_strat += f'<circle cx="{x0}" cy="{y0}" r="{r0}" fill="none" stroke="{grey}" stroke-width="1.8" stroke-dasharray="4 3"/>'
    svg_strat += f'<circle cx="{x1}" cy="{y1}" r="{r1}" fill="{CL[k]}" opacity="0.85"/>'
    L = np.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0)/L, (y1 - y0)/L
    svg_strat += arrow(x0, y0, x1 - ux*(r1 + 3), y1 - uy*(r1 + 3), green, 2.5)
svg_strat += f'<circle cx="402" cy="316" r="5" fill="none" stroke="{grey}" stroke-width="1.5" stroke-dasharray="3 2"/>' + text(412, 321, 'antes', 13, '#526474', 'start')
svg_strat += f'<circle cx="462" cy="316" r="5" fill="{cell}"/>' + text(472, 321, 'depois (tamanho = fração)', 13, '#526474', 'start')
svg_strat += text(536, 466, 'novo centro e nova fração', 17, ink, weight='bold')
# decodificador
svg_strat += arrow(692, Y2, 722, Y2, ink, 2.5) + trap(728, Y2, 80, 40, 120, green) + arrow(814, Y2, 844, Y2, ink, 2.5)
svg_strat += text(768, 466, 'decodificador', 17, ink, weight='bold')
# repete e filtra
svg_strat += f'<rect x="850" y="300" width="308" height="140" rx="12" fill="#f7ecec" stroke="#e2c3c3"/>'
svg_strat += text(1004, 345, '× 2 passos', 26, ink, weight='bold') + text(1004, 372, 'E10.5 → E11.5 → E12.5', 16, '#526474')
svg_strat += text(1004, 410, 'filtros → 1.500 células', 19, red, weight='bold')
svg_strat += '</svg>'

# ---------------------------------------------------------------- slides
TOTAL = 10; slides = []; G = '<i class="g">γ</i>'
def slide(sec, title, body):
    n = len(slides) + 1
    slides.append(f'<section class="slide" id="s{n}"><header><span>{sec.replace("γ", G)}</span><b>VIRTUAL EMBRYO</b></header>'
                  f'<h2>{title}</h2><div class="content">{body}</div><footer><span></span><b>{n:02d} / {TOTAL}</b></footer></section>')

slide('00 / Visão geral', 'Task 1 · E12.5: as três submissões',
      f'<div class="plot cover1">{fig_totais}</div>')

slide('01 / Desenho', 'Como o modelo foi treinado, usado e testado',
      f'<div class="plot exp">{svg_exp}</div>{legend}')

slide('02 / Estratégia geral', 'Um modelo, aplicado duas vezes, e filtros no final',
      f'<div class="plot strat">{svg_strat}</div>'
      '<p class="caption strat-cap">As três submissões usam o <b>mesmo modelo treinado</b>; só mudam o tamanho do passo (γ) e os filtros.</p>')

slide('03 / O problema do rollout', 'Hemoglobina vaza para células que não são sangue',
      f'<div class="two blood"><div class="plot">{fig_blood}</div><div>'
      '<table class="mini hb"><tr><th>não são sangue, mas com<br>hemoglobina ≥ 5%</th><th>%</th><th>nota</th></tr>'
      f'<tr><td>E10.5 real</td><td>{br(dirty["E10.5"], 1)}</td><td class="na">—</td></tr>'
      f'<tr><td>1ª</td><td class="bad">{br(dirty["1ª"], 0)}</td><td>{br(lb["1ª"][0])}</td></tr>'
      f'<tr class="hl2"><td>2ª</td><td class="good">{br(dirty["2ª"], 1)}</td><td class="bad">{br(lb["2ª"][0])}</td></tr>'
      f'<tr><td>extra</td><td>{br(dirty["extra"], 0)}</td><td class="good">{br(lb["extra"][0])}</td></tr></table>'
      '<div class="callout hbc">A 2ª é a mais parecida com o E10.5 real aqui, mas teve a <b class="orange">pior nota</b>.</div></div></div>')

def tick(v, cls=''): return f'<td class="{cls}">{v}</td>'
rows = [
    ('Tamanho do passo γ', ['1 (frações 1,5)', '2', '1,5'], ['', 'bad', '']),
    ('Freio da hemoglobina fora do sangue', ['—', 'forte', 'médio'], ['na', '', '']),
    ('Retirar tecido ao redor', ['—', '✓', '✓'], ['na', 'good', 'good']),
    ('Forçar 15% de sangue', ['—', '✓', '—'], ['na', '', 'na']),
    ('Zerar valores pequenos (&lt; 0,3)', ['—', '✓', '✓'], ['na', 'good', 'good']),
    ('Outros ajustes no passo 2', ['—', '✓', '—'], ['na', '', 'na']),
]
body = ''.join(f'<tr><td><b>{name}</b></td>' + ''.join(tick(v, c) for v, c in zip(vals, cls)) + '</tr>' for name, vals, cls in rows)
body += '<tr class="lbrow"><td><b>Nota no leaderboard</b></td>' + ''.join(f'<td class="{c}">{br(lb[s][0])}</td>' for s, c in zip(SUBS, ['', 'bad', 'good'])) + '</tr>'
slide('04 / O que mudou', 'Mesmo modelo, filtros diferentes',
      '<table class="filt"><tr><th></th><th>1ª</th><th>2ª</th><th>extra</th></tr>' + body + '</table>'
      '<p class="caption">Ajustes do passo 2 na 2ª: respeitar a composição prevista pelo modelo e partir da própria célula sorteada. A extra é a receita 1,5 + freio médio, com a retirada de tecido ao redor (que antes era uma candidata para a 2ª).</p>')

slide('05 / Composição celular', 'Proporção dos 4 grupos de células',
      f'<div class="plot">{fig_comp}</div>'
      '<p class="caption"><b>coração</b>: músculo, endocárdio, epicárdio, válvulas · <b>ao redor</b>: intestino, fígado, pele, tubo neural, faringe · '
      '<b>ambíguos</b>: tipos de fronteira (2º campo cardíaco, pericárdio, crista neural, endotélio).<br>'
      'Reais: rótulo oficial. Previstos: classificador kNN treinado nos rótulos oficiais (acerta 94% dos 4 grupos).<br>'
      '<b>Protocolo oficial: no E12.5 a maior parte do tecido ao redor foi retirada na coleta.</b></p>')

slide('06 / Notas', 'A extra ganha no MMD; a 2ª perde no variograma',
      f'<div class="two compo"><div class="plot">{fig_compo}</div><div class="cards">'
      f'<article class="tint"><h3 class="teal">Extra: +1,73 acima da 1ª</h3><p>O ganho veio do <b>MMD</b> (+6,7). O MMD compara o conjunto de células previsto com o real, então sente a mistura de tipos celulares. A extra retirou o tecido ao redor.</p></article>'
      f'<article><h3 class="orange">2ª: −3,84 abaixo da 1ª</h3><p>A perda veio do <b>variograma</b> (−13,1). Na prática ele mede, gene a gene, em quantas células o gene aparece ligado. A 2ª errou nisso.</p></article></div></div>')

slide('07 / Escolha', 'O nosso teste interno ordenou ao contrário',
      f'<div class="two slope"><div class="plot">{fig_slope}</div><div class="cards">'
      '<article><h3>Nos dois testes, a 2ª ficava em 1º</h3><p>Prever o E10.5 a partir do E9.5 (1 passo) e a partir do E8.5 (2 passos). No E12.5, a 2ª ficou em último.</p></article>'
      '<article class="tint"><h3>Hipótese: overfitting no teste</h3><p>Escolhemos o γ, os 15% de sangue e o corte pela nota no E10.5. A receita se ajustou ao E10.5 e não ao E12.5.</p></article>'
      '<p class="caption">Extra nos testes: mesma receita sem retirar tecido (o E10.5 tem tecido ao redor); no de 2 passos, também sem o corte.</p></div></div>')

UP = '<span class="arr bad">▲</span>'; DN = '<span class="arr good">▼</span>'
slide('08 / Pista', 'O que pode ter faltado: maturação',
      '<table class="mat"><tr><th></th><th>nossas 3</th><th>daniel0<br><small>67,72</small></th></tr>'
      f'<tr><td><b>Hemoglobina embrionária</b><small>Hbb-y, Hba-x</small></td><td>{UP}</td><td>{DN}</td></tr>'
      f'<tr><td><b>Divisão celular</b><small>Ccnd2, Top2a</small></td><td>{UP}</td><td>{DN}</td></tr>'
      '<tr class="lbrow"><td><b>Leitura</b></td><td>embrião “mais novo”</td><td class="good">tecido mais maduro</td></tr></table>'
      '<p class="exp9">O arquivo do daniel0 muda genes num sentido que nenhuma das nossas cobre: parece um tecido mais maduro.</p>')

slide('09 / Para debater', 'Para debater',
      '<div class="cards concl3">'
      '<article class="tint"><div class="tag">pareceu funcionar</div><h3>Retirar tecido ao redor</h3><p>extra +1,73, quase tudo no MMD</p></article>'
      '<article><div class="tag orange">não funcionou</div><h3>Escolher pelo teste no E10.5</h3><p>overfitting: a 2ª caiu para último</p></article>'
      '<article><div class="tag">em aberto</div><h3>Como validar o E12.5?</h3><p>sem dados do E11.5 nem do E12.5</p></article></div>'
      '<div class="callout q">Maturação deveria entrar como tendência fixa?<br>Quanto sangue esperar num coração E12.5 dissecado?</div>')
assert len(slides) == TOTAL

# ---------------------------------------------------------------- página (CSS base copiado do E32, como no E60)
old = (ROOT/'presentations/virtual_embryo_E32/apresentacao.html').read_text()
base_css = re.sub(r'#s\d+[^{]*\{[^}]*\}', '', old[old.index('<style>') + 7: old.index('</style>')])
script = old[old.index('<nav'): old.index('</body>')]
extra_css = (
    f':root{{--blue:{green};--teal:{green};--orange:{red}}}'
    '.plot svg{height:auto}.cover{grid-template-columns:1.35fr 1fr;align-items:start}.cover .cards{margin:0;gap:10px}.cover article{padding:13px 22px}'
    '.cover h3{margin:0 0 2px}.cover p{font-size:19px;color:#526474}.cover .tag{margin-bottom:4px}.cover .caption{margin:8px 0 0}'
    '.timeline svg{height:215px}.three{margin:16px 0 0}.three article{padding:16px 20px}.three h3{margin:0 0 6px}.three p{font-size:20px}'
    '.steps{margin:4px 0 22px}.steps>div{font-size:19px;padding:14px 8px;min-height:0}.steps b{font-size:23px}'
    '.steps small{font-size:17px}.steps .hl{background:#eaf4f2;border-color:#c6dcda}.steps .hlr{background:#f7ecec;border-color:#e2c3c3}'
    '#s3 .two{align-items:start}#s3 .cards{margin:0;gap:10px}#s3 .cards article{padding:10px 20px}#s3 h3{margin:0 0 6px}#s3 .cards p{font-size:20px}#s3 .callout{margin:8px 0 0}'
    '.blood{grid-template-columns:1.15fr 1fr;align-items:start}.blood p{font-size:21px;margin:0 0 12px}'
    '.mini td,.mini th{padding:8px 14px;font-size:20px}.mini th{font-size:16px}.mini td:last-child{text-align:right;font-weight:700}'
    '.good{color:var(--teal);font-weight:700}.bad{color:var(--orange);font-weight:700}.na{color:#9aa9b5}'
    '.filt td,.filt th{padding:10px 16px;font-size:21px;text-align:center}.filt td:first-child,.filt th:first-child{text-align:left}'
    '.filt th{font-size:20px}.filt .lbrow td{background:#f0f4f7;font-size:24px;border-bottom:none}#s5 .caption{margin:10px 0 0;font-size:17px}'
    '#s6 .caption{margin:4px 0 0;font-size:16px}'
    '.trend{grid-template-columns:1.15fr 1fr;align-items:start}.trend .cards{margin:0;gap:10px}.trend article{padding:12px 18px}.trend h3{margin:0 0 4px;font-size:22px}.trend p{font-size:18px}'
    '.compo{grid-template-columns:1.2fr 1fr;align-items:start}.compo .cards{margin:0;gap:12px}.compo article{padding:14px 20px}.compo h3{margin:0 0 6px}.compo p{font-size:19px}.compo .caption{font-size:16px;margin:4px 0 0}'
    '.slope{grid-template-columns:1fr 1fr;align-items:start}.slope .cards{margin:0;gap:12px}.slope article{padding:14px 20px}.slope h3{margin:0 0 6px}.slope p{font-size:19px}.slope .caption{font-size:16px;margin:4px 0 0}'
    '.pista{grid-template-columns:1.1fr 1fr;align-items:start}.pista .cards{margin:0;gap:12px}.pista article{padding:14px 20px}.pista h3{margin:0 0 6px}.pista p{font-size:19px}'
    '.genes td{text-align:left!important;font-weight:700;vertical-align:top}.genes small{font-weight:400;font-size:15px;color:#526474;margin-top:2px}.pista .callout{font-size:19px;margin:16px 0 0}'
    '.concl{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:0}.concl article{padding:12px 20px}.concl h3{margin:2px 0}.concl p{font-size:19px;margin:2px 0}.concl .tag{margin-bottom:2px;font-size:15px}'
    '.cover1{margin:20px 0 0}.exp9{margin:16px 0 0;font-size:21px;color:#526474}.exp9 li{margin:3px 0}.mat{margin:4px 0 0}.mat td,.mat th{padding:11px 22px;font-size:24px;text-align:center}.mat th{font-size:20px}.mat td:first-child,.mat th:first-child{text-align:left}.mat td small{display:block;font-size:16px;color:#526474;margin-top:2px}.mat th small{display:inline;font-size:16px;margin:0}.arr{font-size:34px}.mat .lbrow td{background:#f0f4f7}.concl3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px;margin:10px 0 0}.concl3 article{padding:18px 22px}.concl3 h3{margin:4px 0 8px}.concl3 p{font-size:20px;color:#526474}.q{font-size:24px;margin:26px 0 0;line-height:1.6}.hb td:nth-child(2),.hb td:nth-child(3){text-align:right;font-weight:700}.hb th:nth-child(n+2){text-align:right}.hb .hl2 td{background:#f7ecec}.hbc{font-size:22px;margin:18px 0 0}.strat svg{height:452px;width:auto;margin:0 auto}.strat-cap{margin:6px 0 0;text-align:center;font-size:18px}.exp svg{height:455px;width:auto;margin:0 auto}.legend{position:absolute;bottom:60px;left:56px;display:flex;gap:22px;font-size:17px;color:#526474}.legend span{display:flex;align-items:center;gap:6px}.legend svg{width:20px;height:20px;display:inline}#s10 .callout{font-size:19px;margin:14px 0 0}i.g{font-style:normal;text-transform:none}.orange{color:var(--orange)}.teal{color:var(--teal)}')
html = ('<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>Virtual Embryo — as três submissões E12.5</title><style>{base_css}{extra_css}</style></head><body><main>' + ''.join(slides) + '</main>' + script + '</body></html>')
(OUT/'apresentacao.html').write_text(html)
(OUT/'fontes.json').write_text(json.dumps({'training_executed': False, 'scorer_executed': False, 'file_sha256': sources}, indent=2, ensure_ascii=False))
print(f'{TOTAL} slides → {OUT/"apresentacao.html"}')
