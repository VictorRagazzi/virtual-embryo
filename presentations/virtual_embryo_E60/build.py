"""Build the E60 follow-up deck from registered results; never trains, scores or reads .h5ad files.

Follows the visual pattern of presentations/virtual_embryo_E32 (same CSS base and navigation).
Palette requested by the project owner: green and red only; blue is reserved for cells.
Leaderboard numbers are copied from docs/EXPERIMENTS.md (annotated by src/scripts/submit_queue.py).
"""
from pathlib import Path
import csv, hashlib, json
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
cell, cell_light = '#215b86', '#9db8d0'  # blue = cells only
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 14, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.labelcolor': ink, 'text.color': ink,
                     'xtick.color': ink, 'ytick.color': ink, 'axes.edgecolor': '#bec9d2',
                     'svg.fonttype': 'none', 'svg.hashsalt': 've-e60'})
def figure(name, fig):
    path = OUT/'assets'/f'{name}.svg'
    fig.savefig(path, bbox_inches='tight', facecolor='white'); plt.close(fig)
    text = path.read_text(); return text[text.index('<svg'):]

track('docs/EXPERIMENTS.md'); track('docs/STATUS.md')
profile = json.loads(track('outputs/population_transformer/E060/group_gamma_lb2.json').read_text())
track('src/approaches/population_transformer/nonlinear_pca.py'); track('src/scripts/run_e029_grouped_official.py')

# ---------------------------------------------------------------- data (docs/EXPERIMENTS.md)
COMP = ['DE', 'direção', 'MMD', 'variograma']
lb = {  # name: (total, DE, direção, MMD, variograma)
    'E32': (50.55, None, None, None, None),
    'seed43 γ1 β0,1 (E040)': (54.38, None, None, None, None),
    'seed43 γ1': (55.21, 49.7, 57.8, 60.3, 51.2),
    'seed43 γ1,25': (56.8065, 50.0, 58.3703, 63.6647, 53.0726),
    'seed43 γ1,5': (57.0748, 50.6735, 57.739, 64.9384, 52.451),
    'seed43 γ2': (57.2982, 50.447, 57.3409, 65.6026, 53.3523),
    'seed43 γ2,5': (56.1462, 51.13, 56.64, 63.55, 50.69),
    'seed53 γ1': (54.01, 46.22, 56.80, 59.25, 52.42),
    'seed53 γ2': (56.5337, 47.6791, 56.2589, 63.9206, 56.8652),
    'd32_h4_l2 γ1': (51.4142, 44.7523, 54.0979, 55.8458, 49.7396),
    'd32_h4_l1 γ1': (52.9571, 45.2911, 56.4639, 57.8148, 50.8694),
    'd32_h4_l1 γ2': (53.2158, 46.0275, 53.7666, 61.1393, 49.6274),
    'medium γ2': (47.0293, 41.0914, 48.856, 50.6367, 46.7572),
    'E054 γ_k direto ×1,25': (56.0249, 49.891, 56.9606, 62.9841, 52.084),
    'E055 continuidade ×1,25': (56.7889, 49.5608, 58.7391, 64.1837, 52.2939),
    'E057 invertido ×1,25': (56.9657, 50.2225, 59.0994, 63.7004, 52.6256),
    'E060 invertido ×2': (58.2302, 50.9021, 58.6389, 66.3801, 54.6544),
    'E062 só PCA γ1': (50.83, 45.11, 54.18, 52.77, 50.88),
    'E061 só PCA γ2 por grupo': (52.57, 45.56, 54.19, 56.67, 53.12),
}
csvout('leaderboard.csv', [{'submissao': k, 'total': v[0], **{c: ('' if x is None else x) for c, x in zip(COMP, v[1:])}}
                           for k, v in lb.items()])
gammas = [(1, 'seed43 γ1'), (1.25, 'seed43 γ1,25'), (1.5, 'seed43 γ1,5'), (2, 'seed43 γ2'), (2.5, 'seed43 γ2,5')]

# ---------------------------------------------------------------- figures
# s1: best leaderboard total over the sequence
steps = [('apresentação\nanterior', 50.55), ('melhor\nseed', 54.38), ('β = 0,01', 55.21), ('γ = 2', 57.30), ('γ por\ngrupo', 58.23)]
fig, ax = plt.subplots(figsize=(7.4, 3.5))
x = np.arange(len(steps)); y = [s[1] for s in steps]
ax.plot(x, y, color=soft, lw=3, marker='o', ms=10, zorder=3)
ax.plot(x[-3:], y[-3:], color=green, lw=3.5, marker='o', ms=11, zorder=4)
for i, (lab, v) in enumerate(steps):
    ax.annotate('50,6' if i == 0 else br(v, 1), (i, v), textcoords='offset points', xytext=(0, 12), ha='center',
                fontsize=16, fontweight='bold', color=green if i >= 2 else grey)
ax.set_xticks(x, [s[0] for s in steps], fontsize=13); ax.set_ylim(48.5, 60.5); ax.set_yticks([50, 55, 60])
ax.set_ylabel('total no leaderboard'); ax.axhline(50, color=red, lw=1.2, ls=':')
ax.text(4.35, 50.25, 'copiar o último estágio = 50', color=red, fontsize=11, ha='right')
fig_progress = figure('progress', fig)

# s7: global γ curve
fig, ax = plt.subplots(figsize=(6.3, 3.3))
gx = [g for g, _ in gammas]
ax.plot(gx, [lb[k][3] for _, k in gammas], color=grey, lw=2, marker='o', ms=6, label='MMD')
ax.plot(gx, [lb[k][2] for _, k in gammas], color=red, lw=2, marker='o', ms=6, label='direção')
ax.plot(gx, [lb[k][0] for _, k in gammas], color=green, lw=3.5, marker='o', ms=9, label='total')
ax.annotate('pico', (2, 57.30), textcoords='offset points', xytext=(0, 10), ha='center', color=green, fontweight='bold')
ax.set_xticks(gx, [br(g, 2).rstrip('0').rstrip(',') for g in gx]); ax.set_xlabel('γ global'); ax.set_ylim(54, 67)
ax.legend(frameon=False, fontsize=12, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3)
fig_gamma = figure('gama_global', fig)

# s10/s11: per-group γ, step 2 (direct local profile, level 1,25) and step 4 (inverted, level 2)
# The step-2 file is no longer on disk; it is rebuilt from the inverse relation r_inv = c / r_direct on the
# 20 valid groups, with c fitted to the registered range 1,25·r ∈ [0,66; 2,03] (both ends agree to 0,03%).
r_inv = np.array(profile['r_k']); valid = np.abs(r_inv - 1) > 1e-12
c_fit = (0.66/1.25 * r_inv[valid].max() + 2.03/1.25 * r_inv[valid].min()) / 2
g_direct = 1.25 * np.where(valid, c_fit / r_inv, 1.0)
g = np.array(profile['group_gamma']); order = np.argsort(g)[::-1]  # same group order on both slides
def profile_fig(name, values, level, left=False):
    fig, ax = plt.subplots(figsize=(11.6, 2.5))
    cols = [soft if not valid[k] else (green if values[k] > level else red) for k in order]
    ax.bar(range(32), values[order], color=cols, width=0.78)
    ax.axhline(level, color=ink, lw=1.5, ls='--')
    ax.text(-0.4 if left else 31.6, level + 0.12, f'média = {br(level, 2).rstrip("0").rstrip(",")}', color=ink, ha='left' if left else 'right', fontsize=13)
    ax.set_xticks([]); ax.set_xlabel('32 grupos de células (mesma ordem nos dois slides)'); ax.set_ylabel('γ do grupo')
    ax.set_ylim(0, 3.7); ax.set_xlim(-0.7, 31.7)
    return figure(name, fig)
fig_direct = profile_fig('perfil_direto', g_direct, 1.25, left=True)
fig_profile = profile_fig('perfil_invertido', g, 2)
csvout('perfil_gama.csv', [{'grupo': k, 'valido': bool(valid[k]), 'gamma_passo2_direto': round(float(g_direct[k]), 4),
                            'gamma_passo4_invertido': profile['group_gamma'][k]} for k in range(32)])

# s11: gain of the per-group profile over global γ=2, same trained model
labels = ['total'] + COMP; a_ = lb['seed43 γ2']; b_ = lb['E060 invertido ×2']
gains = [b_[i] - a_[i] for i in range(5)]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.barh(range(5)[::-1], gains, color=[green] + [green]*4, height=0.6)
for i, gv in enumerate(gains):
    ax.text(gv + 0.03, 4 - i, '+' + br(gv), va='center', fontsize=15, fontweight='bold', color=green)
ax.set_yticks(range(5)[::-1], labels, fontsize=15); ax.set_xlim(0, 1.6); ax.axvline(0, color=ink, lw=1)
ax.set_xlabel('ganho em pontos (γ por grupo − γ = 2 para todos)'); ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
fig_e060 = figure('e060_componentes', fig)

# ---------------------------------------------------------------- hand-drawn SVG diagrams
MARK = [0]
def arrowdefs(*colors):  # one id prefix per SVG: markers inside hidden slides do not render
    MARK[0] += 1
    return '<defs>' + ''.join(f'<marker id="ah{MARK[0]}{c[1:]}" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="18" markerHeight="18" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for c in colors) + '</defs>'
def arrow(x1, y1, x2, y2, c, w=3, dash='', opacity=1):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" opacity="{opacity}"{d} marker-end="url(#ah{MARK[0]}{c[1:]})"/>'
def text(x, y, s, size=18, c=ink, anchor='middle', weight='normal'):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{weight}" font-family="Arial, Helvetica, sans-serif">{s}</text>'
def diamond(x, y, r, c): return f'<path d="M{x:.1f},{y - r:.1f} L{x + r:.1f},{y:.1f} L{x:.1f},{y + r:.1f} L{x - r:.1f},{y:.1f} z" fill="{c}"/>'

# s2: matrix shapes through the encoder
def block(x, w, color, cols):
    out = f'<rect x="{x}" y="60" width="{w}" height="150" rx="6" fill="{color}" fill-opacity="0.14" stroke="{color}" stroke-width="2"/>'
    step = w / cols
    out += ''.join(f'<line x1="{x + step*i:.1f}" y1="62" x2="{x + step*i:.1f}" y2="208" stroke="{color}" stroke-opacity="0.35"/>' for i in range(1, cols))
    return out
stages = [(10, 270, grey, 30, '32.285 genes', 'transcriptoma inteiro'),
          (395, 120, green, 12, '512 genes', 'os mais variáveis, padronizados'),
          (700, 90, green, 9, '256 semelhanças', 'com 256 células-marco'),
          (1000, 40, green, 4, '32 coordenadas', 'eixos de maior variação')]
svg_pipe = f'<svg viewBox="0 0 1168 300" xmlns="http://www.w3.org/2000/svg">{arrowdefs(ink)}'
for x, w, c, n, title, sub in stages:
    svg_pipe += block(x, w, c, n) + text(x + w/2, 40, title, 21, c if c != grey else ink, weight='bold') + text(x + w/2, 240, sub, 16, '#526474')
for (x1, w1, *_), (x2, *_), lab in zip(stages, stages[1:], ['selecionar', 'Nyström RBF', 'PCA']):
    svg_pipe += arrow(x1 + w1 + 14, 135, x2 - 14, 135, ink, 2.5) + text((x1 + w1 + x2)/2, 122, lab, 17, ink, weight='bold')
svg_pipe += text(10, 285, '2.048 células de treino (1.024 E8.5 + 1.024 E9.5)', 15, grey, 'start') + '</svg>'

# s3: Nyström — similarity of one cell to landmark cells on a curved population
rng = np.random.default_rng(42)
t = rng.uniform(0.15, np.pi - 0.15, 150)
px = 300 + 210*np.cos(t) + rng.normal(0, 13, t.size); py = 300 - 190*np.sin(t) + rng.normal(0, 13, t.size)
landmarks = [(300 + 210*np.cos(a), 300 - 190*np.sin(a)) for a in [0.35, 1.0, 1.65, 2.35, 2.85]]
q = (300 + 210*np.cos(1.3) + 6, 300 - 190*np.sin(1.3) + 30)
svg_ny = '<svg viewBox="0 0 600 340" xmlns="http://www.w3.org/2000/svg">'
svg_ny += ''.join(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4.5" fill="{cell_light}" opacity="0.75"/>' for a, b in zip(px, py))
for lx, ly in landmarks:
    s = np.exp(-0.35 * ((lx - q[0])**2 + (ly - q[1])**2) / 1e4)
    svg_ny += f'<line x1="{q[0]:.1f}" y1="{q[1]:.1f}" x2="{lx:.1f}" y2="{ly:.1f}" stroke="{green}" stroke-width="{1 + 4*s:.1f}" opacity="{0.25 + 0.75*s:.2f}"/>'
    mx, my = (q[0] + lx)/2, (q[1] + ly)/2
    if np.hypot(lx - q[0], ly - q[1]) < 90: mx, my = lx + 10, ly - 26
    svg_ny += f'<rect x="{mx - 26:.1f}" y="{my - 15:.1f}" width="52" height="24" rx="5" fill="white" opacity="0.9"/>' + text(mx, my + 3, br(s), 16, green, weight='bold')
svg_ny += ''.join(diamond(lx, ly, 13, cell) for lx, ly in landmarks)
svg_ny += f'<circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="11" fill="{cell}" stroke="white" stroke-width="3"/>'
svg_ny += f'<circle cx="25" cy="328" r="7" fill="{cell}"/>' + text(40, 334, 'célula', 16, ink, 'start')
svg_ny += diamond(125, 328, 11, cell) + text(144, 334, 'célula-marco', 16, ink, 'start')
svg_ny += f'<circle cx="290" cy="328" r="5" fill="{cell_light}"/>' + text(302, 334, 'outras células (esquema 2D)', 16, ink, 'start') + '</svg>'

# s4: three small icons (linear PCA on a curve / exact kernel / Nyström)
def curve_cloud(seed, w=220, h=110):
    r = np.random.default_rng(seed); tt = r.uniform(0.2, np.pi - 0.2, 40)
    xs = w/2 + 85*np.cos(tt) + r.normal(0, 5, 40); ys = h - 12 - 80*np.sin(tt) + r.normal(0, 5, 40)
    return ''.join(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.5" fill="{cell_light}"/>' for a, b in zip(xs, ys)), xs, ys
cloud, _, _ = curve_cloud(1)
icon_linear = f'<svg viewBox="0 0 220 110" xmlns="http://www.w3.org/2000/svg">{arrowdefs(red)}{cloud}{arrow(15, 70, 205, 70, red, 3)}</svg>'
cloud, xs, ys = curve_cloud(2)
lines = ''.join(f'<line x1="{xs[i]:.1f}" y1="{ys[i]:.1f}" x2="{xs[j]:.1f}" y2="{ys[j]:.1f}" stroke="{red}" stroke-width="0.6" opacity="0.35"/>' for i in range(0, 40, 2) for j in range(1, 40, 3))
icon_exact = f'<svg viewBox="0 0 220 110" xmlns="http://www.w3.org/2000/svg">{lines}{cloud}</svg>'
cloud, xs, ys = curve_cloud(3); lm = [3, 11, 19, 27, 35]
lines = ''.join(f'<line x1="{xs[i]:.1f}" y1="{ys[i]:.1f}" x2="{xs[j]:.1f}" y2="{ys[j]:.1f}" stroke="{green}" stroke-width="0.7" opacity="0.45"/>' for i in range(0, 40, 2) for j in lm)
marks = ''.join(diamond(xs[j], ys[j], 8, cell) for j in lm)
icon_ny = f'<svg viewBox="0 0 220 110" xmlns="http://www.w3.org/2000/svg">{lines}{cloud}{marks}</svg>'

# s6: γ scales the predicted step of a group center
svg_gamma = f'<svg viewBox="0 0 600 330" xmlns="http://www.w3.org/2000/svg">{arrowdefs(red, ink, green)}'
svg_gamma += f'<line x1="290" y1="20" x2="290" y2="300" stroke="{soft}" stroke-width="2" stroke-dasharray="6 5"/>' + text(290, 322, 'passo previsto (Δ)', 16, grey)
for y, gv, c in [(70, 0.5, red), (160, 1, ink), (250, 2, green)]:
    svg_gamma += f'<circle cx="110" cy="{y}" r="9" fill="{ink}"/>' + arrow(110, y, 110 + 180*gv - 4, y, c, 6)
    svg_gamma += text(95, y + 7, f'γ = {br(gv, 1).replace(",0", "")}', 20, c, 'end', 'bold')
svg_gamma += text(110, 300, 'centro em E9.5', 16, ink) + text(390, 195, '= modelo original', 16, ink, weight='bold') + '</svg>'

# s8: timeline local vs leaderboard
svg_time = f'<svg viewBox="0 0 1168 210" xmlns="http://www.w3.org/2000/svg">{arrowdefs(ink, green, grey)}'
for x, lab, c in [(90, 'E8.5', ink), (470, 'E9.5', ink), (1080, 'E10.5', green)]:
    svg_time += f'<circle cx="{x}" cy="120" r="16" fill="{c}"/>' + text(x, 172, lab, 22, c, weight='bold')
svg_time += arrow(112, 120, 446, 120, ink, 5) + text(280, 100, 'passo aprendido', 18, ink, weight='bold')
svg_time += arrow(494, 120, 1056, 120, green, 9) + text(775, 100, 'passo real parece maior', 18, green, weight='bold')
svg_time += arrow(494, 145, 790, 145, grey, 3, '8 6') + text(642, 172, 'modelo com γ = 1', 16, grey)
svg_time += text(280, 40, 'teste interno: melhor γ ≈ 0,4', 20, red, weight='bold') + text(775, 40, 'leaderboard: melhor γ = 2', 20, green, weight='bold')
svg_time += '</svg>'

# s9: E055 — a group's path: straight continuation is stretched, a turn is shortened
svg_cont = f'<svg viewBox="0 0 600 370" xmlns="http://www.w3.org/2000/svg">{arrowdefs(ink, green, red)}'
svg_cont += f'<line x1="20" y1="22" x2="58" y2="22" stroke="{grey}" stroke-width="3" stroke-dasharray="7 5"/>' + text(66, 28, 'caminho observado', 15, ink, 'start')
svg_cont += f'<line x1="235" y1="22" x2="273" y2="22" stroke="{ink}" stroke-width="3" opacity="0.3"/>' + text(281, 28, 'previsão do modelo', 15, ink, 'start')
svg_cont += f'<line x1="450" y1="22" x2="488" y2="22" stroke="{green}" stroke-width="5"/>' + text(496, 28, 'depois do γ', 15, ink, 'start')
for (p0, p1, p2, fin, c, title, sub) in [
        ((30, 290), (130, 240), (230, 190), (285, 162.5), green, 'Grupo que segue reto', 'previsão esticada (γ maior)'),
        ((320, 290), (420, 240), (440, 110), (430, 175), red, 'Grupo que faz curva', 'previsão encurtada (γ menor)')]:
    svg_cont += f'<line x1="{p0[0]}" y1="{p0[1]}" x2="{p1[0]}" y2="{p1[1]}" stroke="{grey}" stroke-width="3" stroke-dasharray="7 5"/>'
    svg_cont += arrow(p1[0], p1[1], p2[0], p2[1], ink, 3, opacity=0.3) + arrow(p1[0], p1[1], fin[0], fin[1], c, 6)
    for (px_, py_), lab, dx in [(p0, 'E8.5', -6), (p1, 'E9.5', 8)]:
        svg_cont += f'<circle cx="{px_}" cy="{py_}" r="8" fill="{ink}"/>' + text(px_ + dx, py_ + 28, lab, 15, ink)
    svg_cont += text(p0[0] + 110, 345, title, 19, c, weight='bold') + text(p0[0] + 110, 368, sub, 16, ink)
svg_cont += '</svg>'

# ---------------------------------------------------------------- slides
TOTAL = 14; slides = []; G = '<i class="g">γ</i>'
def slide(sec, title, body):
    n = len(slides) + 1
    slides.append(f'<section class="slide" id="s{n}"><header><span>{sec.replace("γ", G)}</span><b>VIRTUAL EMBRYO</b></header>'
                  f'<h2>{title}</h2><div class="content">{body}</div><footer><span></span><b>{n:02d} / {TOTAL}</b></footer></section>')

slide('00 / Desde a última apresentação', 'Desde a última apresentação: +7,7 pontos',
      f'<div class="two cover"><div><div class="plot">{fig_progress}</div>'
      '<p class="caption">Leaderboard: nota de 50 a 100 que a competição dá às células que prevemos para E10.5 (dia que não temos). Maior é melhor; 50 = copiar E9.5 (piso por construção).</p></div><div class="cards">'
      '<article><div class="tag">01</div><h3>Como o PCA é feito</h3><p>por que duas etapas, e o que se perde sem os marcos</p></article>'
      '<article><div class="tag">02</div><h3>Tamanho do Transformer</h3><p>testamos redes menores e maior: nada mudou</p></article>'
      '<article class="tint"><div class="tag">03</div><h3>Magnitude γ</h3><p>de 55,2 para 58,2: tema principal</p></article></div></div>')

slide('01 / Representação', 'Cada célula vira 32 números em três etapas', svg_pipe +
      '<div class="callout">K-means divide as células em 32 grupos (os mesmos grupos em E8.5 e E9.5).<br>O Transformer prevê, para cada grupo, o novo centro e a nova fração de células.<br>Um decodificador linear volta das 32 coordenadas para os 32.285 genes.</div>')

slide('01 / Representação', 'Etapa 2: semelhança com 256 células-marco',
      f'<div class="two ny"><div>{svg_ny}</div><div>'
      '<div class="equation">semelhança = e<sup>−0,002 · distância²</sup></div>'
      '<div class="cards"><article><h3>Perto de um marco → ≈ 1</h3><p>Longe → ≈ 0</p></article>'
      '<article class="tint"><h3>256 marcos sorteados</h3><p>entre as 2.048 células de treino (E8.5 e E9.5)</p></article></div>'
      '<p class="caption">Distância medida nos 512 genes padronizados; 0,002 controla o alcance (fixo).<br>512 expressões viram 256 semelhanças (método de Nyström).</p></div></div>')

slide('01 / Representação', 'Por que duas etapas, e não só um PCA?',
      f'<div class="cards three"><article><div class="icon">{icon_linear}</div><h3>PCA comum</h3>'
      '<p>Só acha eixos retos; trajetórias curvas ficam achatadas.</p></article>'
      f'<article><div class="icon">{icon_exact}</div><h3>PCA não linear exato</h3>'
      '<p>Segue curvas, mas compara cada célula com todas as outras: caro.</p></article>'
      f'<article class="tint"><div class="icon">{icon_ny}</div><h3>Marcos + PCA ✓</h3>'
      '<p>Aproxima o não linear comparando só com 256 marcos; o PCA guarda os 32 eixos que mais variam.</p></article></div>'
      '<div class="callout">Por que 32? Grade de 16/32/64 dimensões × 16/32/64 grupos: 32 × 32 foi o melhor equilíbrio no teste interno.</div>'
      '<p class="caption">Testado depois: só PCA perde 4 a 6 pontos no leaderboard (próximo slide).</p>')

def nota(v): return br(v)
pairs = [('γ = 1 para todos', 'E062', lb['E062 só PCA γ1'], lb['seed43 γ1']),
         ('γ = 2 + perfil por grupo', 'E061', lb['E061 só PCA γ2 por grupo'], lb['E060 invertido ×2'])]
def pcard(title, eid, pca, ny):
    d = pca[0] - ny[0]
    return (f'<article><h3>{title}</h3><div class="result vs2"><div><div class="big teal">{br(ny[0])}</div><p>marcos + PCA</p></div>'
            f'<div class="vs">→</div><div><div class="big orange">{br(pca[0])}</div><p>só PCA ({eid})</p></div>'
            f'<div class="delta">−{br(abs(d), 1)}</div></div>'
            f'<p class="comp">MMD {br(ny[3], 1)} → {br(pca[3], 1)} (−{br(ny[3]-pca[3], 1)})</p></article>')
slide('01 / Representação', 'Sem os marcos, o leaderboard cai 4 a 6 pontos',
      '<div class="cards two2">' + ''.join(pcard(*p) for p in pairs) + '</div>'
      '<div class="callout">Caiu nas quatro notas (DE, direção, MMD e variograma), sobretudo no MMD: −7,5 e −9,7. No E061, toda a cadeia foi refeita no PCA comum (24 modelos retreinados, perfil γ recalculado). Seed 43, β = 0,01.</div>')

archs = [  # name, layers, width, params, γ=1, γ=2, current?
    ('Atual', 2, 64, 77505, 55.21, 57.30, True),
    ('Mais estreita', 2, 32, 22401, 51.41, None, False),
    ('Mais estreita e rasa', 1, 32, 13857, 52.96, 53.22, False),
    ('Maior', 4, 128, 550977, None, 47.03, False)]
def kmil(n): return '551' if n > 5e5 else br(n/1000, 1)
def score(v, best):
    return '<td class="na">—</td>' if v is None else f'<td class="{"good" if best else "bad"}">{br(v)}</td>'
rows = ''.join(
    f'<tr class="{"cur" if cur else ""}"><td><b>{name}</b></td><td>{layers}</td><td>{width}</td>'
    f'<td><span class="pbar" style="width:{max(4, 150*n/550977):.0f}px"></span>{kmil(n)} mil</td>'
    f'{score(g1, cur)}{score(g2, cur)}</tr>' for name, layers, width, n, g1, g2, cur in archs)
slide('02 / Tamanho do modelo', 'A arquitetura atual continua sendo a melhor',
      '<table class="arch"><tr><th>Transformer</th><th>camadas</th><th>largura</th><th>parâmetros</th>'
      f'<th>γ = 1</th><th>γ = 2</th></tr>{rows}</table>'
      '<p class="caption">Nota no leaderboard · cada linha: melhor de 10 seeds pelo erro de validação · largura = tamanho do vetor de cada grupo · — = não enviado</p>'
      '<div class="callout">Seeds diferentes da mesma rede variam até ~1,2 ponto; as perdas aqui são de 2 a 8. No teste interno (prever E9.5), as estreitas ganhavam.</div>')

slide('03 / Magnitude γ', 'γ estica ou encurta o passo que o modelo prevê',
      f'<div class="two"><div>{svg_gamma}</div><div>'
      '<div class="equation">centro do grupo = E9.5 + γ · Δ</div><p class="caption">Δ = deslocamento previsto do centro, um por grupo, nas 32 coordenadas</p>'
      '<div class="cards"><article><h3>Fração de células</h3><p>a mudança prevista também é multiplicada por γ (soma volta a 100%)</p></article>'
      '<article><h3>Espalhamento interno</h3><p>não muda</p></article></div>'
      '<p class="caption">Por que não treinar com o passo certo? Só existe um passo de treino (E8.5→E9.5); o tamanho do próximo não está nos dados.</p></div></div>')

row = ''.join(f'<td class="{"best" if g == 2 else ""}">{br(lb[k][0])}</td>' for g, k in gammas)
slide('03 / Magnitude γ', 'γ único para todos os grupos: o melhor valor é 2',
      '<table class="gtable"><tr><th>γ</th>' + ''.join(f'<th class="{"best" if g == 2 else ""}">{br(g, 2).rstrip("0").rstrip(",")}</th>' for g, _ in gammas)
      + f'</tr><tr><th>leaderboard</th>{row}</tr></table>'
      f'<div class="two gamma"><div><div class="plot">{fig_gamma}</div>'
      '<p class="caption">Total = 25% DE (genes que mais mudam) + 25% direção (sobem/descem certo) + 30% MMD (distribuição inteira) + 20% variograma (genes variando juntos)</p></div>'
      '<div class="panel tint confirm"><h3>Vale para outra seed?</h3>'
      '<div class="pair"><div><b>seed 43</b><p>55,21 → <b>57,30</b></p><small class="teal">+2,1</small></div>'
      '<div><b>seed 53</b><p>54,01 → <b>56,53</b></p><small class="teal">+2,5</small></div></div>'
      '<p class="caption">Cada coluna da tabela usa o mesmo modelo treinado; só muda γ. Reenviar o mesmo arquivo varia ≈ 0,04.</p></div></div>')

slide('03 / Magnitude γ', 'O nosso teste interno não consegue escolher γ',
      f'<div class="timeline">{svg_time}</div>'
      '<div class="two"><div class="cards"><article><h3 class="orange">Teste interno: prever E9.5</h3><p>No passo que já viu, o modelo anda um pouco demais: melhor γ ≈ 0,4</p></article></div>'
      '<div class="cards"><article class="tint"><h3 class="teal">Leaderboard: prever E10.5</h3><p>No passo que nunca viu, anda de menos: melhor γ = 2</p></article></div></div>'
      '<div class="callout">Hipótese (sem E10.5 para confirmar): o ritmo do desenvolvimento acelera de um dia para o outro. Consequência: γ só pode ser escolhido pela nota do leaderboard.</div>')

slide('03 / γ por grupo', 'γ por grupo (1): esticar quem segue reto',
      f'<div class="two cont"><div>{svg_cont}</div><div>'
      '<div class="equation">γ do grupo = 1,25 × multiplicador</div>'
      '<table class="mult"><tr><th>previsão em relação ao caminho</th><th>multiplicador</th></tr>'
      '<tr><td>continua reta</td><td class="good">× 1,5</td></tr><tr><td>curva de 90°</td><td>× 1</td></tr>'
      '<tr><td>volta para trás</td><td class="bad">× 0,5</td></tr></table>'
      '<div class="result"><div><div class="big teal">56,79</div><p>γ por grupo</p></div><div class="vs">vs</div>'
      '<div><div class="big grey">56,81</div><p>γ = 1,25 para todos</p></div></div>'
      '<p class="caption">Regra fixada antes de ver a nota. Empate: quase todos os grupos seguiam quase reto. Feito antes de testarmos γ = 2.</p></div></div>')

def steps_flow(active):
    boxes = [('', '<b>1. teste interno</b><small>melhor γ de cada grupo ao prever E9.5</small>'),
             ('hlr', '<b class="orange">2. aplicar direto</b><small>56,02 ✗ (base 56,81)</small>'),
             ('', '<b class="teal">3. inverter</b><small>56,97 ✓ (base 56,81)</small>'),
             ('hl', '<b class="teal">4. inverter, média 2</b><small><b>58,23</b> ✓ (base 57,30)</small>')]
    return '<div class="flow steps">' + '<span class="arrow">→</span>'.join(
        f'<div class="{cls if i == active else "dim"}">{html}</div>' for i, (cls, html) in enumerate(boxes)) + '</div>'

slide('03 / γ por grupo', 'γ por grupo (2): primeiro, aplicar direto',
      steps_flow(1) + f'<div class="plot profile">{fig_direct}</div>'
      '<p class="caption">γ do grupo = melhor γ do teste interno, reescalado para média 1,25. <b class="orange">vermelho</b>: onde o modelo exagerava → encolhido · '
      '<b class="teal">verde</b>: esticado · cinza: poucas células para medir.<br>Resultado: 56,02, pior que γ = 1,25 para todos (56,81) nas quatro notas.</p>')

slide('03 / γ por grupo', 'γ por grupo (2): depois, inverter',
      steps_flow(3) + f'<div class="plot profile">{fig_profile}</div>'
      '<p class="caption">γ do grupo ∝ 1 / (melhor γ interno), com média 2: o perfil virou de cabeça para baixo. <b class="teal">verde</b>: onde mais exagerava, agora mais esticado · '
      '<b class="orange">vermelho</b>: menos esticado.<br>⚠ A inversão foi decidida depois de ver o passo 2 falhar.</p>')

slide('03 / γ por grupo', 'A ideia 2 melhora o total e as quatro notas',
      f'<div class="two e060"><div class="plot">{fig_e060}</div><div class="cards">'
      '<article class="tint"><div class="big teal">58,23</div><p>melhor nota · +0,93 sobre γ = 2 para todos</p></article>'
      '<article><h3>Ressalva</h3><p>Mesmo modelo treinado nas duas colunas (ruído ≈ 0,04). Mas a inversão surgiu depois do resultado ruim, e só foi testada na seed 43.</p></article></div></div>')

slide('04 / Conclusão', 'O que fica desta rodada',
      '<div class="cards concl"><article class="tint"><div class="tag">sólido</div><h3>γ maior que 1</h3><p>O modelo prevê mudança de menos. γ = 2 ganhou +2,1 e +2,5 em duas seeds.</p></article>'
      '<article><div class="tag">sólido</div><h3>Marcos + PCA</h3><p>Sem o Nyström (só PCA): −4 a −6 pontos.</p></article>'
      '<article><div class="tag">sólido</div><h3>Arquitetura atual</h3><p>Redes menores e maior perderam 2 a 8 pontos.</p></article>'
      '<article><div class="tag">em aberto</div><h3>γ por grupo</h3><p>+0,93, mas ideia surgida depois do resultado e uma seed só.</p></article></div>'
      '<div class="callout">Limitação geral: γ foi escolhido pela nota do leaderboard (E10.5); a avaliação final é em outro dia.<br>Próximo passo: repetir o γ por grupo na seed 53. Se não repetir, fica o γ = 2 para todos.</div>')
assert len(slides) == TOTAL

# ---------------------------------------------------------------- page (CSS base copied from the E32 deck)
import re
old = (ROOT/'presentations/virtual_embryo_E32/apresentacao.html').read_text()
base_css = re.sub(r'#s\d+[^{]*\{[^}]*\}', '', old[old.index('<style>') + 7: old.index('</style>')])
script = old[old.index('<nav'): old.index('</body>')]
extra_css = (
    f':root{{--blue:{green};--teal:{green};--orange:{red}}}'
    '.plot svg{height:auto}.cover{grid-template-columns:1.35fr 1fr}.cover .cards{margin:0;gap:12px}.cover article{padding:16px 22px}'
    '.cover h3{margin:0 0 4px}.cover p{font-size:20px;color:#526474}.ny{grid-template-columns:1.05fr 1fr;align-items:start}'
    '.ny .cards{margin:10px 0}.ny .cards article{padding:14px 20px}.ny h3{margin:0 0 4px}.three article{padding:16px 20px}'
    '.three h3{margin:6px 0 8px}.three p{font-size:20px}.icon svg{height:105px}'
    '.arch td,.arch th{padding:11px 14px;white-space:nowrap}.arch th{font-size:18px}.arch td{font-size:22px}.arch .cur{background:#eaf4f2}'
    '.arch .good{color:var(--teal);font-weight:700}.arch .bad{color:var(--orange)}.na{color:#9aa9b5}'
    f'.pbar{{display:inline-block;height:12px;border-radius:3px;background:{grey};margin-right:10px;vertical-align:middle}}'
    '#s6 .caption{margin:10px 0 0}#s6 .callout{margin:14px 0 0;font-size:22px}'
    '.two .cards{margin:8px 0}.equation{text-align:center}.gtable{margin:0 0 6px}.gtable td,.gtable th{text-align:center;padding:12px 10px;font-size:26px}'
    '.gtable th{font-size:22px}.gtable .best{background:#eaf4f2;color:var(--teal);font-weight:700}.gamma{grid-template-columns:1.25fr 1fr}'
    '.gamma svg{height:270px}#s8 .caption{margin:4px 0 0;font-size:16px}.confirm .pair{display:flex;gap:16px;text-align:center}.confirm .pair>div{flex:1}.confirm p{margin:6px 0;font-size:22px}'
    '.timeline svg{height:205px}#s9 .two{gap:22px}#s9 .callout{margin:6px 0 0}'
    '.cont{grid-template-columns:1fr 1fr;align-items:start}.cont .equation{font-size:24px;padding:14px;margin:0 0 10px}'
    '.mult td,.mult th{padding:7px 12px;font-size:19px}.mult th{font-size:16px}.mult .good{color:var(--teal);font-weight:700}.mult .bad{color:var(--orange);font-weight:700}'
    '.result{display:flex;align-items:center;gap:26px;margin:12px 0 0}.result p{margin:2px 0;font-size:18px;color:#526474}'
    '.big.grey{color:#9aa9b5}.vs{color:#9aa9b5;font-size:24px}.big{font-size:56px}#s10 .caption{margin:8px 0 0}'
    '.steps{margin:4px 0 12px}.steps>div{font-size:19px;padding:12px 8px;min-height:0}.steps b{font-size:21px}'
    '.steps small{font-size:17px}.steps .hl{background:#eaf4f2;border-color:#c6dcda}.steps .hlr{background:#f7ecec;border-color:#e2c3c3}.steps .dim{opacity:.5}.profile svg{height:215px}#s11 .caption,#s12 .caption{margin:6px 0 0;font-size:17px}'
    '.e060{grid-template-columns:1.3fr 1fr}.e060 svg{height:300px}.e060 .cards article{padding:18px 22px}.e060 .big{font-size:60px}.grey{color:#9aa9b5}'
    '.two2+.callout{font-size:21px;margin:0;padding:14px 22px}.two2{display:grid;grid-template-columns:minmax(0,1fr);gap:14px;margin:0 0 18px}.two2 article{padding:16px 28px;display:grid;grid-template-columns:260px 1fr;align-items:center;column-gap:24px}.two2 .vs2,.two2 .comp{grid-column:2}.two2 h3{grid-row:1/3;font-size:26px}.two2 h3{margin:0}.vs2{margin:6px 0 0;gap:16px;justify-content:flex-start}.vs2 .big{font-size:64px}.delta{color:var(--orange);font-weight:800;font-size:44px}.orange.big{color:var(--orange)}.comp{margin:4px 0 0;font-size:19px;color:#526474}'
    '.concl{display:grid;grid-template-columns:1fr 1fr;gap:16px}.concl article{padding:14px 20px}.concl h3{margin:4px 0}.concl p{font-size:19px;margin:4px 0}'
    'i.g{font-style:normal;text-transform:none}#s7 .cards article{padding:12px 20px}#s7 .equation{margin:0 0 6px;padding:14px}#s7 .caption{margin:6px 0;font-size:17px}#s7 .cards{margin:6px 0}#s7 h3{margin:0 0 4px}')
html = ('<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>Virtual Embryo — continuação</title><style>{base_css}{extra_css}</style></head><body><main>' + ''.join(slides) + '</main>' + script + '</body></html>')
(OUT/'apresentacao.html').write_text(html)
(OUT/'fontes.json').write_text(json.dumps({'training_executed': False, 'scorer_executed': False, 'file_sha256': sources}, indent=2, ensure_ascii=False))
print(f'{TOTAL} slides → {OUT/"apresentacao.html"}')
