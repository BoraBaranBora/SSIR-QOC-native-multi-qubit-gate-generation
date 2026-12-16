#!/usr/bin/env python3
"""Publication plots and verified raw optimization-record parsing."""
import os
for k, v in {'MPLBACKEND':'Agg','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}.items():
    os.environ[k] = v
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from statistics import mean, median
import numpy as np
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
SUPPORTS = ('ABC','ABD','ACD','ABCD')
DIAGONALS = ('ZZZI','ZZIZ','ZIZZ','ZZZZ')
NOND = ('XZZI','XZIZ','XIZZ','XZZZ')
GROUPS = {1: ('A','B','C','D'), 2: ('AB','AC','AD','BC','BD','CD'), 3: ('ABC','ABD','ACD','BCD'), 4: ('ABCD',)}
COLORS = {1:'#00A000', 2:'#0055FF', 3:'#E60000', 4:'#8500E6'}
STYLES = ('-', '--', '-.', ':', (0,(5,2,1,2)), (0,(2,1)))

def plot_phase(rows,out,gates,xmax,ymin):
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,
        'font.size':11,'axes.titlesize':15,'axes.labelsize':14,
        'xtick.labelsize':12,'ytick.labelsize':12})
    fig, axs = plt.subplots(2,2,figsize=(11.0,8.1),sharex=True,sharey=True)
    for ax,g in zip(axs.flat,gates):
        hi=[r for r in rows[g] if r['F_corr']>=.999]
        lo=[r for r in rows[g] if r['F_corr']<.999]
        ax.axhline(.001,color='.38',ls='--',lw=1,zorder=2)
        ax.axvspan(-.05,.05,color='.83',alpha=.48,zorder=0)
        for group,color,size in [(lo,'tab:blue',14),(hi,'tab:orange',24)]:
            ax.scatter([r['phi_A'] for r in group],
                       [max(1e-9,1-r['F_corr']) for r in group],
                       s=size,color=color,edgecolors='none',alpha=.78,zorder=3)
        ax.set_title(g,fontweight='bold',pad=9)
        if not rows[g]: ax.text(.5,.5,'No validated data yet',ha='center',va='center',transform=ax.transAxes,color='.4')
        ax.set_xlim(-xmax,xmax);ax.set_ylim(ymin,1);ax.set_yscale('log')
        ax.grid(which='major',alpha=.17,lw=.6)
        ax.tick_params(direction='in',which='both',length=4)
    for ax in axs[-1,:]:ax.set_xlabel(r'Electron-local phase $\phi(\{A\})$ (rad)')
    for ax in axs[:,0]:ax.set_ylabel(r'Infidelity $1-F_{\mathrm{corr}}$')
    fig.subplots_adjust(left=.095,right=.965,bottom=.105,top=.935,wspace=.16,hspace=.23)
    fig.savefig(out,facecolor='white')
    fig.savefig(out.with_suffix('.png'),dpi=200,facecolor='white')
    plt.close(fig)

def plot_convergence(hist,out,gates,ymin):
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,
        'font.size':11,'axes.titlesize':15,'axes.labelsize':14,
        'xtick.labelsize':12,'ytick.labelsize':12})
    fig,axs=plt.subplots(2,2,figsize=(11.0,8.1),sharex=True,sharey=True)
    for ax,g in zip(axs.flat,gates):
        for seed in sorted(hist[g]):
            x,f=hist[g][seed]
            ax.step(x,np.maximum(1e-9,1-f),where='post',lw=.65,alpha=.20,color='#2769A4',rasterized=True)
        ax.axhline(1e-3,c='#585858',ls='--',lw=1.05,zorder=10)
        ax.set_title(g,fontweight='bold',pad=9)
        if not hist[g]: ax.text(.5,.5,'No validated data yet',ha='center',va='center',transform=ax.transAxes,color='.4')
        ax.set_xlim(0,50000);ax.set_ylim(ymin,1);ax.set_yscale('log')
        ax.xaxis.set_major_locator(MultipleLocator(5000))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:'0' if abs(v)<1e-8 else f'{v/1000:.0f}k'))
        ax.grid(which='major',alpha=.17,lw=.6)
        ax.tick_params(direction='in',which='both',length=4)
    for ax in axs[-1,:]:ax.set_xlabel('Cost-function evaluations')
    for ax in axs[:,0]:ax.set_ylabel('Infidelities')
    fig.subplots_adjust(left=.095,right=.965,bottom=.095,top=.94,wspace=.16,hspace=.23)
    fig.savefig(out,facecolor='white')
    fig.savefig(out.with_suffix('.png'),dpi=200,facecolor='white')
    plt.close(fig)

def plot_square_example(rec, gate: str, output: Path, *, preview: bool):
    plt.rcParams.update({
        'font.family':'serif','font.serif':['Latin Modern Roman','CMU Serif','DejaVu Serif'],
        'mathtext.fontset':'cm','font.size':8.8,'axes.labelsize':9.0,'axes.titlesize':9.0,
        'xtick.labelsize':8.4,'ytick.labelsize':8.4,'legend.fontsize':8.0,'pdf.fonttype':42,'ps.fonttype':42})
    support = rec['support']
    duration = float(rec['duration_us'])

    # Full-width manuscript figure: two approximately square data panels,
    # plus a separate right-hand legend (rather than a legend underneath).
    fig = plt.figure(figsize=(7.2, 3.25))
    gs = fig.add_gridspec(
        1,3, left=0.095, right=0.992, bottom=0.18, top=0.90,
        wspace=0.30, width_ratios=[1.12, 1.18, 0.72]
    )
    ax1, ax2, legend_ax = (fig.add_subplot(gs[0,i]) for i in range(3))
    ax1.set_box_aspect(1)
    ax2.set_box_aspect(1)
    legend_ax.axis('off')

    signal = np.asarray(rec['rabi_mhz'],dtype=float)
    edges = np.linspace(0.0,duration,len(signal)+1)
    ax1.stairs(signal,edges,color='#253C56',linewidth=1.05)
    ax1.set_title('Microwave control',pad=6)
    ax1.set_ylabel(r'$\Omega(t)\;\mathrm{[}2\pi\times\mathrm{MHz]}$')

    handles,labels=[],[]
    for order,group in GROUPS.items():
        for i,s in enumerate(group):
            if s not in rec['phases']:
                raise ValueError(f'Absent interaction-phase trajectory: {s}')
            selected=(s==support)
            line,=ax2.plot(
                rec['time_phases_us'],rec['phases'][s],
                color=COLORS[order],linestyle='-' if selected else STYLES[i],
                linewidth=1.275,
                alpha=1.0 if selected else 0.78,zorder=10 if selected else 2,
            )
            handles.append(line)
            labels.append(rf'$\phi({s})$'+(' target' if selected else ''))
    ax2.axhline(rec['target_phase'],color='0.45',linestyle='--',linewidth=.7)
    guide_y=float(rec['target_phase'])
    ax2.annotate(
        r'$\pi/4$' if guide_y>=0 else r'$-\pi/4$',
        xy=(.975,guide_y),xycoords=('axes fraction','data'),
        xytext=(0,-7),textcoords='offset points',ha='right',va='top',
        bbox={'facecolor':'white','edgecolor':'none','alpha':.8,'pad':.2},zorder=12,
    )
    ax2.set_title('Interaction phases',pad=6)
    ax2.set_ylabel(r'$\phi(S,t)\;\mathrm{[rad]}$', fontweight='normal')
    for ax in (ax1,ax2):
        ax.set_xlim(0,duration)
        ax.set_xlabel(r'Time $t$ ($\mu\mathrm{s}$)')
        ax.axhline(0,color='0.55',linewidth=0.5)
        ax.grid(alpha=0.16,linewidth=0.5)
        ax.tick_params(direction='in',which='both')

    # All 15 entries, in support/order colors, are now to the RIGHT.
    legend_ax.legend(
        handles,labels,loc='center left',bbox_to_anchor=(0.12,0.5),
        ncol=1,frameon=False,fontsize=8.0,handlelength=1.38,
        handletextpad=.4,columnspacing=.65,labelspacing=.07,
        borderaxespad=0,
    )

    # Final geometry: stretch both panels horizontally.
    # Keep the pulse panel's left edge and the legend fixed.
    fig.canvas.draw()

    for ax, shift, extra_width in (
        (ax1, 0.0164041995, 0.108),
        (ax2, 0.1408083990, 0.116),
    ):
        pos = ax.get_position()
        ax.set_box_aspect(None)
        ax.set_position([
            pos.x0 + shift,
            pos.y0,
            pos.width + extra_width,
            pos.height,
        ])

    # Move the legend farther right without changing its styling.
    legend_pos = legend_ax.get_position()
    legend_ax.set_position([
        legend_pos.x0 + 0.1698083990,
        legend_pos.y0,
        legend_pos.width,
        legend_pos.height,
    ])

    # Bring both y-axis labels closer to their respective axes.
    # Preserve the emphasized target sample in the legend only.
    for handle, label in zip(legend_ax.get_legend().get_lines(), labels):
        if label.endswith(' target'):
            handle.set_linewidth(3.15)

    # Consistent y-axis label placement close to the windows.
    ax1.yaxis.set_label_coords(-0.12 - 0.0164041995 / ax1.get_position().width, 0.5)
    ax2.yaxis.set_label_coords(-0.08 - 0.0164041995 / ax2.get_position().width, 0.5)

    output.parent.mkdir(parents=True,exist_ok=True)
    if not preview and output.exists():
        backup = output.with_name(output.stem+'.before_right_legend_'+
                  datetime.now().strftime('%Y%m%d_%H%M%S')+'.pdf')
        shutil.copy2(output,backup)
        print('BACKUP:',backup)
    fig.savefig(output, bbox_inches='tight', facecolor='white')
    fig.savefig(output.with_suffix('.png'),dpi=230,
                bbox_inches='tight',facecolor='white')
    plt.close(fig)
    print('WROTE:',output)



REPO = Path.cwd()
ROOT_MAIN = REPO / 'runs/firstorder-rwa-10us-bw3-50k-rabi075-basis20-3000'
ROOT_EXTRA = REPO / 'runs/firstorder-rwa-10us-bw3-50k-rabi075-basis20-extra1000'
MAIN_PREFIX = 'firstorder10bw3k50rabi075basis20pub3000'
EXTRA_PREFIX = 'firstorder10bw3k50rabi075basis20extra1000'
EXTRA_GATES = ('XZIZ','XIZZ')
GATES = dict(zip(DIAGONALS + NOND, ('ABC','ABD','ACD','ABCD')*2))
EXPECTED_SHA = '3b6a8ac8d5faeb35836b019e48ef8afbfe156e4fd0cdaba6e800bd61d036f5e2'
SEEDS = tuple(range(11,511))
GATE_ORDER = DIAGONALS + NOND
EXPECTED = {(g,s) for g in GATE_ORDER for s in SEEDS}
NUM = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
HEADER = re.compile(r'CAMPAIGN gate=(\w+) seed=(\d+)')
STATUS = re.compile(r'^\s*run status\s*:\s*(\w+)', re.M|re.I)
FINAL = re.compile(r'^\s*local[- ]Z fidelity[^:\n]*:\s*('+NUM+r')',re.M|re.I)
RECORD = re.compile(r'\[record\]\s+eval=\s*(\d+).*?->\s*('+NUM+r')\s*\|\s*F=('+NUM+r')')
END = re.compile(r'Best Result:.*?in\s+(\d+)\s+evaluations\.')
SUPPORT = ('A','B','C','D','AB','AC','AD','BC','BD','CD','ABC','ABD','ACD','BCD','ABCD')
TOL = 2e-7


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def phase_candidates(obj, context=''):
    """Use explicit terminal phase fields, not target phases or carrier offsets."""
    found = []
    if isinstance(obj, dict):
        for k,v in obj.items():
            p = context + '.' + str(k)
            if k in ('terminal_supports','terminal_phases','terminal_interaction_phases','final_supports','final_phases') and isinstance(v,dict) and 'A' in v:
                if isinstance(v['A'],(int,float)):
                    found.append((p+'.A',float(v['A'])))
            if k in ('phi_A','phiA','terminal_phi_A','final_phi_A') and isinstance(v,(int,float)):
                found.append((p,float(v)))
            if isinstance(v,dict):
                found.extend(phase_candidates(v,p))
    return found


def unique_phase(candidates, path):
    require(bool(candidates), f'No terminal electron phase found in {path}')
    v = candidates[0][1]
    require(np.isfinite(v) and all(abs(x-v)<1e-8 for _,x in candidates),
            f'Conflicting/nonfinite terminal phase fields in {path}: {candidates}')
    return v, candidates[0][0]


def directory(g,s):
    return (ROOT_EXTRA if g in EXTRA_GATES else ROOT_MAIN)/g.lower()/f'seed_{s:04d}'/GATES[g]


def read_phase(path, eval_last, objective_last, fidelity):
    mpath = path/'metrics.json'
    doc = json.loads(mpath.read_text())
    field = '.metrics.terminal_supports.A'
    gate=path.parent.parent.name.upper(); seed=int(path.parent.name.split('_')[-1])
    require(doc.get('gate')==gate and doc.get('target_support')==GATES[gate], f'Wrong physical target: {mpath}')
    cfg=doc['publication_config']
    for key,v in {'seed':seed,'duration_us':10.,'bins':361,'basis_vectors':20,'max_rabi_mhz':.75,'bandwidth_min_mhz':.1,'bandwidth_max_mhz':3.,'max_eval_total':50000,'objective_backend':'general','final_only_propagation':True,'use_phase_unwrap':False,'use_periodic_distance':False,'use_fidelity_stop':False}.items():
        require(cfg.get(key)==v,f'Configuration mismatch {key}: {mpath}')
    try:
        value = float(doc['metrics']['terminal_supports']['A'])
        saved_f = float(doc['metrics']['local_z_corrected_process_fidelity'])
        require(abs(saved_f-fidelity)<TOL, f'Final metrics/log fidelity mismatch: {mpath}')
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f'Missing/invalid final phase {field} in {mpath}') from exc
    require(np.isfinite(value), f'Nonfinite final phase in {mpath}: {value}')
    return value, field


def campaign_logs():
    # The smoke prefix ends in "smoke", so it cannot match the production glob.
    return sorted((REPO/'slurm_logs').glob(MAIN_PREFIX+'_*.out')) + sorted((REPO/'slurm_logs').glob(EXTRA_PREFIX+'_*.out'))


def verify_log_family(log,g):
    prefix=EXTRA_PREFIX if g in EXTRA_GATES else MAIN_PREFIX
    require(log.name.startswith(prefix+'_'),f'Gate in wrong campaign: {log}: {g}')


def scan():
    rows={g:[] for g in GATE_ORDER}
    histories={g:{} for g in GATE_ORDER}
    seen=set()
    logs=campaign_logs()
    require(len(logs)==4000,f'Expected 4000 campaign logs, found {len(logs)}')
    for i,log in enumerate(logs,1):
        content=log.read_text(errors='replace')
        h=HEADER.search(content[:8192]); status=STATUS.findall(content); final=FINAL.findall(content)
        require(h and status and status[-1].lower()=='complete' and final,f'Invalid final log: {log}')
        g,s=h.group(1).upper(),int(h.group(2)); key=g,s
        verify_log_family(log,g)
        require(key in EXPECTED and key not in seen,f'Unexpected/duplicate {key}: {log}')
        seen.add(key)
        F=float(final[-1]); require(0<=F<=1,f'Invalid F in {log}')
        a=np.array(RECORD.findall(content),dtype=float)
        require(a.ndim==2 and a.shape[0]>0 and a.shape[1]==3,f'No record history: {log}')
        x=a[:,0].astype(int); f=a[:,2]; j=a[:,1]
        require(np.all(np.diff(x)>0) and x[0]>=0 and x[-1]<=50000 and np.all((f>=0)&(f<=1)),f'Invalid history: {log}')
        require(abs(f[-1]-F)<2e-8,f'History endpoint/final F mismatch: {log}: {f[-1]} != {F}')
        ends=END.findall(content)
        require(bool(ends),f'No final evaluation count: {log}')
        stop=int(ends[-1]); require(x[-1]<=stop<=50000,f'Invalid termination evaluation: {log}')
        phi,field=read_phase(directory(g,s),int(x[-1]),float(j[-1]),F)
        require(np.isfinite(phi),f'Invalid phase: {log}')
        rows[g].append(dict(gate=g,seed=s,F_corr=F,phi_A=phi,phase_field=field,record_eval=int(x[-1]),stop_eval=stop,objective=float(j[-1]),state='complete'))
        # The last recorded incumbent persists until this run actually terminates.
        if stop>x[-1]:
            x=np.append(x,stop);f=np.append(f,F)
        histories[g][s]=(x,f)
        if i%250==0: print(f'Validated {i}/4000 runs',flush=True)
    require(seen==EXPECTED,'Missing gate/seed pairs')
    for g in GATE_ORDER: rows[g].sort(key=lambda r:r['seed'])
    return rows,histories
