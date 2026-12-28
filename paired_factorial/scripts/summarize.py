"""Generate pooled and seed-specific tables, diagnostics and vector figures."""
import argparse
import csv
import json

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype']=42
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from audit import RUN
from paired_factorial import contrasts, paired_stats

FIG=RUN/'figures'
POLICIES=('main','box_union','smooth')
TERMS=('A','B','C','D','E','F','B-A','D-C','C-A','D-B','I_total','I_gain','I_round_given_gain')
INTERACTIONS=TERMS[-3:]
SEEDS=(1701,1702,1703)
N_BOOT=10000
BOOT_SEED=20270111

def estimates(path):
    with path.open() as f:
        return {(r['seed'],r['endpoint'],r['contrast']):tuple(float(r[k]) for k in ('estimate','ci025','ci975'))
                for r in csv.DictReader(f)}

def latex_table(dest,tabdict,colspec):
    with dest.open('w') as f:
        f.write('\\begin{tabular}{'+colspec+'}\n\\hline\n')
        for line in tabdict:
            f.write(' & '.join(line)+' \\\\ \n')
        f.write('\\hline\n\\end{tabular}\n')

def interval(t,d=2):
    v,lo,hi=t
    return f'{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]'

def figure1():
    with np.load(RUN/'preselected_examples.npz') as pack:
        values=pack['images'][0]
        ids=pack['ids']
    order=(0,2,4,1,3,5)
    names=('A Original','C Rounded gain','E Float gain','B Peripheral clutter','D Rounded gain + clutter','F Float gain + clutter')
    def make(x,ident):
        fig,ax=plt.subplots(2,3,figsize=(7.4,5.0),layout='constrained')
        for a,i,title in zip(ax.flatten(),order,names):
            a.imshow(x[i],cmap='gray',vmin=0,vmax=255,interpolation='nearest')
            a.set(title=title,xticks=[],yticks=[])
        fig.suptitle(ident,fontsize=9)
        return fig
    with PdfPages(FIG/'twelve_preselected_examples.pdf') as pdf:
        for i,(v,ident) in enumerate(zip(values,ids)):
            fig=make(v,ident)
            pdf.savefig(fig)
            if i==0:
                fig.savefig(FIG/'fig1_six_views.pdf')
            plt.close(fig)

def figure2(table):
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.3),layout='constrained')
    for ax,endpoint in zip(axes,('top1','margin')):
        for t,term in enumerate(INTERACTIONS):
            for i,seed in enumerate((*SEEDS,'all')):
                v,lo,hi=table[str(seed),endpoint,term]
                color='black' if seed=='all' else f'C{i}'
                ax.errorbar(v,t+(i-1.5)*.13,xerr=[[v-lo],[hi-v]],fmt='D' if seed=='all' else 'o',
                            color=color,capsize=2,label=str(seed) if t==0 else None)
        ax.axvline(0,color='0.6',linestyle='--',lw=.9)
        ax.set(yticks=range(3),yticklabels=['Total','Gain','Rounding | gain'],
               xlabel='Interaction (percentage points)' if endpoint=='top1' else 'Interaction (logits)')
    axes[-1].legend(fontsize=8)
    fig.savefig(FIG/'fig2_grouped_interactions.pdf')
    plt.close(fig)

def leave_one(path):
    with np.load(path) as p:
        d=p['logits']; y=p['labels']; groups=p['groups']
        n=len(y)
        correct=(d.argmax(-1)==y[None,None,:,None])
        true=d[:,:,np.arange(n),:,y].transpose(1,2,0,3)
        assert true.shape==(len(p['seeds']),len(p['draw_ids']),n,6)
        wrong=d.copy()
        wrong[:,:,np.arange(n),:,y]=-np.inf
        marg=true-wrong.max(-1)
    out={}
    for name,x in (('top1_pp',100*correct),('margin',marg)):
        per=contrasts(x.mean(axis=(0,1)))['I_total']
        results={g:float(per[groups!=g].mean()) for g in np.unique(groups)}
        out[name]={'min':min(results.values()),'max':max(results.values()),'by_left_out_group':results}
    return out

def view_summary():
    out={}
    for policy in POLICIES:
        with np.load(RUN/f'view_diagnostics_{policy}.npz') as p:
            e=p['events'].mean(0,dtype=np.float64)
            groups=p['groups']
            vals=np.column_stack([e[:,v,k,r]*100 for v in range(6) for k in range(2) for r in range(2)])
            ci=paired_stats(vals,groups,N_BOOT,BOOT_SEED).reshape(6,2,2,3)
            ed={v:{ev:{region:ci[j,k,r].tolist() for r,region in enumerate(p['regions'].tolist())}
                 for k,ev in enumerate(p['event_names'].tolist())} for j,v in enumerate('ABCDEF')}
            v=p['input_diagnostics']
            fd={key:{view:float(v[:,:,i,k].mean()) for i,view in enumerate('ABCDEF')}
                for k,key in enumerate(p['input_field_names'].tolist())}
            extrema={view:[float(v[:,:,i,0].min()),float(v[:,:,i,1].max())] for i,view in enumerate('ABCDEF')}
            out[policy]={'event_percent_intervals':ed,'mean_view_diagnostics':fd,'global_min_max':extrema}
    (RUN/'view_summary.json').write_text(json.dumps(out,indent=2)+'\n')

def vehicle():
    tabs={k:estimates(RUN/f'estimates_{k}.csv') for k in POLICIES}
    main=tabs['main']
    lines=[['Condition or contrast','Top-1 (\% or pp), 95\% CI','Margin, 95\% CI']]
    pretty={'I_total':'Total interaction','I_gain':'Gain interaction','I_round_given_gain':'Rounding interaction'}
    for t in TERMS:
        lines.append([pretty.get(t,t),interval(main['all','top1',t]),interval(main['all','margin',t],3)])
    latex_table(RUN/'table_I_vehicles.tex',lines,'lrr')
    lines=[['Protection and endpoint','Total interaction','Gain interaction','Rounding interaction']]
    mask_names={'main':'Center hard','box_union':'Center + expanded box','smooth':'Center with smoothed boundary'}
    for k,t in tabs.items():
        for endpoint,unit,digits in (('top1','pp',2),('margin','logits',3)):
            lines.append([f"{mask_names[k]} ({unit})",*[interval(t['all',endpoint,c],digits) for c in INTERACTIONS]])
    latex_table(RUN/'table_vehicle_sensitivity.tex',lines,'lrrr')
    (RUN/'leave_one_acquisition.json').write_text(json.dumps({k:leave_one(RUN/f'scores_{k}.npz') for k in POLICIES},indent=2)+'\n')
    for k in POLICIES:
        for seed in ('all',*map(str,SEEDS)):
            for endpoint in ('top1','margin'):
                v=[tabs[k][seed,endpoint,c][0] for c in INTERACTIONS]
                np.testing.assert_allclose(v[0],v[1]+v[2],atol=1e-10)
    view_summary()
    figure1()
    figure2(main)
    fig,ax=plt.subplots(figsize=(6.0,3.3),layout='constrained')
    for seed in SEEDS:
        z=np.genfromtxt(RUN/f'curve_{seed}.csv',delimiter=',',names=True)
        ax.plot(z['epoch'],z['train_online_top1']*100,label=str(seed))
    ax.set(xlabel='Epoch',ylabel='Training Top-1 (%)')
    ax.legend()
    fig.savefig(FIG/'training_curves.pdf')
    plt.close(fig)

def aircraft():
    tabs={k:estimates(RUN/f'aircraft_estimates_{k}.csv') for k in (150,188)}
    lines=[['Contrast','S150 Top-1: 95\% CI','S188 Top-1: 95\% CI','S150 margin: 95\% CI','S188 margin: 95\% CI']]
    pretty={'I_total':'Total interaction','I_gain':'Gain interaction','I_round_given_gain':'Rounding interaction'}
    for c in TERMS:
        lines.append([pretty.get(c,c),*[interval(tabs[k]['all','top1',c]) for k in tabs],
                      *[interval(tabs[k]['all','margin',c],3) for k in tabs]])
    latex_table(RUN/'table_II_aircraft.tex',lines,'lrrrr')
    extra={}
    for scale in tabs:
        with np.load(RUN/f'aircraft_extra_{scale}.npz') as z:
            corr=(z['logits'].argmax(-1)==z['labels'][None,:,None]).mean(0)*100
            summary=np.column_stack((corr,corr[:,1]-corr[:,0]))
            data=paired_stats(summary,z['groups'],N_BOOT,BOOT_SEED)
        extra[str(scale)]={condition:row.tolist() for condition,row in zip(('native','reassembled','reassembled_minus_native'),data)}
    (RUN/'aircraft_extra_controls.json').write_text(json.dumps(extra,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(6.0,3.5),layout='constrained')
    for j,(scale,t) in enumerate(tabs.items()):
        for i,c in enumerate(INTERACTIONS):
            v,lo,hi=t['all','top1',c]
            ax.errorbar(v,i+(j-.5)*.18,xerr=[[v-lo],[hi-v]],fmt='o',capsize=3,label=f'S{scale}' if i==0 else None,color=f'C{j}')
    ax.axvline(0,color='0.6',linestyle='--',lw=.9)
    ax.set(yticks=range(3),yticklabels=['Total','Gain','Rounding | gain'],xlabel='Top-1 interaction (pp)')
    ax.legend()
    fig.savefig(FIG/'fig_aircraft_interactions.pdf')
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('vehicle','aircraft'))
    {'vehicle':vehicle,'aircraft':aircraft}[p.parse_args().mode]()
