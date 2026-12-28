"""Render the protocol's A/B/C/D main panel with E/F as small insets."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype']=42
import matplotlib.pyplot as plt
import numpy as np

RUN=Path(__file__).resolve().parents[1]

def main():
    with np.load(RUN/'preselected_examples.npz',allow_pickle=False) as d:
        chip=d['images'][0,0]
        ident=d['ids'][0]
    fig=plt.figure(figsize=(7.1,5.0),layout='constrained')
    grid=fig.add_gridspec(2,3,width_ratios=[1,1,.64])
    plan=[(0,0,0,'A  Original'),(0,1,2,'C  Rounded gain'),(0,2,4,'E  Float gain'),
          (1,0,1,'B  Peripheral clutter'),(1,1,3,'D  Clutter + rounded gain'),
          (1,2,5,'F  Clutter + float gain')]
    for row,col,view,label in plan:
        ax=fig.add_subplot(grid[row,col])
        ax.imshow(chip[view],cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        ax.set(title=label,xticks=[],yticks=[])
        ax.title.set_fontsize(10)
    fig.suptitle(str(ident),fontsize=9)
    fig.savefig(RUN/'figures/fig1_paper.pdf')
    plt.close(fig)

if __name__=='__main__':
    main()
