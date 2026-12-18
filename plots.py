"""Rebuild charts from the published CSV without running Mimi."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

scores = {(r['features'],r['task']):100*float(r['macro_f1'])
          for r in csv.DictReader(open('results/probes.csv'))}
tasks = ['emotion','phrase','speaker','intensity']
labels = ['Эмоция','Фраза','Диктор','Интенсивность']
colors = ['#04786F','#D75A36','#23549C','#8552A1']
single = [f'C{i}' for i in range(1,9)]
prefix = ['C1']+[f'C1-{i}' for i in range(2,9)]
def values(keys):
    return np.array([[scores[k,t] for t in tasks] for k in keys])
plt.rcParams.update({'font.size':13,'text.color':'#122941','axes.labelcolor':'#122941',
                     'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
v=values(single)
ax.imshow(v,cmap=LinearSegmentedColormap.from_list('teal',['#F1F7F9','#007D76','#123451']),vmin=0,vmax=100,aspect='auto')
ax.set_xticks(range(4),labels)
ax.xaxis.tick_top()
ax.set_yticks(range(8),single)
ax.tick_params(length=0,pad=10)
for (i,j),a in np.ndenumerate(v):
    ax.text(j,i,f'{a:.1f}',ha='center',va='center',color='white' if a>=43 else '#122941',weight='bold')
ax.set_title('Один кодбук Mimi, Macro F1 (%)',loc='left',pad=18,weight='bold')
fig.savefig('results/individual.png',dpi=180)
fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
for label,color,y in zip(labels,colors,values(prefix).T):
    ax.plot(range(1,9),y,marker='o',label=label,color=color,lw=2.5)
ax.set(xlabel='Число первых кодбуков',ylabel='Macro F1 (%)',ylim=(0,103),xticks=range(1,9))
ax.grid(axis='y',alpha=.2)
ax.legend(ncols=4,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
fig.savefig('results/cumulative.png',dpi=180)
fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
delta=values(['C1-8'])[0,0]-values(['without-'+k for k in single])[:,0]
bars=ax.bar(single,delta,color=['#04786F' if a>0 else '#D75A36' for a in delta])
ax.axhline(0,color='#122941',lw=.8)
ax.bar_label(bars,fmt='%+.2f',padding=5)
ax.margins(y=.18)
ax.set(xlabel='Исключённый кодбук',ylabel='Снижение Macro F1, п. п.')
ax.set_title('Распознавание эмоции без одного кодбука',loc='left',weight='bold')
fig.savefig('results/ablation.png',dpi=180)
