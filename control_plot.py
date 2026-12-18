"""Generate a defense figure from the reported controls."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('results/controls.csv') as f:
    data={(r['split'],r['features']):float(r['macro_f1'])*100 for r in csv.DictReader(f)}
fig,ax=plt.subplots(figsize=(11,5.4),layout='constrained')
x=np.arange(4)
for offset,split,label,color in [(-.18,'same_text','Та же фраза','#06796E'),(.18,'speaker_text','Другая фраза','#CE572E')]:
    vals=[data[split,k] for k in ('both','C1','C1-3','C1-8')]
    bars=ax.bar(x+offset,vals,.34,label=label,color=color)
    ax.bar_label(bars,fmt='%.1f',padding=4,fontsize=13)
ax.set_xticks(x,['RMS и длина','C1','C1–C3','C1–C8'],fontsize=13)
ax.set_ylim(0,51)
ax.set_ylabel('Macro F1 по эмоциям, %',fontsize=13)
ax.set_title('Новые дикторы, 540 записей для обучения в каждом раунде',loc='left',fontsize=16,pad=14)
ax.spines[['top','right']].set_visible(False)
ax.legend(ncols=2,frameon=False,loc='upper left',fontsize=12)
fig.savefig('results/transfer.png',dpi=160)
