"""Reproduce the three figures and conditional actor bootstrap."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

navy,teal,orange='#122941','#00756D','#C84D25'
plt.rcParams.update({'font.size':12,'text.color':navy,'xtick.color':navy,'ytick.color':navy,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
def save(name):
    plt.savefig('results/'+name+'.png',dpi=160)
    plt.close()

names=['Нейтрально','Спокойствие','Радость','Грусть','Злость','Страх','Отвращение','Удивление']
with open('results/confusion.csv') as f:
    cm=np.array([r[1:] for r in list(csv.reader(f))[1:]],int)
assert cm.sum()==1440 and cm.trace()==695
pct=100*cm/cm.sum(1,keepdims=True)
fig,ax=plt.subplots(figsize=(11,8.4),layout='constrained')
ax.imshow(pct,aspect='auto',cmap=LinearSegmentedColormap.from_list('ink',['#F4F7FA','#83D0C5',teal,navy]),vmin=0,vmax=80)
ax.set_yticks(range(8),[f'{s}  ({n})' for s,n in zip(names,cm.sum(1))])
ax.set_xticks(range(8),names,rotation=35,ha='right')
ax.set_xlabel('Прогноз классификатора',labelpad=10)
ax.set_ylabel('Эмоция по разметке',labelpad=10)
ax.set_title('Ошибки классификации по C1–C3 на незнакомых дикторах',loc='left',pad=19,fontsize=16)
for (i,j),val in np.ndenumerate(pct):
    ax.text(j,i,f'{val:.1f}%\n{cm[i,j]} шт.' if val else '0',ha='center',va='center',
            fontsize=10.5,color='white' if val>44 else navy,weight='bold' if i==j else 'normal')
save('confusion')

def bars(labels,series,legend,title,filename,baseline=False):
    fig,ax=plt.subplots(figsize=(10.5,5.5),layout='constrained')
    for values,dx,label,c in zip(series,[-.18,.18],legend,[teal,orange]):
        rects=ax.bar(np.arange(len(labels))+dx,values,.335,label=label,color=c)
        ax.bar_label(rects,fmt='%.1f',padding=4)
    if baseline:
        ax.axhline(50,ls='--',color=navy,lw=1)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_ylim(0,105)
    ax.set_title(title,loc='left',fontsize=15,pad=14)
    ax.legend(ncols=2,loc='upper left',frameon=False)
    save(filename)

t=np.genfromtxt('results/token948.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
t=t[t['fixed26']>=0]
rates=[[100*t[col][(t['emotion']==2)==calm].mean() for col in ('hit','fixed21','fixed26')] for calm in (True,False)]
bars(['Исходная запись','RMS −21 dBFS','RMS −26 dBFS'],rates,['Спокойствие (24)','Другие эмоции (120)'],
     'Доля записей с токеном 948 из C1 на одних и тех же 144 клипах, %','token948')
rows=list(csv.DictReader(open('results/affect.csv')))
def score(axis,mode,name):
    return 100*next(float(r['accuracy']) for r in rows if (r['axis'],r['mode'],r['features'])==(axis,mode,name))
axes=['arousal','valence']
bars(['Та же пара\nC1–C3','Другая пара\nC1–C3','Та же пара\nC1–C8','Другая пара\nC1–C8','Другая пара\nRMS и длина'],
     [[score(a,m,n) for n in ('C1-3','C1-8','RMS_duration') for m in ('within','transfer') if n!='RMS_duration' or m=='transfer'] for a in axes],
     ['Активация (условная)','Валентность (условная)'],'Точность на новых дикторах, %. Пунктир показывает уровень угадывания','affect',True)
d=np.load('results/affect_predictions.npz')
actors=np.array([int(s[-2:]) for s in d['ids']])
ix=np.random.default_rng(42).integers(0,24,(10000,24))
with open('results/affect_ci.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['axis','features','metric','mean','low','high'])
    for a in axes:
        for n in ('C1-3','C1-8','RMS_duration'):
            scores=[]
            for mode in ('within','transfer'):
                hits=d[a+'_'+mode+'_'+n]==d[a]
                assert np.isclose(hits.mean()*100,score(a,mode,n))
                scores.append(np.array([hits[actors==j].mean() for j in range(1,25)]))
            for metric,v in [('transfer',scores[1]),('drop',scores[0]-scores[1])]:
                writer.writerow([a,n,metric,v.mean(),*np.quantile(v[ix].mean(1),[.025,.975])])
