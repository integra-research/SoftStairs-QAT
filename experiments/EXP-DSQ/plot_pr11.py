"""Plot completed pr11-ema15 runs from the project root."""
import ast, json
from pathlib import Path
from tempfile import TemporaryDirectory
root=Path(__file__).resolve().parent/"artifacts"
alphas=["0","0.0625","0.125","0.25","0.5","1"]
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

sns.set_style("whitegrid")
sns.set_palette("Set2")
nb=json.loads(Path("experiments/CV/inception_stl10.ipynb").read_text())
for c in nb["cells"]:
    source="".join(c["source"])
    if "def plot_dynamics(" in source or "def plot_comparison(" in source:
        for node in ast.parse(source).body:
            if isinstance(node,ast.FunctionDef) and node.name in ("plot_dynamics","plot_comparison"):
                exec(compile(ast.Module(body=[node],type_ignores=[]),"inception_stl10.ipynb","exec"))
cols={"epoch":"epoch","train_loss":"loss/train","validation_loss_ss":"loss/val_ss","validation_loss_fake_quant":"loss/val_fq","train_accuracy":"mtr/train_acc","accuracy_ss":"mtr/val_acc_ss","accuracy_fake_quant":"mtr/val_acc_fq","effective_temperature":"quantizer_t","rounding":"epoch_end/rounding_error","clamping":"epoch_end/clamping_error","total":"epoch_end/total_error","out_of_range":"epoch_end/out_of_range"}
names=["SoftStairs"]+["α = "+a.replace(".",",") for a in alphas]
def read_results(name,scale,version,agg_func):
    return runs[name]
from matplotlib.lines import Line2D
import numpy as np
colors=dict(zip(names,["#1f3048","#359e85","#ec7945","#708bc4","#d65a99","#80ac34","#d6a00a"]))
def dynamics(selected):
    plot_comparison(*selected,scale="epoch",metric="val_acc",agg_func="last",suffixes=[f" ({n})" for n in selected])
    fig=plt.gcf()
    fig.subplots_adjust(left=.07,right=.97,top=.88,bottom=.06,wspace=.18,hspace=.22)
    fig.suptitle(f"Food-101   /   DeiT-S/16   /   {caption}   /   seed 42",fontsize=22,y=.98)
    fig.legend(handles=[Line2D([],[],color=colors[n],lw=3,label=n) for n in selected],loc="upper center",bbox_to_anchor=(.5,.955),ncol=7,fontsize=15,frameon=False)
    fig.text(.5,.91,note,ha="center",fontsize=15,color="#34465c")
    formats=[
      [("loss/train",":","Обучение"),("loss/val_ss","-","До fake_quantize()"),("loss/val_fq","--","После fake_quantize()")],
      [("mtr/val_acc_ss","-","До fake_quantize()"),("mtr/val_acc_fq","--","После fake_quantize()")],
      [("quantizer_t","-","Общее расписание EXP")],
      [("epoch_end/rounding_error","-","Округление"),("epoch_end/clamping_error",":","Отсечение"),("epoch_end/total_error","--","Суммарная ошибка"),("epoch_end/out_of_range","-.","Доля вне диапазона")]]
    for ax,styles,ylabel in zip(fig.axes,formats,["Loss","Top-1 на валидации, %","Температура","Ошибка / доля весов"]):
        assert len(ax.lines)==len(styles)*len(selected)
        for i,line in enumerate(ax.lines):
            name=selected[i//len(styles)]
            key,style,label=styles[i%len(styles)]
            np.testing.assert_allclose(line.get_ydata(),runs[name][key])
            line.set(color=colors[name],ls=style,lw=2.7 if name=="SoftStairs" else 2,zorder=4 if name=="SoftStairs" else 3)
        ax.set(xlim=(1,15),xticks=range(1,16),ylabel=ylabel,xlabel="epoch")
        ax.tick_params(labelsize=12)
        ax.title.set_fontsize(18)
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
        ax.legend(handles=[Line2D([],[],color="#1f3048",ls=style,lw=2.5,label=label) for key,style,label in styles],fontsize=13,loc="best",framealpha=.95)
    return fig

import math
details = {}
epochs = np.arange(1,16)

def validate(d, rows, meta):
    batches = iter((d/"batch_metrics.jsonl").read_text().splitlines())
    snapshots = (d/"weight_stats.jsonl").read_text().splitlines()
    assert len(snapshots)==15
    bit, alpha = meta["bits"], meta["alpha"]
    lo, hi = -(2**(bit-1)), 2**(bit-1)-1
    result = []
    for epoch,(r,line) in enumerate(zip(rows,snapshots),1):
        loss = hits = 0.
        for i in range(1,2842):
            b=json.loads(next(batches))
            n=16 if i<2841 else 10
            assert (b["epoch"],b["batch"])==(epoch,i)
            loss += b["loss"]*n
            hits += b["accuracy"]*n
        assert b["step"]==711*epoch
        assert math.isclose(loss/45450,r["train_loss"],abs_tol=1e-8)
        assert math.isclose(hits/45450,r["train_accuracy"],abs_tol=1e-8)
        assert math.isclose(r["hard_train_accuracy"]-r["accuracy_fake_quant"],r["hard_gap_pp"],abs_tol=1e-8)
        assert math.isclose(r["total"],r["rounding"]+r["clamping"],abs_tol=1e-7)
        w=json.loads(line)
        o=w["overall"]
        assert w["epoch"]==epoch and len(w["layers"])==50
        assert w["final_bounds"]==[lo,hi]
        assert math.isclose(w["temperature"],r["effective_temperature"],abs_tol=1e-7)
        bounds=np.array([lo,hi])*(1+(alpha or 0)*w["temperature"])
        np.testing.assert_allclose(w["current_bounds"],bounds)
        if alpha is not None:
            np.testing.assert_allclose([r["lower_bound"],r["upper_bound"]],bounds)
            for key,field in zip(["below_current","above_current","below_final","above_final"],
                    ["fraction_below_lower","fraction_above_upper","fraction_below_final","fraction_above_final"]):
                assert math.isclose(o[key],r[field],abs_tol=1e-7)
        assert len(o["fake_quant_counts"])==2**bit
        assert sum(o["fake_quant_counts"])==o["count"]==sum(l["count"] for l in w["layers"].values())
        np.testing.assert_array_equal(o["fake_quant_counts"],np.sum([l["fake_quant_counts"] for l in w["layers"].values()],axis=0))
        for key in ["raw","scaled"]:
            h=o[key]
            assert sum(h["histogram"])+h["overflow"]+h["underflow"]==o["count"]
        result.append(o)
    assert next(batches,None) is None
    return pd.DataFrame(rows),result,w["raw_edges"],w["scaled_edges"],w["code_labels"]

def panel(title,subtitle):
    fig,ax=plt.subplots(2,2,figsize=(16,10.5))
    fig.subplots_adjust(left=.075,right=.975,bottom=.08,top=.84,wspace=.21,hspace=.37)
    fig.suptitle("DeiT-S/16   /   Food-101   •   "+title,fontsize=21,weight="bold",y=.975)
    fig.text(.5,.902,subtitle,ha="center",fontsize=13,color="#354968")
    return fig,ax.flat

def labels(ax,title,ylabel,xlabel="Эпоха"):
    ax.set_title(title,fontsize=16,pad=10)
    ax.set_xlabel(xlabel,fontsize=12)
    ax.set_ylabel(ylabel,fontsize=12)
    if xlabel=="Эпоха":
        ax.set(xticks=epochs,xlim=(.8,15.2))
    ax.legend(fontsize=10,framealpha=.95)
    ax.grid(color="#e0e5eb",lw=.8)

def export(fig,filename):
    fig.savefig(target/filename,dpi=160)
    plt.close(fig)

def pair(bit,name):
    base,stats,*_=details[bit,names[0]]
    dsq,weights,*_=details[bit,name]
    c=colors[name]
    eq=base[["accuracy_ss","accuracy_fake_quant"]].equals(dsq[["accuracy_ss","accuracy_fake_quant"]])
    gap=dsq.accuracy_fake_quant.iloc[-1]-base.accuracy_fake_quant.iloc[-1]
    sub="Точность до и после квантования совпадает с SoftStairs на всех 15 эпохах." if eq else f"Разница после fake_quantize() на эпохе 15   {gap:+.3f} п.п.".replace(".",",").replace("п,п,","п.п.")
    fig,ax=panel(f"W{bit}   /   DSQ {name} и SoftStairs",sub)
    for frame,label,color,m in [(base,"SoftStairs",colors[names[0]],"o"),(dsq,"DSQ",c,"x")]:
        for key,style,suffix in [("accuracy_ss","-","до"),("accuracy_fake_quant","--","после")]:
            ax[0].plot(epochs,frame[key],ls=style,lw=2,marker=m,ms=6,mfc="white",color=color,label=f"{label} • {suffix}")
        ax[1].plot(epochs,frame.hard_gap_pp,color=color,marker=m,mfc="white",lw=2,label=label)
    labels(ax[0],"Валидация до и после fake_quantize()","Top-1, %")
    labels(ax[1],"Обучение минус валидация после fake_quantize()","Разница Top-1, п.п.")
    for key,label,color,style in [("final","Конечный диапазон","#203754","-"),("current","Текущий диапазон DSQ",c,"--")]:
        ax[2].plot(epochs,[100*(w["below_"+key]+w["above_"+key]) for w in weights],color=color,lw=2.3,ls=style,label=label)
    labels(ax[2],"Веса DSQ за границами до отсечения","Доля весов, %")
    ax[2].margins(y=.1)
    for key,label,style in [("accuracy_ss","До fake_quantize()","-"),("accuracy_fake_quant","После fake_quantize()","--")]:
        ax[3].plot(epochs,dsq[key]-base[key],label=label,ls=style,lw=2,color=c if style=="--" else "#203754")
    labels(ax[3],"DSQ минус SoftStairs на валидации","Разница Top-1, п.п.")
    export(fig,f"{stem}_w{bit}_alpha_{alphas[names.index(name)-1]}.png")

def distributions(bit):
    fig,ax=panel(f"W{bit}   /   Распределение весов","Эпоха 15   •   Все 50 квантуемых слоёв   •   Контуры совпадающих распределений накладываются")
    for n in names:
        _,series,raw,scaled,codes=details[bit,n]
        w=series[-1]
        for j,(key,edges) in enumerate([("raw",raw),("scaled",scaled)]):
            ax[j].stairs(100*np.array(w[key]["histogram"])/w["count"],edges,color=colors[n],lw=2,label=n)
        ax[2].plot(codes,100*np.array(w["fake_quant_counts"])/w["count"],color=colors[n],marker="o",ms=4,label=n)
        ax[3].plot(epochs,[100*(o["above_final"]+o["below_final"]) for o in series],color=colors[n],label=n,lw=2)
    labels(ax[0],"Исходные веса в интервале [−0,25; 0,25]","Доля весов в интервале, %","Вес")
    labels(ax[1],"Масштабированные веса до отсечения","Доля весов в интервале, %","Координата кода")
    labels(ax[2],"Использование кодов после fake_quantize()","Доля весов, %","Код")
    ax[2].set_xticks(codes)
    labels(ax[3],"Веса за конечными границами до отсечения","Доля весов, %")
    for j in range(4):
        ax[j].legend(fontsize=9,ncol=2,framealpha=.95)
    export(fig,f"{stem}_w{bit}_weights.png")


def load_series(bits):
    frames={}
    for path in root.glob(f"pr11-ema15-*-b{bits}-seed42-*/run.json"):
        meta=json.loads(path.read_text())
        if meta["status"]!="completed" or meta["smoke"]:
            continue
        assert meta["bits"]==bits and meta["seed"]==42 and meta["epochs"]==15
        name=names[([None]+list(map(float,alphas))).index(meta["alpha"])]
        assert name not in frames
        d=path.parent
        rows=[json.loads(line) for line in (d/"metrics.jsonl").read_text().splitlines()]
        assert [r["epoch"] for r in rows]==list(range(1,16))
        assert rows[-1]==json.loads((d/"endpoint.json").read_text())
        assert (d/"split.json").read_bytes()==split
        details[bits,name]=validate(d,rows,meta)
        frames[name]=pd.DataFrame(rows)[list(cols)].rename(columns=cols)
        assert np.isfinite(frames[name]).all().all()
    assert set(frames)==set(names)
    same=[n for n in names[1:] if frames[n].equals(frames[names[0]])]
    selected=[n for n in names if n not in same]
    note="С SoftStairs на всех 15 эпохах совпадают DSQ при α = "+" · ".join(n[4:] for n in same)
    return frames,selected,note

split=next(root.glob("pr11-ema15-softstairs-b2-seed42-*/split.json")).read_bytes()
data={b:load_series(b) for b in (2,4)}
stem="pr11-ema15_deit_s16_food101"
with TemporaryDirectory(dir=root) as tmp:
    target=Path(tmp)
    fig,axes=plt.subplots(2,2,figsize=(18,11))
    fig.subplots_adjust(left=.075,right=.975,bottom=.09,top=.81,hspace=.38,wspace=.16)
    fig.suptitle("DeiT-S/16   /   Food-101     •     DSQ и SoftStairs",fontsize=23,y=.975)
    fig.legend(handles=[Line2D([],[],color=colors[n],lw=3,label=n if i==0 else "DSQ "+n) for i,n in enumerate(names[:3])],
               loc="upper center",bbox_to_anchor=(.5,.94),ncol=3,fontsize=15,frameon=False)
    fig.text(.5,.862,"При α ≥ 0,125 точность DSQ совпадает с SoftStairs на всех эпохах. Для 2 бит совпадает и α = 0,0625.",ha="center",fontsize=14)
    for col,b in enumerate((2,4)):
        frames,sel,_=data[b]
        for row,(key,title) in enumerate([("mtr/val_acc_ss","До"),("mtr/val_acc_fq","После")]):
            ax=axes[row,col]
            base=frames["SoftStairs"][key]
            assert all(frames[n][key].equals(base) for n in names[(2 if b==2 else 3):])
            for i,n in enumerate(sel):
                diff=frames[n][key]-base
                ax.plot(range(1,16),diff,color=colors[n],lw=2.3,marker=[None,"o","s"][i],ms=5)
            ax.set(xticks=range(1,16),xlim=(.8,15.2),xlabel="Эпоха",ylabel="Разница Top-1 с SoftStairs, п.п.")
            ax.set_title(f"{b} бита   /   {title} fake_quantize()",fontsize=17,pad=12)
            ax.tick_params(labelsize=12)
            ax.margins(y=.16)
    fig.savefig(target/(stem+"_delta.png"),dpi=160)
    plt.close(fig)
    for bits in (2,4):
        runs,sel,note=data[bits]
        caption=f"{bits} бита"
        fig=dynamics(sel)
        fig.savefig(target/f"{stem}_w{bits}.png",dpi=150)
        plt.close(fig)
        print(bits,sel,note)
        distributions(bits)
        for n in names[1:]:
            pair(bits,n)
    navy,green,orange="#203754","#168673","#d65a23"
    fig,axes=plt.subplots(2,2,figsize=(16,10.8),gridspec_kw={"height_ratios":[1.25,1]})
    fig.subplots_adjust(left=.072,right=.975,bottom=.15,top=.785,wspace=.18,hspace=.41)
    fig.suptitle("DSQ и SoftStairs   /   DeiT-S/16 на Food-101",fontsize=24,weight="bold",y=.982,color=navy)
    fig.text(.5,.91,"Валидация   •   15 эпох   •   seed 42   •   pr11-ema15",ha="center",fontsize=14)
    fig.legend(handles=[Line2D([],[],color=c,lw=3,ls=ls,label=l) for c,ls,l in [(navy,"-","SoftStairs"),(green,"-","DSQ α = 0"),(orange,"-","DSQ α = 0,0625"),("#586576","-","До fake_quantize()"),("#586576","--","После fake_quantize()")]],loc="upper center",bbox_to_anchor=(.5,.893),ncol=5,fontsize=13,frameon=False)
    for col,b in enumerate((2,4)):
        top,bot=axes[:,col]
        base=np.array(data[b][0][names[0]][['mtr/val_acc_ss','mtr/val_acc_fq']])
        x=np.arange(1,16)
        for i,a in enumerate(alphas[:b//2+1]):
            y=np.array(data[b][0][names[i]][['mtr/val_acc_ss','mtr/val_acc_fq']])
            for j,style in enumerate(["-","--"]):
                top.plot(x,y[:,j],ls=style,lw=2.6 if i==0 else 1.8,color=[navy,green,orange][i],zorder=5-i,alpha=.89)
                if i:
                    bot.plot(x,(y-base)[:,j],ls=style,lw=2,color=[navy,green,orange][i],marker=["o","s"][j],ms=4.5)
        bot.axhline(0,color=navy,lw=1.8,zorder=1)
        for ax,title,label in [(top,"Точность на валидации","Top-1, %"),(bot,"Разница с SoftStairs","Δ Top-1, п.п.")]:
            ax.set(xlim=(.8,15.2),xticks=x)
            ax.set_xlabel("Эпоха",fontsize=12)
            ax.set_ylabel(label,fontsize=12)
            ax.set_title(f"W{b}    /    {title}",fontsize=17,pad=12,color=navy)
            ax.tick_params(labelsize=11)
            ax.grid(color="#e0e5eb",lw=.8)
            ax.margins(y=.1)
        best=max(names[1:],key=lambda n:data[b][0][n]["mtr/val_acc_fq"].iloc[-1])
        score=data[b][0][best]["mtr/val_acc_fq"].iloc[-1]
        result=f"SoftStairs   {base[-1,1]:.2f} %     •     DSQ {best}   {score:.2f} %".replace(".",",")
        fig.text([.28,.77][col],.063,result,fontsize=14,weight="bold",color=navy,ha="center")
    fig.text(.5,.098,"Top-1 после fake_quantize() на 15-й эпохе",ha="center",fontsize=13)
    fig.text(.5,.017,"На всех эпохах обе кривые совпадают с SoftStairs для α = 0,125, 0,25, 0,5 и 1. В W2 совпадает также α = 0,0625.",fontsize=13,ha="center",color="#354968")
    export(fig,"DSQ_Food101_W2_W4.png")
    assert len(list(target.glob("*.png")))==18
    for p in target.glob("*.png"):
        with Image.open(p) as im:
            print(p.name,im.size)
            im.verify()
    for p in target.iterdir():
        p.replace(root/p.name)
