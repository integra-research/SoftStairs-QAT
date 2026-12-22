"""Plot completed pr11-ema15 runs from the project root."""
import ast, json
from pathlib import Path
from tempfile import TemporaryDirectory
root=Path(__file__).resolve().parent/"artifacts"
alphas=["0","0.0625","0.125","0.25","0.5","1"]
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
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
    pdf=target/(stem+"_comparison.pdf")
    with PdfPages(pdf) as book:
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
        book.savefig(fig)
        plt.close(fig)
        for bits in (2,4):
            runs,sel,note=data[bits]
            caption=f"{bits} бита"
            fig=dynamics(sel)
            fig.savefig(target/f"{stem}_w{bits}.png",dpi=150)
            book.savefig(fig)
            plt.close(fig)
            print(bits,sel,note)
        assert book.get_pagecount()==3
    assert pdf.read_bytes().strip().endswith(b"%%EOF")
    for p in target.glob("*.png"):
        with Image.open(p) as im:
            print(p.name,im.size)
            im.verify()
    for p in target.iterdir():
        p.replace(root/p.name)
