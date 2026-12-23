import json,ast
from pathlib import Path
root=Path("experiments/EXP-DSQ/artifacts").resolve()
assert root==Path("/home/user/projects/SoftStairs-QAT/experiments/EXP-DSQ/artifacts")
import argparse
parser=argparse.ArgumentParser()
parser.add_argument("--reg1", choices=["2","4"])
reg=parser.parse_args().reg1
bits=reg or "4"
tag="reg1-" if reg else ""
caption=f"{bits} бита" + ("   /   reg1" if reg else "")
selection="лучшая эпоха по Val FQ" if reg else "15 эпох"
alphas=["0","0.0625","0.125","0.25","0.5","1"]
def completed(folder, pattern):
    candidates=[d for d in folder.glob(pattern) if (d/"run.json").is_file() and json.loads((d/"run.json").read_text())["status"]=="completed"]
    if len(candidates)!=1:
        raise ValueError((pattern,candidates))
    return candidates[0]
base=completed(Path("experiments/BL/artifacts"),f"deit-s16-food101-{tag}exp-baseline-b{bits}-seed0-*")
keep=[base]+[completed(root,f"deit-s16-food101-{tag}dsq-temp-alpha-{a}-b{bits}-seed0-*") for a in alphas]
def rows(p):
    return list(map(json.loads,(p/"metrics.jsonl").read_text().splitlines()))
for p in keep:
    assert (p/"split.json").read_bytes()==(base/"split.json").read_bytes()
    assert len(rows(p))==15 and (p/"test.json").is_file()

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
runs={n:pd.DataFrame(rows(p))[list(cols)].rename(columns=cols) for n,p in zip(names,keep)}
def read_results(name,scale,version,agg_func):
    return runs[name]
suffix="_reg1" if reg else ""
prefix=root/f"deit_s16_food101_alpha_ablation_b{bits}_seed0{suffix}"
png=prefix.with_suffix(".png")
pdf=prefix.with_suffix(".pdf")
from matplotlib.lines import Line2D
import numpy as np
colors=dict(zip(names,["#1f3048","#359e85","#ec7945","#708bc4","#d65a99","#80ac34","#d6a00a"]))
def dynamics(selected):
    plot_comparison(*selected,scale="epoch",metric="val_acc",agg_func="last",suffixes=[f" ({n})" for n in selected])
    fig=plt.gcf()
    fig.subplots_adjust(left=.07,right=.97,top=.88,bottom=.06,wspace=.18,hspace=.22)
    fig.suptitle(f"Food-101   /   DeiT-S/16   /   {caption}   /   seed 0",fontsize=22,y=.98)
    fig.legend(handles=[Line2D([],[],color=colors[n],lw=3,label=n) for n in selected],loc="upper center",bbox_to_anchor=(.5,.955),ncol=7,fontsize=15,frameon=False)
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
png_tmp=prefix.with_suffix(".pending.png")
pdf_tmp=prefix.with_suffix(".pending.pdf")
with PdfPages(pdf_tmp) as book:
    fig=dynamics(names)
    fig.savefig(png_tmp,dpi=150)
    book.savefig(fig)
    plt.close(fig)
    fig=plt.figure(figsize=(14,7))
    ax=fig.subplots()
    fig.subplots_adjust(top=.80,bottom=.12,left=.1,right=.98)
    fig.suptitle("Точность на тесте до и после fake_quantize()",fontsize=20,y=.97,weight="bold")
    fig.text(.5,.90,f"Food-101   /   DeiT-S/16   /   {caption}   /   {selection}   /   seed 0",ha="center",fontsize=12)

    tests=[json.loads((p/"test.json").read_text()) for p in keep]
    for key,dx,color,label in [("accuracy_ss",-.2,"#208a75","До fake_quantize()"),("accuracy_fake_quant",.2,"#d65d25","После fake_quantize()")]:
        values=[r[key] for r in tests]
        bars=ax.bar(np.arange(7)+dx, values, width=.38, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.2f}".replace(".",",") for v in values],padding=4,fontsize=11)
    ax.set(xticks=range(7),xticklabels=[n + chr(10) + "эп. " + str(t["selected_epoch"]) for n,t in zip(names,tests)] if reg else names,ylabel="Top-1, %")
    ax.margins(y=.14)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.005),ncol=2,frameon=False,fontsize=11)
    ax.xaxis.grid(False)
    book.savefig(fig)
    plt.close(fig)
    for name in names[1:]:
        fig=dynamics([names[0],name])
        book.savefig(fig)
        plt.close(fig)
    assert book.get_pagecount()==8
assert pdf_tmp.read_bytes().strip().endswith(b"%%EOF")
with Image.open(png_tmp) as im:
    im.verify()
png_tmp.replace(png)
pdf_tmp.replace(pdf)
print(png,pdf)
