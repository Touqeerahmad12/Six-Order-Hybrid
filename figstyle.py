import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt, numpy as np, json
mpl.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix',
 'font.size':7.5,'axes.labelsize':8,'axes.titlesize':8,'legend.fontsize':6.6,'xtick.labelsize':7,'ytick.labelsize':7,
 'axes.linewidth':0.6,'lines.linewidth':1.1,'lines.markersize':3.2,'grid.linewidth':0.35,'grid.color':'#d9d9d9','axes.grid':True,
 'axes.axisbelow':True,'xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.minor.width':0.4,'ytick.minor.width':0.4,
 'savefig.bbox':'tight','savefig.pad_inches':0.03,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
 'legend.frameon':False,'figure.dpi':150})
D='/home/claude/work/data/'; F='/home/claude/work/figs/'
# fixed entity colours (categorical order: blue, orange, green, magenta, violet, red, gray)
C=dict(GBS6='#7a3db8',DC='#2a78d6',DCr='#2a78d6',DC0='#6250d6',RK4='#eb6834',RK6='#e34948',BDF6='#008300',DOP853='#eb6834',RK45='#e34948',
       Radau='#008300',BDF='#d55181',LSODA='#7a7a7a',ref='#555555')
MK=dict(GBS6='X',DC='o',DCr='o',DC0='s',RK4='^',RK6='v',BDF6='D',DOP853='^',RK45='v',Radau='D',BDF='P',LSODA='X')
LS=dict(GBS6='-',DC='-',DCr='-',DC0='--',RK4='-',RK6='-',BDF6='-',DOP853='-',RK45='--',Radau='-',BDF='--',LSODA=':')
def lab(ax,s,x=0.02,y=0.96):
    ax.text(x,y,s,transform=ax.transAxes,fontsize=8,fontweight='bold',va='top',ha='left')
def slope_line(ax,x0,y0,p,x1,txt=None,**kw):
    xs=np.array([x0,x1]); ys=y0*(xs/x0)**p; ax.loglog(xs,ys,color='#888888',lw=0.7,ls=':',**kw)
    if txt: ax.text(xs[-1],ys[-1],txt,fontsize=6.3,color='#555555',va='bottom',ha='left')
def save(fig,name):
    fig.savefig(F+name+'.pdf'); plt.close(fig); print('saved',name)
