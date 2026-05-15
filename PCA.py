import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from matplotlib.patches import Patch

# Load data

cls = pd.read_csv("data/class.tsv",sep="\t",header=None)
cls.columns = ["lab"]
exp = pd.read_csv("data/filtered.tsv.gz",sep="\t",index_col=0,compression="gzip")
mp = pd.read_csv("data/columns.tsv.gz",sep="\t",header=None,comment="#",skiprows=1,compression="gzip")
mp = mp[[0,4]]
mp.columns = ["gid","gname"]
print("Class shape :",cls.shape)
print("Expression shape :",exp.shape)

# Gene IDs

xid = mp[mp["gname"]=="XBP1"]["gid"].values[0]
gid = mp[mp["gname"]=="GATA3"]["gid"].values[0]
print("XBP1 ID :",xid)
print("GATA3 ID:",gid)

# Gene expression values

x = exp[str(xid).rjust(len(exp.columns[0]))].values
g = exp[str(gid).rjust(len(exp.columns[0]))].values
lab = cls["lab"].values
clr = ["red" if i==1 else "black" for i in lab]

# Figure 1a

plt.figure(figsize=(6,6))
plt.scatter(g,x,c=clr,marker="s",s=28,alpha=0.8)
plt.xlabel("GATA3",fontsize=13,fontstyle="italic")
plt.ylabel("XBP1",fontsize=13,fontstyle="italic")
plt.title("Figure 1a")
leg = [
    Patch(facecolor="red",label="ER+"),
    Patch(facecolor="black",label="ER-")
]
plt.legend(handles=leg)
plt.tight_layout()
plt.savefig("Figure_1a.png",dpi=150)
plt.show()

# PCA

sc = StandardScaler()
X = sc.fit_transform(exp.values)
pca = PCA(n_components=2)
Xp = pca.fit_transform(X)
pc1 = Xp[:,0]
pc2 = Xp[:,1]
print("PC1 variance :",pca.explained_variance_ratio_[0]*100)
print("PC2 variance :",pca.explained_variance_ratio_[1]*100)

# Figure 1c

fig,ax = plt.subplots(figsize=(7,4))
neg = np.where(lab==0)[0]
pos = np.where(lab==1)[0]
# all samples
ax.scatter(pc1,np.ones(len(pc1))*2,c=clr,marker="s",s=25)
# ER-
ax.scatter(pc1[neg],np.ones(len(neg))*1,c="black",marker="s",s=25)
# ER+
ax.scatter(pc1[pos],np.zeros(len(pos)),c="red",marker="s",s=25)
ax.set_yticks([0,1,2])
ax.set_yticklabels(["ER+","ER-","All"])
ax.set_xlabel("Projection onto PC1")
ax.set_title("Figure 1c")
for y in [0,1,2]:
    ax.axhline(y=y,color="gray",linewidth=0.5)
plt.tight_layout()
plt.savefig("Figure_1c.png",dpi=150)
plt.show()

# PCA Scatter

plt.figure(figsize=(6,6))
plt.scatter(pc1,pc2,c=clr,marker="s",s=28)
plt.xlabel("Projection onto PC1")
plt.ylabel("Projection onto PC2")
plt.title("PCA Projection")
plt.tight_layout()
plt.savefig("PCA_Projection.png",dpi=150)
plt.show()