import os
import cv2
import numpy as np
import pickle
import sys, getopt
import matplotlib.pyplot as plt
from scipy.cluster.vq import vq
from computeFeatures import computeFeatures, computeFeatures_baseline
from computeDistances import computeDistances

# ---------------- AUTO-DETECT DB PATH ----------------
dbpath = os.path.join(os.getcwd(), "plantdb", "train")

labels = ('C1','C2','C3','C4','C5','C6','C7','C8','C9','C10')

precision_bow = []
precision_tfidf = []
precision_base = []
recall_bow = []
recall_tfidf = []
recall_base = []

myopts, args = getopt.getopt(sys.argv[1:], "d:q:h")

queryfile = None

for o, a in myopts:
    if o == "-d":
        queryfile = os.path.join(dbpath, a + ".jpg")
        gt_idx = int((int(a)-1) / 50)

    elif o == "-q":
        queryfile = a

        # FIX – extract label correctly
        fname = os.path.basename(queryfile)
        gt = fname.split("_")[0]   # e.g., C1_001.jpg → C1

        if gt not in labels:
            print("Error: Label", gt, "not in class labels", labels)
            sys.exit()

        gt_idx = labels.index(gt)

    elif o == "-h":
        print("Usage:")
        print(" python queryEval.py -d 1")
        print(" python queryEval.py -q C1_001.jpg")
        sys.exit()

# ---------------- DEFAULT QUERY (if none given) ----------------
if queryfile is None:
    queryfile = os.path.join(dbpath, "C1_001.jpg")
    gt_idx = 0
    print("No query specified. Using default image: C1_001.jpg")

# ---------------- CHECK FILE ----------------
if not os.path.isfile(queryfile):
    print("Error: Query file does not exist →", queryfile)
    sys.exit()

# ---------------------------------------------------------------
#                       READ QUERY IMAGE
# ---------------------------------------------------------------
img = cv2.imread(queryfile)
query_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.figure("Query Image")
plt.imshow(query_img), plt.title("Query image: %s" % labels[gt_idx])
plt.xticks([]), plt.yticks([])

# ---------------------------------------------------------------
#                       BAG OF WORDS
# ---------------------------------------------------------------
fv = pickle.load(open("bow.pkl", "rb"))
print("BoW features loaded")

newfeat = computeFeatures(query_img)
codebook = pickle.load(open("codebook.pkl", "rb"))
code, distortion = vq(newfeat, codebook)

k = codebook.shape[0]
bow_hist, _ = np.histogram(code, k, density=True)
newfeat = bow_hist

fv = np.insert(fv, 0, newfeat, axis=0)
D = computeDistances(fv)

nRetrieved = 50
nearest_idx = np.argsort(D[0, :])
retrievedCats = np.uint8(np.floor((nearest_idx[1:nRetrieved+1]-1)/50))
retrievedCurve = np.uint8(np.floor((nearest_idx[1:501]-1)/50))

hits_q = (retrievedCats == gt_idx)

avg_prec_q = (
    np.sum(hits_q * np.cumsum(hits_q) / (np.arange(nRetrieved) + 1)) / np.sum(hits_q)
    if np.sum(hits_q) else 0
)

recall = np.sum(hits_q) / 50

print("================================")
print("           Bag-of-word")
print("================================")
print("Average Precision: %.4f" % avg_prec_q)
print("Recall: %.4f" % recall)
