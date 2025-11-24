import os
import cv2
import numpy as np
import pickle
import sys, getopt
import matplotlib.pyplot as plt
from computeDistances import computeDistances

# Defaults
dbSize = 500        # number of images in plant database
nPerCat = 50        # number of images in plant database for each category
nC = 10             # number of categories
nRetrieved = 50     # number of images to retrieve
loadFV = True       # flag to indicate if feature vector will be loaded

# Read command line args
myopts, args = getopt.getopt(sys.argv[1:], "r:th")

# parsing command line args
for o, a in myopts:
    if o == '-r':
        nRetrieved = int(a)
        if (nRetrieved > dbSize):
            print("Error: Number of retrieved images exceeds size of database!")
            sys.exit()
    elif o == '-t':           # extract features before evaluating
        cont = input('Caution! Do you wish to continue with feature extraction? (y/n): ')
        if (cont == 'y'):
            exec(open("featureExtraction.py").read())
            loadFV = False
            print('Done extracting')
        else:
            print("\nCommand aborted. Start over again.")
            sys.exit()
    elif o == '-h':
        print("\nUsage: %s -r numRetrieved    # to specify number of retrieved images" % sys.argv[0])
        print("\n       %s -t         # to enable feature extraction before evaluation" % sys.argv[0])
        print(" ")
        sys.exit()
    else:
        print(' ')

# Load pickled features
base = pickle.load(open("base.pkl", "rb"))
print('Baseline features loaded!')

tfidf = pickle.load(open("tfidf.pkl", "rb"))
print('TF-IDF features loaded!')

bow = pickle.load(open("bow.pkl", "rb"))
print('BoW features loaded!')

print('All features loaded!')
print("")

# EDIT THIS TO YOUR OWN PATH IF DIFFERENT
dbpath = 'C:\\Users\\jahnavi\\Documents\\plantdb'

# these labels are the class assigned to the actual plant names
labels = ('C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10')

featvect = []  # empty list for holding features
FEtime = np.zeros(dbSize)

# find all pairwise distances
D_base = computeDistances(base)
D_tfidf = computeDistances(tfidf)
D_bow = computeDistances(bow)

# *** Evaluation ----------------------------------------------------------
avg_prec = np.zeros(dbSize)

# =======================================================
# Baseline
# =======================================================
for c in range(nC):
    for i in range(nPerCat):
        idx = (c * nPerCat) + i
        nearest_idx = np.argsort(D_base[idx, :])
        retrievedCats = np.uint8(np.floor((nearest_idx[1:nRetrieved + 1]) / nPerCat))
        hits = (retrievedCats == np.floor(idx / nPerCat))
        if np.sum(hits) != 0:
            avg_prec[idx] = np.sum(hits * np.cumsum(hits) / (np.arange(nRetrieved) + 1)) / np.sum(hits)
        else:
            avg_prec[idx] = 0.0

mean_avg_prec = np.mean(avg_prec)
mean_avg_prec_perCat = np.mean(avg_prec.reshape(nC, nPerCat), axis=1)
recall = np.sum(hits) / nPerCat

print('================================')
print('             Baseline')
print('================================')
print('Mean Average Precision, MAP@%d: %.4f' % (nRetrieved, mean_avg_prec))
print('Recall Rate@%d: \t\t%.4f' % (nRetrieved, recall))

plt.figure("Baseline")
x = np.arange(nC) + 0.5
plt.xticks(x, list(labels))
plt.xlim([0, 10]), plt.ylim([0, 1])
markerline, stemlines, baseline = plt.stem(x, mean_avg_prec_perCat, '-.')
plt.grid(True)
plt.xlabel('Plant species'), plt.ylabel('MAP per species')
print("")

# =======================================================
# BoW
# =======================================================
for c in range(nC):
    for i in range(nPerCat):
        idx = (c * nPerCat) + i
        nearest_idx = np.argsort(D_bow[idx, :])
        retrievedCats = np.uint8(np.floor((nearest_idx[1:nRetrieved + 1]) / nPerCat))
        hits = (retrievedCats == np.floor(idx / nPerCat))
        if np.sum(hits) != 0:
            avg_prec[idx] = np.sum(hits * np.cumsum(hits) / (np.arange(nRetrieved) + 1)) / np.sum(hits)
        else:
            avg_prec[idx] = 0.0

mean_avg_prec = np.mean(avg_prec)
mean_avg_prec_perCat = np.mean(avg_prec.reshape(nC, nPerCat), axis=1)
recall = np.sum(hits) / nPerCat

print('================================')
print('             BoW')
print('================================')
print('Mean Average Precision, MAP@%d: %.4f' % (nRetrieved, mean_avg_prec))
print('Recall Rate@%d: \t\t%.4f' % (nRetrieved, recall))

plt.figure("BoW")
x = np.arange(nC) + 0.5
plt.xticks(x, list(labels))
plt.xlim([0, 10]), plt.ylim([0, 1])
markerline, stemlines, bow = plt.stem(x, mean_avg_prec_perCat, '-.')
plt.grid(True)
plt.xlabel('Plant species'), plt.ylabel('MAP per species')
print("")

# =======================================================
# TF-IDF
# =======================================================
for c in range(nC):
    for i in range(nPerCat):
        idx = (c * nPerCat) + i
        nearest_idx = np.argsort(D_tfidf[idx, :])
        retrievedCats = np.uint8(np.floor((nearest_idx[1:nRetrieved + 1]) / nPerCat))
        hits = (retrievedCats == np.floor(idx / nPerCat))
        if np.sum(hits) != 0:
            avg_prec[idx] = np.sum(hits * np.cumsum(hits) / (np.arange(nRetrieved) + 1)) / np.sum(hits)
        else:
            avg_prec[idx] = 0.0

mean_avg_prec = np.mean(avg_prec)
mean_avg_prec_perCat = np.mean(avg_prec.reshape(nC, nPerCat), axis=1)
recall = np.sum(hits) / nPerCat

print('================================')
print('             TF-IDF')
print('================================')
print('Mean Average Precision, MAP@%d: %.4f' % (nRetrieved, mean_avg_prec))
print('Recall Rate@%d: \t\t%.4f' % (nRetrieved, recall))

plt.figure("TF-IDF")
x = np.arange(nC) + 0.5
plt.xticks(x, list(labels))
plt.xlim([0, 10]), plt.ylim([0, 1])
markerline, stemlines, tfidf_plt = plt.stem(x, mean_avg_prec_perCat, '-.')
plt.grid(True)
plt.xlabel('Plant species'), plt.ylabel('MAP per species')
plt.show()
