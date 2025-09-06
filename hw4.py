import csv# importing csv library to open csv files and use dictreader method to create a dictionary out of every row of the csv file
import numpy as np# import numpy to create numpy arrays as well as convert lists to numpy arrays of different dtypes
import math
from numpy import linalg as NA
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sc
def load_data(filepath):# make a method called load_data and give it parameter of filepath
    with open(filepath,newline='') as readfile:# open filepath using open() method and give it some variable name like readfile to be used in the method later
        reader=csv.DictReader(readfile,delimiter=',',quotechar=' ')# dictreader() method is used to convert each row of csv file to a dictionary and create a reader object
        reader=list(reader)# explicitly converting reader object to a list as specified in the assignment
        #if we have to remove the first key(empty) then add the below lines as well
        i=0# for each of the N rows in the csv file we remove the first column which doesn't have a name and is actually for indexing/numbernig of data entries
        for row in reader:
            k=list(row.keys())# get a list of all keys of a particular row(for each row this list of keys is same-this list of keys is the list of columns for the rows)
            del row[k[0]]# delete first column from this row we have entracted so again in next line we have to put this changed row back to its position into the list
            reader[i]=row# place updated one less column row back to the list of dictionary
            i=i+1#go to next row(dictionary) and remove first column from it as well
    return reader# return updated list of rows(dictionary) where each row has now one less column(first column is gone from each of the rows or dictionaries)
def calc_features(row):
    list1=[]# create a new list to store 6 values of 6 out of 7 columns given to us
    elements=list(row.keys())
    for i in range(6):# we take 3rd to 8th columns of the original dataset from csv file and convert them to floating value, then we store them into the resulting list
     #list1.append((float)(row[elements[i+2]]))#use when we have removed first empty key
     list1.append((float)(row[elements[i+1]])) # use this when we have not removed the first empty key 
    convert=np.array(list1,dtype='f8')# currently list was of LIST type but we need float64 type, so we use this np.array method to convert LIST to dtype float64 array
    return convert# return updated (6,) array of dtype float64( this is the numpy array we have just got by converting list to numpy array using np.array method)
def hac(features):
    n=len(features) #given n feature vectors-create an adjacency matrix for initial distances for them so we can use them in the future(DP concept)
    #we get table of size n*n
    collect=createAdjacencymatrix(features)# creating an adjacency matrix of size n*n from the N feature vectors(each of M features, where M=6 in our case)
    z=np.zeros((n-1,4))
    tracker=[]#not an np array
    for i in range(n):
        tracker.append(i)# this list contains numbering of all clusters from 0 till n-1(this is the initial numbering of clusters before starting the algorithm)
    clusters=[]#clusters is an array containing list of clusters(each list contains all the single nodes/points inside that cluster)
    for i in range(n-1):
        response=clustering_merging(clusters,tracker,collect,n)
        z[i][2]=response[2]
        z[i][1]=response[1]
        i1=(int)(z[i][1])
        z[i][0]=response[0]
        i0=(int)(z[i][0])
        #case 1-1 and 0 are both single points
        #case 2-1 and 0 are both clusters
        #case 3-1 and 0 are either
        listnew=[]
        if i1<n and i0<n:
            listnew.append(i0)
            listnew.append(i1)
            tracker[i1]=-1
            tracker[i0]=-1
            clusters.append(listnew)#Now clusters list contains this new cluster
        elif i1>=n and i0>=n:
            getcluster=clusters[i0-n]
            getcluster2=clusters[i1-n]
            for k in getcluster:
                listnew.append(k)
            for l in getcluster2:
                listnew.append(l)
            clusters.append(listnew)
        elif i0>=n:
            getcluster=clusters[i0-n]
            for k in getcluster:
                listnew.append(k)
            listnew.append(i1)
            clusters.append(listnew)
        else:
            getcluster=clusters[i1-n]
            for k in getcluster:
                listnew.append(k)
            listnew.append(i0)
            clusters.append(listnew)
        tracker.append(i+n)#Now tracker keeps a track of it
        tracker[i0]=-1
        tracker[i1]=-1
        z[i][3]=len(listnew)
    return np.array(z)
def clustering_merging(clusters,tracker,collect,n):
    min_dist=100000000000000
    index1=0
    index2=0
    for i in tracker:
        #tracker contains indexes
        if i!=-1:#checking if some cluster/point has already been merged or not
            for j in tracker:
                if j!=-1 and j!=i:#checking for distance between itself
                    #case 1:i and j clusters both are single points
                    #case 2:i and j are both clusters
                    #case 3:one of them is a single point
                    if i<n and j<n:
                        dist=collect[i][j]
                        if min_dist>dist:
                            min_dist=dist
                            index1=i if i<j else j
                            index2=j if i<j else i
                    elif i>=n and j>=n:
                        dist=distance_two_clusters(clusters[i-n],clusters[j-n],collect)
                        if min_dist>dist:
                            min_dist=dist
                            index1=i if i<j else j
                            index2=j if i<j else i
                    elif i>=n:
                        dist=distance_cluster_point(clusters[i-n],j,collect)
                        if min_dist>dist:
                            min_dist=dist
                            index1=j
                            index2=i
                    else:
                        dist=distance_cluster_point(clusters[j-n],i,collect)
                        if min_dist>dist:
                            min_dist=dist
                            index1=i
                            index2=j
    return index1,index2,min_dist
def distance_two_clusters(cluster1,cluster2,collect):
    #gives complete linkage distance between 2 clusters
    max=-1000000000000
    for index in cluster1:
        #Index is a point index in the cluster1
        for index2 in cluster2:
            #index2 is point index in cluster2
            #dist=eucleidian_method2(collect[index],collect[index2])
            dist=collect[index][index2]
            if(max<dist):
                max=dist
    return max#complete linkage distance
def distance_cluster_point(cluster1,point,collect):
    max=-1000000000000
    for index in cluster1:
        #point is an index
        #dist=eucleidian_method2(collect[index],point)
        dist=collect[index][point]
        if(max<dist):
                max=dist
    return max#complete linkage distance
def eucleidian_method1(vector1,vector2):
    return NA.norm(np.array(vector1)-np.array(vector2))# np.norm() method can find eucleidian distance between 2 numpy arrays-it does it for all corresponding columns
def createAdjacencymatrix(features):
    n=len(features)# we get length to get number of feature vectors(N can be number of feature vectors each having M features). We use len() function to get length
    collect=np.zeros((n,n))#diagonal values(distance with itself) are always 0-we have placed 0 at all the places in n^2 places and N diagonal values will remain 0
    for i in range(n):
        element=features[i]# get any feature vector, say at ith index and try to find its corresponding distance with every other feature vector available to us
        for j in range(i+1,n):
            element2=features[j]# get 2nd featue vector to find its distance with ith point( distance between i and j=distance between j and i, so we use j=i+1)
            #collect[i][j]=eucleidian_method1(element,element2)# this method uses python inbuilt function
            collect[i][j]=eucleidian_method2(element,element2)# this is actual coded eucleidian function which gets distance between 2 points on a coordinate system
        for k in range(0,i):
            collect[i][k]=collect[k][i]# because distance between i and j is same as j and i, after doing for loop we also set up remaining values of j from 0 till i
    return collect# return adjacency list after whole nested for loop is completed-the diagonal values in this list are still 0 as they are distance(i,i)=0
def eucleidian_method2(vector1,vector2):
    sum=0# this sum variable keeps track of growing eucleidian sum which is (value1-value2)^2: it does this sum for 6 different columns
    for i in range(len(vector1)):# we get each of the 6 values of 6 columns for both te vectors and get corresponding eucleidian distance for each of these 6 values
        sum+=math.pow(vector1[i]-vector2[i],2)# when we get these 6 different eucleidian sums, we add them to get a large total eucleidian sum
    return math.sqrt(sum)# return square root of the large eucleidian sum of 6 different columns which we calculated using above for loop
def fig_hac(Z,names):
    fig=plt.figure()
    sc.dendrogram(Z,labels=names,leaf_rotation=90)
    fig.tight_layout()
    return fig
def normalize_features(features):
    m=np.mean(features,axis=0)
    sd=np.std(features,axis=0)
    for i in features:
        for j in range(6):
            i[j]=(i[j]-m[j])/(sd[j])
    return features
if __name__=="__main__":
    data = load_data("C:/Users/varda/OneDrive/Documents/COLLEGE COURSEWORK/cs-540-projects/cs 540/assignments/hw4/countries.csv")
    country_names = [row["Country"] for row in data]
    features = [calc_features(row) for row in data]
    features_normalized = normalize_features(features)
    n = 170
    Z_raw = hac(features[:n])
    Z_normalized = hac(features_normalized[:n])
    fig = fig_hac(Z_raw, country_names[:n])
    plt.show()

