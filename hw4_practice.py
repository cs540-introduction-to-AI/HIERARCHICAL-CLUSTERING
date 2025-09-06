import csv
import numpy as np
from collections import OrderedDict
def load_data(filepath):
    with open(filepath,newline='') as countries:
        listStore=(list)(csv.DictReader(countries,delimiter=',',quotechar=' '))
        i=0
        for row in listStore:
            k=list(row.keys())
            del row[k[0]]
            listStore[i]=row
            i+=1
    return listStore

def calc_features(row):
    list1=[]
    elements=list(row.keys())
    print(elements)
    for i in range(6):
        print(row[elements[i+1]])
        list1.append((float)(row[elements[i+1]]))#use when we have removed first empty key
    # list1.append((float)(row[elements[i+2]]))
    # use this when we have not removed the first empty key 
       
    convert=np.array(list1,dtype='f8')
    print(convert.dtype)
    print(convert.shape)
    return convert
    
if __name__=="__main__":
    data=load_data("C:/Users/varda/OneDrive/Documents/COLLEGE COURSEWORK/cs-540-projects/cs 540/assignments/hw4/countries.csv")
    print(type(data))
    calc_features(data[0])

