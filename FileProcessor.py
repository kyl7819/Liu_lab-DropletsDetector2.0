import openpyxl
import os
import numpy as np

class FileProcessor:
    # constructor
    def __init__(self,excel_path):
        self.__path=excel_path    # store_location_of_excel_file
        # create_if_not_exists_otherwise_load
        if os.path.exists(self.__path)==False:
            self.__wb=openpyxl.Workbook()
            self.__sheet = self.__wb.active
            self.__sheet.title='all'
            self.__wb.create_sheet('clusters')
            self.__wb.create_sheet('result')
            self.__sheet.append(['column_row','color','is_blink','x1','y1','w1','h1','x2','y2','w2','h2'])
            for i in range(0,200):
                for j in range(0,50):
                    n=i*50+j+2
                    self.__sheet.cell(n, 1).value=str(i)+'_'+str(j)
            self.__wb.save(self.__path)
        else:
            self.__wb=openpyxl.load_workbook(self.__path)
            self.__sheet = self.__wb['all']

    # write_location_info
    def __writeLocation(self,row,col,index,location):
        n = col * 50 + row + 1 + 1
        [x,y,w,h,area]=location
        box=[x,y,w,h]
        for i,key in enumerate(box):
            self.__sheet.cell(n, i+4+index*4).value = key

    # write_color_info
    def __writeColor(self,row,col,color):
        n = col * 50 + row + 1 + 1
        self.__sheet.cell(n, 2).value = color

    # write_blink_info
    def __writeBlink(self,row,col,is_blink):
        n=col*50+row+1+1
        self.__sheet.cell(n, 3).value=is_blink

    # write_blink_detection
    def writeBlink(self,blink_list,none_list):
        for blink in blink_list:
            col,row=blink.split('_')
            self.__writeBlink(int(row),int(col),1)
        for none in none_list:
            col,row=none.split('_')
            self.__writeBlink(int(row),int(col),0)
        self.__wb.save(self.__path)

    # write_color_classification
    def writeColor(self,droplets_dict):
        for droplet_type in droplets_dict:
            droplet_type_dict = droplets_dict[droplet_type]
            for jpg in droplet_type_dict:
                # split
                col, row = jpg.split('_')
                self.__writeColor(int(row),int(col),droplet_type)
        self.__wb.save(self.__path)

    # write_segmentation_info
    def writeLocation(self,droplets,index):
        for col, droplet in enumerate(droplets):
            for row,droplet_small in enumerate(droplet):
                self.__writeLocation(int(row),int(col),index,droplet_small)
        self.__wb.save(self.__path)

    # write_cluster_centers
    def writeClusters(self,clusters):
        self.__sheet = self.__wb['clusters']
        self.__sheet.append(['color', 'b', 'g','r'])
        for i,color in enumerate(clusters):
            b, g, r = color
            self.__sheet.append([i, b, g, r])
        self.__sheet = self.__wb['all']
        self.__wb.save(self.__path)

    # read_info
    def readInformation(self,is_color):
        droplets_dict={}
        blink_list=[]
        none_list=[]
        droplets1=[]
        droplet1=[]
        droplets2 = []
        droplet2 = []
        colors={}
        for row in self.__sheet.iter_rows(min_row=2):
            # assign_values
            droplet_type=row[1].value
            is_blink=row[2].value
            adroplet1 = [row[3].value, row[4].value, row[5].value, row[6].value,row[5].value*row[6].value]
            adroplet2 = [row[7].value, row[8].value, row[9].value, row[10].value,row[9].value*row[10].value]
            # color_classification
            droplet_type_dict=droplets_dict.get(droplet_type,[])
            droplet_type_dict.append(row[0].value)
            droplets_dict[droplet_type]=droplet_type_dict
            # fluorescence_detection
            if is_blink:
                blink_list.append(row[0].value)
            else:
                none_list.append(row[0].value)
            # assemble_droplets_into_grid
            droplet1.append(adroplet1)
            droplet2.append(adroplet2)
            if len(droplet1)==50:
                droplet1 = np.array(droplet1)
                droplet2 = np.array(droplet2)
                droplets1.append(droplet1)
                droplets2.append(droplet2)
                droplet1 = []
                droplet2 = []

        if is_color:
            self.__sheet = self.__wb['clusters']
            for row in self.__sheet.iter_rows(min_row=2):
                colors[row[0].value]=(row[1].value,row[2].value,row[3].value)
            self.__sheet = self.__wb['all']

        return droplets1,droplets2,droplets_dict,blink_list,none_list,colors

    # generate_results
    def doResult(self):
        droplets1, droplets2, droplets_dict, blink_list, none_list, colors = self.readInformation(0)
        self.__sheet = self.__wb['result']
        self.__sheet.append(['color', 'total_count', 'positive_count'])

        for droplet_type in droplets_dict:
            if droplet_type=='none':
                continue
            all_num=len(droplets_dict[droplet_type])
            print('category'+str(droplet_type)+'total_count_is：',all_num)
            blink_num=0
            for jpg in droplets_dict[droplet_type]:
                if jpg in blink_list:
                    blink_num+=1
            print('category' + str(droplet_type) + 'positive_count_is：', blink_num)
            self.__sheet.append([droplet_type, all_num, blink_num])
        self.__sheet.append(['none', len(droplets_dict['none']), '/'])
        print('total_count_of_none_category_is：', len(droplets_dict['none']))

        self.__sheet = self.__wb['all']
        self.__wb.save(self.__path)
