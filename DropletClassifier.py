import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
import os

class Classifier:
    # constructor
    def __init__(self,src_path):
        self.__src_img=cv2.imread(src_path)

    # find_all_files_of_same_type
    def __readAllFile(self,path, out_type=-1):
        # store_all_file_names_and_types
        file_dict = {}
        # traverse_all_files_in_path
        all_file = os.listdir(path)
        # classify_by_file_extension
        for file in all_file:
            key = file.split('.')[-1]
            value = file_dict.get(key, [])
            value.append(file)
            file_dict[key] = value
        # decide_output_based_on_input
        if out_type == -1:
            return file_dict
        else:
            return file_dict.get(out_type, [])

    # compute_histogram_values
    def __histCaculate(self,droplet):
        histb = cv2.calcHist([droplet], [0], None, [256], [0, 255])
        histg = cv2.calcHist([droplet], [1], None, [256], [0, 255])
        histr = cv2.calcHist([droplet], [2], None, [256], [0, 255])
        # for i in range(0, 20):
        #     histb[i][0] = 0
        #     histg[i][0] = 0
        #     histr[i][0] = 0
        hist = []
        n = 5
        argsort_b =np.argsort(histb, axis=0)[::-1, :]
        argsort_g =np.argsort(histg, axis=0)[::-1, :]
        argsort_r =np.argsort(histr, axis=0)[::-1, :]
        bValue = np.mean(argsort_b[:n, :], axis=0)[0]
        gValue = np.mean(argsort_g[:n, :], axis=0)[0]
        rValue = np.mean(argsort_r[:n, :], axis=0)[0]
        all = (bValue**2 + gValue**2 + rValue**2)**0.5
        # n = 1
        # all = droplet.shape[0] * droplet.shape[1]
        # for i in range(n):
        #     b, g, r = 0, 0, 0
        #     for j in range(int(i * 256.0 / n), int((i + 1) * 256.0 / n)):
        #         b += histb[j][0] * j
        #         g += histg[j][0] * j
        #         r += histr[j][0] * j
        #     # print(b, allb, b / allb)
        #     hist.append(b / all)
        #     hist.append(g / all)
        #     hist.append(r / all)
        hist = [bValue / all, gValue / all, rValue / all]
        # print(hist)
        # hist=(np.where(histb==np.max(histb))[0][0],np.where(histg==np.max(histg))[0][0],np.where(histr==np.max(histr))[0][0])

        # plt.plot(histb, color="b")
        # plt.plot(histg, color="g")
        # plt.plot(histr, color="r")

        return hist

    # classify_using_kmeans_clustering
    def __kSort(self,rgbs):
        data = np.array(rgbs)
        data = data.reshape((len(data), 3))
        x = data[:, 0]
        y = data[:, 1]
        z = data[:, 2]
        print(len(data))
        # draw_scatter_plot
        fig = plt.figure()
        ax = Axes3D(fig)
        ax.scatter(x, y, z)

        # add_axes_order_z_y_x
        ax.set_zlabel('Z', fontdict={'size': 15, 'color': 'red'})
        ax.set_ylabel('Y', fontdict={'size': 15, 'color': 'red'})
        ax.set_xlabel('X', fontdict={'size': 15, 'color': 'red'})
        # plt.show()
        # kmeans = KMeans(max_iter = 30000, n_clusters=8, algorithm='elkan')
        kmeans = GaussianMixture(n_components=8)
        res = kmeans.fit(data)
        # print(kmeans.means_)
        self.__clusters = kmeans.means_
        # self.__clusters=kmeans.cluster_centers_
        print('cluster_centers:', '\n', self.__clusters)
        return kmeans
        # data = np.array(rgbs)
        # data = data.reshape((len(data), -1))
        # print(len(data))

        # kmeans = KMeans(max_iter = 30000, n_clusters=8, algorithm='elkan')
        # # model = GaussianMixture(n_components=8)
        # res = kmeans.fit(data)
        # # res = model.fit(data)
        # print('cluster_centers:', '\n', kmeans.cluster_centers_)
        # self.__clusters=kmeans.cluster_centers_
        # return kmeans

    # analyze_single_image
    def single(self,img):
        results = []
        nucleus = 9
        hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
        droplets = img.copy()
        hue, sat, val = cv2.split(hsv)
        while (True):
            binary = cv2.inRange(sat, 70, 255)
            # find_contours
            contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                x, y, w, h = cv2.boundingRect(cnt)
                # draw_all_shapes
                # img=cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),1)

                '''# contour_area_limit
                if area<30:
                    print('area')
                    continue
                '''

                # rectangle_area_limit
                if w * h < (img.shape[0] * img.shape[1] * 0.07) or w * h > (img.shape[0] * img.shape[1] * 0.26):
                    # print('size')
                    continue

                # aspect_ratio_limit
                if w / h > 1.2 or h / w > 1.2:
                    # print('scale')
                    continue

                # center_alignment
                if abs(y + h / 2 - img.shape[0] / 2) > 10:
                    continue

                # store_all_results
                results.append((int(x + 0.1465 * w), int(y + 0.1465 * h), int(0.707 * w), int(0.707 * h)))
                # results.append((int(x + 0.4 * w), int(y + 0.4 * h), int(0.2 * w), int(0.2 * h)))
                # results.append((x, y, w, h))
                # draw_all_valid_rectangles
                # img=cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),1)
                # draw_target_circles
                # img=cv2.circle(img,(int(x+w/2),int(y+h/2)),int(min(w/2,h/2))-2,(255,0,0),1)
            if len(results) != 0 or nucleus < 3:
                break
            nucleus = nucleus - 2

        # display_intermediate_images
        # cv2.imshow('binary',binary)
        # cv2.imshow('img',img)
        # perform_rgb_statistics
        for result in results:
            x, y, w, h = result
            droplet = droplets[y:y + h, x:x + w]
            # histogram_processing
            hist = self.__histCaculate(droplet)
            if hist == -1:
                continue
            # exclude_blank_droplets
            # if hist[0]>142 and hist[1]<158 and hist[1]>139 and hist[1]<155 and hist[2]>138 and hist[2]<151:
            # return -1
            # print(hist)
            # plt.show()
            return hist

        # cv2.waitKey(0)
        return -1

    # scan_all_segmented_files
    def scan(self, droplets):
        droplets_dict={}
        rgbs = []
        belong = {}
        nones = []
        for col, droplet in enumerate(droplets):
            for row,droplet_small in enumerate(droplet):
                [x, y, w, h, area] = droplet_small
                img = self.__src_img[y:y + h, x:x + w]
                hist = self.single(img)
                jpg=str(col)+'_'+str(row)
                if hist == -1:
                    nones.append(jpg)
                    continue
                else:
                    rgbs.append(hist)
                belong[jpg] = hist
        droplets_dict['none']=nones
        print('fetch_color_completed')
        # perform_kmeans_clustering
        kmeans = self.__kSort(rgbs)
        for jpg in belong:
            hist = belong[jpg]
            droplet_type = kmeans.predict([hist])[0]

            droplet_type_dict=droplets_dict.get(droplet_type,[])
            droplet_type_dict.append(jpg)
            droplets_dict[droplet_type]=droplet_type_dict

        # merge_none_category
        # min_num=10000
        # min_index=None
        # for droplet_type in droplets_dict:
        #     if len(droplets_dict[droplet_type])<min_num:
        #         min_index=droplet_type
        # droplets_dict['none'].extend(droplets_dict[min_index])
        # del droplets_dict[min_index]
        print('color_classification_completed')
        self.__droplets_dict=droplets_dict

    def __CheckExist(self, hsv, contours, index):
        areaValue = 0
        for cnt in contours:
            # fit_rectangle
            rect = cv2.boundingRect(cnt)
            [x, y, w, h] = rect
            # area=w*h
            area = cv2.contourArea(cnt)
            # print("w / h:", w / h)
            # print("h / w:", h / w)
            if w / h > 1.3 or h / w > 1.3:
                areaValue += area
                continue
            # print("x + w / 2:", x + w / 2)
            # print("img.shape[1] / 2:", hsv.shape[1] / 2)
            # if x + w / 2 > img.shape[1] / 2:
            #     continue
            # print("area / (w * h):", area / (w * h))
            # print("w * h:", w * h)
            # print("img.shape[0] * img.shape[1] * 0.1:", hsv.shape[0] * hsv.shape[1] * 0.1)
            if not (area / (w * h) > 0.65 and w * h > hsv.shape[0] * hsv.shape[1] * 0.08):
                areaValue += area
                continue
            # cv2.rectangle(hsv, (int(x), int(y)), (int(x + w), int(y + h)),(0,0,255), 4)
            # print('area:',area)
            # print('img.shape[0]*img.shape[1]*0.25:',hsv.shape[0]*hsv.shape[1]*0.3)
            hist = 0
            hsv = cv2.cvtColor(hsv, cv2.COLOR_BGR2HSV)
            for row in range(y, y + h):
                for col in range(x, x + w):
                    hist += hsv[row, col][2]
            hist = hist / (w * h)
            # hist = cv2.calcHist([hsv[y:y + h, x:x + w]], [2], None, [256], [0, 255])
            # hist = np.mean(hist, axis=0)[0]
            return hist
        if areaValue > hsv.shape[0] * hsv.shape[1] * 0.08:
            return -2
        return -1

    def DetachSingle(self, imgRed, imgGreen, imgBlue):
        imgList = [imgBlue, imgGreen, imgRed]
        nameList = ['Red', 'Green', 'Blue', 'Yellow', 'Pink', 'cyan', 'purple', 'organge']
        valueList = [0, 0, 0]
        for i, img in enumerate(imgList):
            # obtain_mask
            higher = [10, 10, 10]
            higher[i] = 255
            lower = [0, 0, 0]
            lower[i] = 20
            higher = np.array(higher)
            lower = np.array(lower)
            mask = cv2.inRange(img, lower, higher)
            # find_contours
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            hist = self.__CheckExist(img, contours, i)
            if hist == -2:
                return [-1, -1, -1]
            valueList[i] = hist
        return valueList
            
    def DetachScan(self, droplets, redImg, greenImg, blueImg):
        droplets_dict={}
        rgbs = []
        belong = {}
        nones = []
        for col, droplet in enumerate(droplets):
            for row,droplet_small in enumerate(droplet):
                [x, y, w, h, area] = droplet_small
                c_redImg = redImg[y:y + h, x:x + w]
                c_greenImg = greenImg[y:y + h, x:x + w]
                c_blueImg = blueImg[y:y + h, x:x + w]
                hist = self.DetachSingle(c_redImg, c_greenImg, c_blueImg)
                jpg=str(col)+'_'+str(row)
                if hist == [-1, -1, -1]:
                    nones.append(jpg)
                    continue
                if hist[0] != -1 and hist[1] != -1 and hist[2] != -1:
                    nones.append(jpg)
                    continue
                rgbs.append(hist)
                belong[jpg] = hist
        droplets_dict['none']=nones

        print('fetch_color_completed')
        # perform_kmeans_clustering
        kmeans = self.__kSort(rgbs)
        for jpg in belong:
            hist = belong[jpg]
            droplet_type = kmeans.predict([hist])[0]

            droplet_type_dict=droplets_dict.get(droplet_type,[])
            droplet_type_dict.append(jpg)
            droplets_dict[droplet_type]=droplet_type_dict
        print('color_classification_completed')
        self.__droplets_dict=droplets_dict

    # retrieve_droplets_dictionary
    def getDropletsDict(self):
        return self.__droplets_dict

    # set_droplets_dictionary
    def setDropletsDict(self,droplets_dict):
        self.__droplets_dict=droplets_dict

    # record_full_image
    def cut(self,droplets,droplets_dict,save_path):
        for droplet_type in droplets_dict:
            # create_folder
            os.mkdir(save_path+str(droplet_type))
            droplet_type_dict=droplets_dict[droplet_type]
            for jpg in droplet_type_dict:
                # split
                col,row=jpg.split('_')
                [x, y, w, h, area]=droplets[int(col)][int(row)]
                img = self.__src_img[y:y + h, x:x + w]
                cv2.imwrite(save_path+str(droplet_type)+'/'+jpg+'.jpg',img)

    # get_color
    def getColor(self):
        colors={}
        for i,color in enumerate(self.__clusters):
            b,g,r=color
            if b < 0:
                b = 0
            if g < 0:
                g = 0
            if r < 0:
                r = 0
            colors[i]=(b,g,r)
        return colors

    # get_cluster_centers
    def getClusters(self):
        return self.__clusters
