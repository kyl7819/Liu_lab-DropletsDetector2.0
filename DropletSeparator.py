import cv2
import numpy as np
from sklearn.cluster import KMeans
import random

class Separator:
    # constructor
    def __init__(self):
        self.__ranColor()

    # set_image_path
    def setImg(self,src_path):
        # read_original_image
        self.__src_img=cv2.imread(src_path)
        # create_a_copy
        self.__draw_img=cv2.imread(src_path)

    # set_adaptive_parameters(block_size,C,droplet_area_range)
    def setThresh(self,block_size,C,area_list):
        self.__block_size=block_size
        self.__C=C
        self.__area_list=area_list

    # preprocess_image
    def __imgProcess(self):
        # grayscale_image
        self.__gray = cv2.cvtColor(self.__src_img, cv2.COLOR_BGR2GRAY)
        # binary_image
        self.__binary = cv2.adaptiveThreshold(self.__gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                                              self.__block_size, self.__C)
        # other_processing
        # blur=cv2.GaussianBlur(self.__img,(9,9),0)
        # self.__binary=cv2.Canny(blur,20,25)

    # generate_random_colors
    def __ranColor(self):
        colors=[]
        for i in range(201):
            b=random.randint(0,255)
            g=random.randint(0,255)
            r=random.randint(0,255)
            colors.append((b,g,r))
        self.__color=colors

    # transform_and_sort_after_rough_search
    def __box2droplet(self):
        # compute_kmeans_cluster_centers
        boxes = self.__boxes
        data = np.array(boxes)
        # use_x_as_clustering_data_compute_x_for_200_columns
        x_middle = data[:, 0] + data[:, 2] / 2 # x+w/2
        x_middle = x_middle.reshape(-1, 1)
        kmeans = KMeans(n_clusters=200)
        res = kmeans.fit(x_middle)
        droplets = {} # store_droplet_information {‘col_index’:[[x1,y1,w1,h1,area1],...]},converted_to_numpy_array
        # classify_by_column
        for box in boxes:
            box = np.int0(box) # convert_data_type_to_int
            [x, y, w, h, area] = box
            col_index = kmeans.predict([[x + w / 2]])[0]
            temp_list = droplets.get(col_index, [])
            temp_list.append([x, y, w, h, area])
            droplets[col_index] = temp_list
        # convert_list_to_numpy_matrix_sort_and_write_to_dict
        for col_index in droplets:
            col_droplets = droplets[col_index]
            col_droplets = np.array(col_droplets)
            # sort_by_row
            droplets[col_index] = col_droplets[np.argsort(col_droplets[:, 1])]

        # sort_columns_and_assign_to_member_variable
        self.__cluster_list = np.argsort(kmeans.cluster_centers_[:, 0])
        new_sort = []
        for num in range(len(self.__cluster_list)):
            for i in range(len(self.__cluster_list)):
                if num == self.__cluster_list[i]:
                    new_sort.append(i)
                    continue
        self.__cluster_list = new_sort
        sorted_droplets = []
        for index in range(0, 200):
            for i, sort_index in enumerate(self.__cluster_list):
                if sort_index == index:
                    droplet = droplets[i]
                    sorted_droplets.append(droplet)
                    continue

        # assign_to_member_variable
        self.__droplets = sorted_droplets

    # linear_regression
    def __liner(self,droplet):
        x = droplet[:, 0] + droplet[:, 2] / 2
        y = droplet[:, 1] + droplet[:, 3] / 2
        mean_w = np.mean(droplet[:, 2])
        mean_h = np.mean(droplet[:, 3])
        mean_x = np.mean(x)

        # correct_highly_deviated_points
        droplet = [list(droplet[i]) for i in range(len(x)) if abs(x[i] - mean_x) < (mean_w / 2 + 10)]
        y = np.array([y[i] for i in range(len(x)) if abs(x[i] - mean_x) < (mean_w / 2 + 10)]).reshape(-1, 1)
        x = np.array([x[i] for i in range(len(x)) if abs(x[i] - mean_x) < (mean_w / 2 + 10)]).reshape(-1, 1)
        y = y[np.argsort(y[:, 0])].reshape(-1, 1)
        x = x[np.argsort(y[:, 0])].reshape(-1, 1)
        # linear_fitting
        if ((x[-1][0] - x[0][0]) == 0):
            coef = 99999
        else:
            coef = (y[-1][0] - y[0][0]) / (x[-1][0] - x[0][0])
        intercept = y[0][0] - coef * x[0][0]

        return [coef, intercept, mean_w, mean_h]

    # compute_line_intersection
    def __line_intersection(self,line1, line2):
        coef, inter = line1
        k, xn, yn = line2
        b = yn - k * xn
        x = (b - inter) / (coef - k)
        y = k * x + b
        return x, y

    # compute_distance_between_two_points
    def __distance(self,pointA,pointB):
        x2=(pointA[0]-pointB[0])**2
        y2=(pointA[1]-pointB[1])**2
        return (x2+y2)**0.5

    # fine_tune_droplet_positions
    def __fineSearch(self):
        # retrieve_droplets
        droplets = self.__droplets
        index = 0
        is_find = 0
        while True:
            # check_if_index_reaches_200
            if index == 200:
                # after_scanning_200_columns_check_if_each_has_50_droplets
                is_ok = 1 # set_to_1_first_then_set_to_0_otherwise
                for i, droplet in enumerate(droplets):
                    # if_any_column_not_having_50_set_to_0
                    if droplet.shape[0] != 50:
                        is_ok = 0
                        break
                # if_check_passes_break_otherwise_reset_parameters
                if is_ok:
                    break
                else:
                    index = 0
                    is_find = 0

            # start_single_column_loop_first_find_target
            now = droplets[index] # now_is_current_droplet


            # skip_if_column_does_not_have_50_droplets
            if now.shape[0] != 50:
                index += 1
                continue

            # if_column_has_50_then_process_previous_column
            if index == 0 or is_find == 1:
                pass
            else:
                # compute_slope
                before = droplets[index - 1]
                min_k = 999
                for now_droplet in now:
                    xn, yn, w, h, area = now_droplet
                    for before_droplet in before:
                        xb, yb, w, h, area = before_droplet

                        # check_parity
                        if (index + 1) % 2 == 1:
                            # odd_column_operation
                            if ((yb - yn) / (xb - xn)) < 0:
                                continue
                            if abs((yb - yn) / (xb - xn)) < abs(min_k):
                                min_k = (yb - yn) / (xb - xn)
                        else:
                            # even_column_operation
                            if ((yb - yn) / (xb - xn)) > 0:
                                continue
                            if abs((yb - yn) / (xb - xn)) < abs(min_k):
                                min_k = (yb - yn) / (xb - xn)

                # obtain_line_equation
                coef, intercept, mean_w, mean_h = self.__liner(before)
                # obtain_point_set
                points_list = []
                for now_droplet in now:
                    xn, yn, w, h, area = now_droplet
                    x, y = self.__line_intersection([coef, intercept], [min_k, xn + w / 2, yn + h / 2])
                    points_list.append([x, y])
                    # cv2.line(self.__draw_img,(int(xn+w/2),int(yn+h/2)),(int(x),int(y)), (0,0,255), 3,4)
                correct_list = []
                # check_point_set_validity
                distance_thold = 25
                # print('distance_thold:',distance_thold)
                for point in points_list:
                    is_locate = 0
                    for before_droplet in before:
                        xb, yb, w, h, area = before_droplet
                        distance = self.__distance(point, [xb + w / 2, yb + h / 2])
                        if distance < distance_thold:
                            is_locate = 1
                            break
                    if is_locate:
                        correct_list.append([int(xb), int(yb), int(w), int(h), int(area)])
                    else:
                        correct_list.append(
                            [int((point[0] - mean_w / 2)), int(point[1] - mean_h / 2), int(mean_w), int(mean_h),
                             int(mean_w * mean_h)])

                # print('before_think:',len(correct_list),before.shape[0])
                correct_list = np.array(correct_list)
                before = correct_list[np.argsort(correct_list[:, 1])]
                droplets[index - 1] = before
                is_find = 1
            # process_next_column
            if index == 199:
                pass
            else:
                # compute_slope
                after = droplets[index + 1]
                if (after.shape[0] == 50):
                    index += 1
                    continue
                min_k = 999
                for now_droplet in now:
                    xn, yn, w, h, area = now_droplet
                    for after_droplet in after:
                        xa, ya, w, h, area = after_droplet

                        # check_parity
                        if (index + 1) % 2 == 1:
                            # odd_column_operation
                            if ((ya - yn) / (xa - xn)) > 0:
                                continue
                            if abs((ya - yn) / (xa - xn)) < abs(min_k):
                                min_k = (ya - yn) / (xa - xn)
                        else:
                            # even_column_operation
                            if ((ya - yn) / (xa - xn)) < 0:
                                continue
                            if abs((ya - yn) / (xa - xn)) < abs(min_k):
                                min_k = (ya - yn) / (xa - xn)

                # obtain_line_equation
                coef, intercept, mean_w, mean_h = self.__liner(after)
                # obtain_point_set
                points_list = []
                for now_droplet in now:
                    xn, yn, w, h, area = now_droplet
                    x, y = self.__line_intersection([coef, intercept], [min_k, xn + w / 2, yn + h / 2])
                    points_list.append([x, y])
                    # cv2.line(self.__draw_img,(int(xn+w/2),int(yn+h/2)),(int(x),int(y)), (0,0,255), 3,4)
                correct_list = []
                # check_point_set_validity
                distance_thold = 25
                for point in points_list:
                    is_locate = 0
                    for after_droplet in after:
                        xa, ya, w, h, area = after_droplet
                        distance = self.__distance(point, [xa + w / 2, ya + h / 2])
                        if distance < distance_thold:
                            is_locate = 1
                            break
                    if is_locate:
                        correct_list.append([int(xa), int(ya), int(w), int(h), int(area)])
                    else:
                        correct_list.append(
                            [int((point[0] - mean_w / 2)), int(point[1] - mean_h / 2), int(mean_w), int(mean_h),
                             int(mean_w * mean_h)])

                correct_list = np.array(correct_list)
                after = correct_list[np.argsort(correct_list[:, 1])]
                droplets[index + 1] = after

            index += 1

    # rough_find_droplets_by_contours
    def __roughSearch(self):
        # find_contours
        contours, hierarchy = cv2.findContours(self.__binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        # find_child_contour_layer
        index = 0 # index_of_first_droplet
        for i in hierarchy[0]:
            child_num = 0
            first_child = i[2]
            if first_child == -1:
                continue
            while first_child != -1:
                child_num += 1
                first_child = hierarchy[0][first_child][0]
            if child_num >= 5000:
                index = i[2]
                # print("first_droplet_contour_hierarchy_index_in_traversal:",index)

        # print("contour_hierarchy_index_of_first_droplet:",index)
        boxes = []
        # traverse_each_droplet_using_hierarchy
        while index != -1:
            index = hierarchy[0][index][0]
            cnt = contours[index]
            # fit_rectangle
            rect = cv2.boundingRect(cnt)
            [x, y, w, h] = rect
            area = w * h
            # print("area_of_one_droplet:",area)
            # skip_if_area_outside_threshold
            if self.__area_list[0] >= area or self.__area_list[1] <= area:
                continue
            # skip_if_aspect_ratio_invalid
            if w / h <= 1.2 or w / h >= 4:
                continue
            boxes.append([x, y, w, h, area])

        self.__boxes = boxes
        self.__box2droplet()

    # start_segmentation
    def doCut(self):
        self.__imgProcess()
        print('image_preprocessing_completed')
        self.__roughSearch()
        print('rough_search_completed')
        self.__fineSearch()
        print('fine_search_completed')
        num = 0
        for droplet in (self.__droplets):
            num += len(droplet)
        print("total_number_of_droplets:", num)

    # draw_image
    def drawRect(self,droplets,save_path):
        for i, droplet in enumerate(droplets):
            for j, droplet_small in enumerate(droplet):
                [x, y, w, h, area] = droplet_small
                cv2.rectangle(self.__draw_img, (int(x), int(y)), (int(x + w), int(y + h)), self.__color[i], 4)
                cv2.putText(self.__draw_img, f"{i}_{j}", (int(x), int(y + 10)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imwrite(save_path,self.__draw_img)

    # crop_into_small_patches
    def cutSmall(self,droplets,save_path):
        for i,droplet in enumerate(droplets):
            for j,droplet_small in enumerate(droplet):
                [x,y,w,h,area]=droplet_small
                name=str(i)+'_'+str(j)+'.jpg'
                cut_path=save_path+name
                background=self.__src_img[y:y+h,x:x+w]
                cv2.imwrite(cut_path,background)
        print('separator_cropping_completed')

    # crop_into_small_patches
    def cutExample(self,droplet,jpg,save_path):
        [x,y,w,h,area]=droplet
        name=jpg+'.jpg'
        cut_path=save_path+name
        background=self.__src_img[y:y+h,x:x+w]
        cv2.imwrite(cut_path,background)
        
    # get_droplets
    def getDroplets(self):
        return self.__droplets

    def getB(self,path):
        self.__imgProcess()
        cv2.imwrite(path,self.__binary)
        return 