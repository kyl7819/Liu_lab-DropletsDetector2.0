import os
import time
import cv2
from DropletSeparator import Separator
from DropletClassifier import Classifier
from BlinkDetector import BlinkDetector
from FileProcessor import FileProcessor

# file_path
src1_path='src1.jpg'
src2_path='src2.jpg'
src3_path='src3.jpg'
detect_list=['fold2']
# parameters
block_size=99
C=25
area_list=[14000,23000]
value=120
# boolean_flags
# output_detection_image
is_src1=1
is_src2=1
is_src3=1
# output_small_images
is_cut1=0
is_cut2=0
is_cut3=0
# output_color_classification_image
is_color=0
# output_blink_classification
is_blink=0
# output_comparison_image
is_contrast=1
# output_example_image
is_example=1


def run(src_path,chip):
    # instantiate_file_processor
    fileprocessor=FileProcessor(src_path+'_result/'+chip+'/record.xlsx')
    # first_segment_two_images
    # instantiate_two_separators
    separator1=Separator()
    separator2=Separator()
    # set_two_separator_paths
    separator1.setImg(src_path+'/'+chip+'/'+src1_path)
    separator2.setImg(src_path+'/'+chip+'/'+src2_path)
    # set_two_separator_parameters
    separator1.setThresh(block_size,20,area_list)
    separator2.setThresh(block_size,C,area_list)
    # start_segmentation
    separator1.doCut()
    separator2.doCut()
    # record_data
    fileprocessor.writeLocation(separator1.getDroplets(), 0)
    fileprocessor.writeLocation(separator2.getDroplets(), 1)

    # classify_result1_by_color
    classifier=Classifier(src_path+'/'+chip+'/'+src1_path)
    classifier.scan(separator1.getDroplets())
    # record_data
    fileprocessor.writeColor(classifier.getDropletsDict())
    fileprocessor.writeClusters(classifier.getClusters())

    # process_result
    blink_detector=BlinkDetector(src_path+'/'+chip+'/'+src3_path,value)
    blink_detector.blinkCheck(separator2.getDroplets())
    # record_data
    fileprocessor.writeBlink(blink_detector.getBlink(),blink_detector.getNone())

    # generate_results
    print('generating_results')
    fileprocessor.doResult()
    print('result_generation_completed')
    print('output_images')
    makePicture(src_path, chip, separator1.getDroplets(), separator2.getDroplets(), classifier.getDropletsDict(),
                blink_detector.getBlink(), blink_detector.getNone(), classifier.getColor())
    print('image_output_completed')

def makePicture(src_path,chip,droplets1,droplets2,droplets_dict,blink_list,none_list,colors):
    separator = Separator()
    if is_src1:
        separator.setImg(src_path+'/'+chip+'/'+src1_path)
        separator.drawRect(droplets1,src_path+'_result/'+chip+'/'+src1_path)

    if is_src2:
        separator.setImg(src_path+'/'+chip+'/'+src2_path)
        separator.drawRect(droplets2,src_path+'_result/'+chip+'/'+src2_path)

    if is_src3:
        separator.setImg(src_path+'/'+chip+'/'+src3_path)
        separator.drawRect(droplets2,src_path+'_result/'+chip+'/'+src3_path)

    if is_cut1:
        path=src_path+'_result/'+chip+'/small1/'
        os.mkdir(path)
        separator.setImg(src_path + '/' + chip + '/' + src1_path)
        separator.cutSmall(droplets1,path)

    if is_cut2:
        path=src_path+'_result/'+chip+'/small2/'
        os.mkdir(path)
        separator.setImg(src_path + '/' + chip + '/' + src2_path)
        separator.cutSmall(droplets2,path)

    if is_cut3:
        path=src_path+'_result/'+chip+'/small3/'
        os.mkdir(path)
        separator.setImg(src_path + '/' + chip + '/' + src3_path)
        separator.cutSmall(droplets2,path)

    if is_color:
        classifier = Classifier(src_path + '/' + chip + '/' + src1_path)
        path = src_path + '_result/' + chip + '/color/'
        os.mkdir(path)
        classifier.cut(droplets1, droplets_dict, path)

    if is_blink:
        blink_detector = BlinkDetector(src_path + '/' + chip + '/' + src3_path, value)
        path = src_path + '_result/' + chip + '/blink/'
        os.mkdir(path)
        blink_detector.save(path,droplets2,blink_list,none_list)

    if is_example:
        separator.setImg(src_path + '/' + chip + '/' + src1_path)
        path = src_path + '_result/' + chip + '/example/'
        os.mkdir(path)
        for droplets_type in droplets_dict:
            if droplets_type=='none':
                continue
            for i in range(0,5):
                col,row=droplets_dict[droplets_type][i].split('_')
                jpg=str(droplets_type)+'_'+str(i)
                droplet=droplets1[int(col)][int(row)]
                separator.cutExample(droplet,jpg,path)
        print('example_cropping_completed')
                
    if is_contrast:
        img1 = cv2.imread(src_path + '/' + chip + '/' + src1_path)
        img3 = cv2.imread(src_path + '/' + chip + '/' + src3_path)
        for droplet_type in droplets_dict:
            if droplet_type == 'none':
                continue
            droplet_type_dict = droplets_dict[droplet_type]
            for jpg in droplet_type_dict:
                if (jpg in blink_list)==False:
                    continue
                col,row=jpg.split('_')
                [x, y, w, h, area] = droplets1[int(col)][int(row)]
                cv2.rectangle(img1, (int(x), int(y)), (int(x + w), int(y + h)), colors[droplet_type], 10)
                [x, y, w, h, area] = droplets2[int(col)][int(row)]
                cv2.rectangle(img3, (int(x), int(y)), (int(x + w), int(y + h)), colors[droplet_type], 10)
        cv2.imwrite(src_path + '_result/' + chip + '/contrast1.jpg', img1)
        cv2.imwrite(src_path + '_result/' + chip + '/contrast3.jpg', img3)

    
        
        
if __name__=="__main__":
   
    total_start = time.time() # start_total_timer

    for detect_path in detect_list:
        fold_start = time.time() # start_timer
        chip_list = os.listdir('./' + detect_path) # browse_folder
        # skip_if_exists_otherwise_create
        if os.path.exists('./' + detect_path + '_result'):
            pass
        else:
            os.mkdir('./' + detect_path + '_result')
        # iterate_chips_in_folder
        for chip in chip_list:
            chip_start = time.time()
            result_path ='./' + detect_path + '_result/' + chip
            os.mkdir(result_path)
            try:
                print(detect_path, chip, 'start')
                run('./' + detect_path, chip)
            except:
                print(detect_path, chip, 'has_issues_skip')
                continue
            else:
                print(detect_path, chip, 'completed')
                chip_end = time.time()
                print(chip, "execution_time_is", chip_end - chip_start, 'seconds')

        fold_end = time.time()
        print(detect_path, "execution_time_is", fold_end - fold_start, 'seconds')

    print('all_processing_completed')
    total_end = time.time()
    print("total_execution_time_is", total_end - total_start, 'seconds')
    '''
    fileprocessor = FileProcessor('./fold16_result/16-Folder/record.xlsx')
    droplets1,droplets2,droplets_dict,blink_list,none_list,colors=fileprocessor.readInformation(1)
    makePicture('./fold16','16-Folder',droplets1,droplets2,droplets_dict,blink_list,none_list,colors)
     '''
