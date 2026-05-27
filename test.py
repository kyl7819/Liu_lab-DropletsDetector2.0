import os
import cv2
import shutil
from DropletSeparator import Separator
from DropletClassifier import Classifier
from BlinkDetector import BlinkDetector
from FileProcessor import FileProcessor

# set_file_paths
src0_path = './src2/B.jpg'
src1_path = './src2/A.jpg'
red1_path = './src2/red.jpg'
green1_path = './src2/green.jpg'
blue1_path = './src2/blue.jpg'
result1_path = './det/result1.jpg'
binary1_path = './det/binary1.jpg'
contrast1_path = './det/contrast1.jpg'
blink1_path = './src2/D.jpg'
blink2_path = './src2/E.jpg'
result2_path = './det/result2.jpg'
binary2_path = './det/binary2.jpg'
contrast2_path = './det/contrast2.jpg'
bresult_path = './det/blink/'
example_path = './det/example1/'
color_path = './det/color/'
file_path = './det/record.xlsx'
test_path = './det/test.jpg'
# parameters
block_size = 99
C = 13
area_list = [14000,26000]
value = 30

if os.path.exists(result1_path):
    os.remove(result1_path)
if os.path.exists(binary1_path):
    os.remove(binary1_path)
if os.path.exists(result2_path):
    os.remove(result2_path)
if os.path.exists(binary2_path):
    os.remove(binary2_path)
if os.path.exists(file_path):
    os.remove(file_path)
if os.path.exists(contrast1_path):
    os.remove(contrast1_path)
if os.path.exists(test_path):
    os.remove(test_path)
if os.path.exists(contrast2_path):
    os.remove(contrast2_path)
if os.path.exists(bresult_path):
    shutil.rmtree(bresult_path)
if os.path.exists(example_path):
    shutil.rmtree(example_path)
if os.path.exists(color_path):
    shutil.rmtree(color_path)
if os.path.exists('./det/example/'):
    shutil.rmtree('./det/example/')

# instantiate_file_processor
fileprocessor = FileProcessor(file_path)
# create_separator_instances
separator1 = Separator()
separator2 = Separator()
# set_image_paths
separator1.setImg(src1_path)
separator2.setImg(blink1_path)
# set_parameters
separator1.setThresh(block_size,C,area_list)
separator2.setThresh(block_size,C,area_list)
# start_segmentation
separator1.doCut()
separator2.doCut()
# record_data
fileprocessor.writeLocation(separator1.getDroplets(), 0)
fileprocessor.writeLocation(separator2.getDroplets(), 1)

# classify_results_by_color
classifier = Classifier(src0_path)
# classifier.scan(separator1.getDroplets())
redImg = cv2.imread(red1_path)
greenImg = cv2.imread(green1_path)
blueImg = cv2.imread(blue1_path)
classifier.DetachScan(separator1.getDroplets(), redImg, greenImg, blueImg)
# record_data
fileprocessor.writeColor(classifier.getDropletsDict())
fileprocessor.writeClusters(classifier.getClusters())

blink_detector = BlinkDetector(blink2_path, value)
blink_detector.blinkCheck(separator2.getDroplets())
# record_data
fileprocessor.writeBlink(blink_detector.getBlink(),blink_detector.getNone())
fileprocessor.doResult()

# draw_result_images
separator1.getB(binary1_path)
separator2.getB(binary2_path)
separator1.setImg(src0_path)
# separator2.drawRect(separator2.getDroplets(), test_path)
separator2.setImg(blink2_path)
separator1.drawRect(separator1.getDroplets(), result1_path)
separator2.drawRect(separator2.getDroplets(), result2_path)

droplets_dict = classifier.getDropletsDict()
droplets1 = separator1.getDroplets()
droplets2 = separator2.getDroplets()
blink_list = blink_detector.getBlink()
none_list = blink_detector.getNone()
colors = classifier.getColor()

img1 = cv2.imread(src0_path)
img2 = cv2.imread(blink2_path)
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
        cv2.putText(img1, jpg, (int(x), int(y + 10)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        [x, y, w, h, area] = droplets2[int(col)][int(row)]
        cv2.rectangle(img2, (int(x), int(y)), (int(x + w), int(y + h)), colors[droplet_type], 10)
        cv2.putText(img2, jpg, (int(x), int(y + 10)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
cv2.imwrite(contrast1_path, img1)
cv2.imwrite(contrast2_path, img2)

# output_blink_images
if os.path.exists(bresult_path):
    shutil.rmtree(bresult_path)
os.mkdir(bresult_path)
blink_detector.save(bresult_path, separator2.getDroplets(), blink_list, none_list)

# output_example_images
if os.path.exists(example_path):
    shutil.rmtree(example_path)
os.mkdir(example_path)
for droplets_type in droplets_dict:
    if droplets_type=='none':
        continue
    for i in range(0,5):
        col,row=droplets_dict[droplets_type][i].split('_')
        jpg=str(droplets_type)+'_'+str(i)
        droplet=droplets1[int(col)][int(row)]
        separator1.cutExample(droplet,jpg,example_path)
print('example_cropping_completed')

# output_classification_images
if os.path.exists(color_path):
    shutil.rmtree(color_path)
os.mkdir(color_path)
classifier.cut(droplets1, droplets_dict, color_path)
