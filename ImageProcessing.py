import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.filters import threshold_otsu
from skimage.segmentation import mark_boundaries
from skimage.color import rgb2hsv
from skimage.filters import gaussian




def blackhat(img):
   rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20,20))
   hat = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, rectKernel)
   return hat

def tophat(img):
   rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20,20))
   hat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, rectKernel)
   return hat


def findThreshold(img):
   fig, ax = plt.subplots(1, 1)
   y,x,_ = ax.hist(img.ravel(), bins=256, range=[0, 255])
   x_index = x[np.argmax(y)]
   y_mean = y.mean()
   index = int(x_index)
   for i in range (index, 256):
      if(y_mean > y[np.where(x==x[i])]):
         index = i
         break
   # ax.axvline(x[index], color='k', linestyle='dashed', linewidth=1)
   plt.close(fig)
   return index


# masking
def connected_component_label(img):
   connectivity = 4
   output = cv2.connectedComponentsWithStats(img,connectivity,cv2.CV_32S)
   numLabels,labels,stats,centroids = output
   mask = np.zeros(img.shape, dtype="uint8")
   area=0
   x = []
   y = []
   for i in range(1,numLabels):
      x.append(i)
      y.append(stats[i, cv2.CC_STAT_AREA])

   area = np.mean(y)
   count = 0
   maskarea = 0
   for i in range(1,numLabels):
      if stats[i, cv2.CC_STAT_AREA]>area :
         componentMask = (labels == i).astype("uint8") * 255
         mask = cv2.bitwise_or(mask, componentMask)
         count+=1
         maskarea += stats[i, cv2.CC_STAT_AREA]
   return maskarea,mask

def removeNestedContours(binary):
   # Find the contours in the binary image
   contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

   # Initialize an empty list to store unique contours
   unique_contours = []

   # Iterate over the contours and hierarchy
   for i, cnt in enumerate(contours):
      # Check if the contour has a parent (i.e. it is a nested contour)
      if hierarchy[0][i][3] != -1:
         continue
      # If the contour does not have a parent, add it to the list of unique contours
      unique_contours.append(cnt)

   # creating white mask
   mask = np.zeros_like(binary)
   # set all pixels within contours to 0
   cv2.drawContours(mask, unique_contours, -1, (255, 255, 255), -1)
   return mask


def process(original, fldrpath, filename): #path = filename

   original = cv2.imread(original)
   cv2.imwrite(f'{fldrpath}\{filename}.png',original)

   # converting to LAB color space
   lab= cv2.cvtColor(original, cv2.COLOR_BGR2LAB)
   l_channel, a, b = cv2.split(lab)
   clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
   cl = clahe.apply(l_channel)
   limg = cv2.merge((cl,a,b))

   # converting back to original
   enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

   enhanced_r = enhanced_img[:,:,2]
   enhanced_b = enhanced_img[:,:,0]
   cv2.imwrite(f'{fldrpath}\Enhanced R Channel.png',enhanced_r)

   black = blackhat(enhanced_r)
   cv2.imwrite(f'{fldrpath}\Blackhat B.png',black)
   ret,threshB = cv2.threshold(black,findThreshold(black),255,cv2.THRESH_BINARY)
   cv2.imwrite(f'{fldrpath}\Binarization B.png',threshB)




   # filtering
   hairareaB,filteredB = connected_component_label(threshB)
   cv2.imwrite(f'{fldrpath}\After Filtering B.png',filteredB)

   # inpaint the original image depending on the mask
   resultB = cv2.inpaint(original,filteredB,1,cv2.INPAINT_TELEA)
   cv2.imwrite(f'{fldrpath}\InPaint B.png',resultB)


   #TOPHAT
   # top = tophat(original[:,:,0])
   top = tophat(enhanced_b)
   cv2.imwrite(f'{fldrpath}\Tophat T.png',top)
   ret,threshT = cv2.threshold(top,findThreshold(top),255,cv2.THRESH_BINARY)
   cv2.imwrite(f'{fldrpath}\Binarization T.png',threshT)

   # filtering
   hairareaT,filteredT = connected_component_label(threshT)
   cv2.imwrite(f'{fldrpath}\After Filtering T.png',filteredT)

   # inpaint the original image depending on the mask
   resultT = cv2.inpaint(original,filteredT,1,cv2.INPAINT_TELEA )
   cv2.imwrite(f'{fldrpath}\InPaint T.png',resultT)

   # Convert the image to the HSV color space
   img_hsv1 = rgb2hsv(gaussian(resultB, sigma=4, channel_axis=-1))
   img_hsv2 = rgb2hsv(gaussian(resultT, sigma=4, channel_axis=-1))

   # Extract the saturation channel
   saturation1 = img_hsv1[:, :, 1]
   saturation2 = img_hsv2[:, :, 1]

   # Apply thresholding to the images to segment the hairs
   threshold1 = threshold_otsu(saturation1)
   threshold2 = threshold_otsu(saturation2)

   _, binary_image1 = cv2.threshold(saturation1, threshold1, 255, cv2.THRESH_BINARY)
   _, binary_image2 = cv2.threshold(saturation2, threshold2, 255, cv2.THRESH_BINARY)

   binary_image1 = cv2.normalize(src=binary_image1, dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
   binary_image2 = cv2.normalize(src=binary_image2, dst=None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)

   binary_image1 = removeNestedContours(binary_image1)
   cv2.imwrite(f'{fldrpath}\Mask B.png',binary_image1)
   binary_image2 = removeNestedContours(binary_image2)
   cv2.imwrite(f'{fldrpath}\Mask T.png',binary_image2)


   # Mark the boundaries of the cancerous regions
   img_marked1 = mark_boundaries(np.zeros_like(binary_image1), binary_image1, color=(255, 255, 255))
   cv2.imwrite(f'{fldrpath}\MarkBoundary B.png',img_marked1)
   img_marked2 = mark_boundaries(np.zeros_like(binary_image2), binary_image2, color=(255, 255, 255))
   cv2.imwrite(f'{fldrpath}\MarkBoundary T.png',img_marked2)

