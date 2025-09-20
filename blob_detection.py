import cv2
import numpy as np

img = cv2.imread("blobs.jpeg")

# Setting initial parameters for blob detection
params = cv2.SimpleBlobDetector_Params()

# Setting area parameter
params.filterByArea = True
params.minArea = 100

params.filterByCircularity = True
params.minCircularity = 0.9

params.filterByConvexity = True
params.minConvexity = 0.2

params.filterByInertia = True
params.minInertiaRatio = 0.01

# Create the blob detector object
blob_detector = cv2.SimpleBlobDetector_create(params)

key_blobs = blob_detector.detect(img)

# Converting to grayscale 
key = np.zeros((1,1))
blobs = cv2.drawKeypoints(img,key_blobs,key,(255,0,0),cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
print(len(key_blobs))


cv2.imshow("Blobs", blobs)
cv2.waitKey(0)
cv2.destroyAllWindows()