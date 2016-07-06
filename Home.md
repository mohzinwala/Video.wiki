temp.py

## Code for detecting Wheelchairs in an image.
## Prerequisites: dlib library git cloned from GitHub
##				  1. Cmake installed on the system
##				  2. The "imglab" executable file in the /dlib/tools/imgtools/build folder to be placed in the 
##				     folder containing images for test

## Editor : Vinod
## Last Edited on : 24 June 2016


## Import required packages
import os,sys
import glob
import dlib
from skimage import io
import numpy as np 
import time
import cv2


## Takes the user input for the folder path containing the images to be tested
input_path = raw_input('Enter path where images are to be placed:')
output_path = raw_input('Enter path to output folder:')
## Change the working directory to the path specified as input 
#os.chdir(input_path)
## Lines of code required to generate .xml file for the test images
#code = "./imglab -c testing.xml ./"
#os.system(code)

## This part of the code reads the video, converts it to frames, and currently considers every 10th frame to
## generate the .xml file. This has been done for testing purpose and can be modified to consider every frame or take an input from
## other models/codes
cap = cv2.VideoCapture('/home/musigma/Desktop/StoreFootage/StoreFootage.mp4')
ret = True
count = 0
while(ret):
	ret,frame = cap.read()
	count = count+1
	if ret==False:
		sys.exit()
	if count%10 == 0:
		filename = input_path + "/image_" + str(count) + '.jpg'
		cv2.imwrite(filename,frame)
		
		code = "./imglab -c testdataset.xml ./"
		os.system(code)
		testing_xml_path = os.path.join(input_path, "testdataset.xml")
		detector = dlib.simple_object_detector("store_footage.svm")
		#os.remove('/home/musigma/Desktop/Temp/testing.xml')
		os.remove("./testdataset.xml")
		
		#print("Showing detections on the images in the faces folder...")
		#win = dlib.image_window()
		for f in glob.glob(os.path.join(input_path, "*.jpg")):
			print("Processing file: {}".format(f))
			img = io.imread(f)
			dets = detector(img)
			#print("Number of faces detected: {}".format(len(dets)))
			for k, d in enumerate(dets):
				#print str(k) + "k"
				#print str(d) + "d"
			    #print("Detection {}: Left: {} Top: {} Right: {} Bottom: {}".format(
			     #   k, d.left(), d.top(), d.right(), d.bottom()))
				cv2.rectangle(img,(d.left(), d.top()),(d.right(), d.bottom()), (255,0,0),2)
		    	imagename = output_path + "/image_"+ str(count) + ".jpg"
		    	cv2.imwrite(imagename,img)
			     #os.remove(filename)
			     #print "found something"
	     	os.remove(filename)

			#win.clear_overlay()
        	#win.set_image(img)
        	#win.add_overlay(dets)

        	#filename = input_path + "/image_" + str(count) + '.jpg'
        	#cv2.imwrite(filename,frame)
        	#os.remove(filename)
        	#time.sleep(1)



train.py

import os
import sys
import glob

import dlib
from skimage import io

# In this example we are going to train a face detector based on the small
# faces dataset in the examples/faces directory.  This means you need to supply
# the path to this faces folder as a command line argument so we will know
# where it is.
if len(sys.argv) != 2:
    print(
        "Give the path to the examples/faces directory as the argument to this "
        "program. For example, if you are in the python_examples folder then "
        "execute this program by running:\n"
        "    ./train_object_detector.py ../examples/faces")
    exit()
faces_folder = sys.argv[1]


# Now let's do the training.  The train_simple_object_detector() function has a
# bunch of options, all of which come with reasonable default values.  The next
# few lines goes over some of these options.
options = dlib.simple_object_detector_training_options()
# Since faces are left/right symmetric we can tell the trainer to train a
# symmetric detector.  This helps it goest the most value out of the training
# data.
#options.add_left_right_image_flips = True
# The trainer is a kind of support vector machine and therefore has the usual
# SVM C parameter.  In general, a bigger C encourages it to fit the training
# data better but might lead to overfitting.  You must find the best C value
# empirically by checking how well the trained detector works on a test set overfitting
# images you haven't trained on.  Don't just leave the value set at 5.  Try a
# few different C values and see what works best for your simple_object_detector_training_optionsta.
options.C = 3																																																																				
# Tell the code how many CPU cores your computer has for the fastest training.
options.num_threads = 4
options.be_verbose = True

																																																																																					
training_xml_path = os.path.join(faces_folder,"traindataset.xml")
# This function does the actual training.  It will save the final detector to
# detector.svm.  The input is an XML file that lists the images in the training
# dataset and also contains the positions of the face boxes.  To create your																																																																																																																																																																																																																																																																																																
# own XML files you can use the imglab tool which can be found in the
# tools/imglab folder.  It is a simple graphical tool for labeling objects in
# images with boxes.  To see how to use it read the tools/imglab/README.txt
# file.  But for this example, we just use the training.xml file included with
# dlib.
dlib.train_simple_object_detector(training_xml_path, "store_footage.svm", options)
