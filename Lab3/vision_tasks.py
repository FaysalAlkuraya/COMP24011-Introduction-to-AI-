#!/usr/bin/env python3
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""Sample code for Comp24011 SLAM lab solution

NB: The default code in non-functional; it simply avoids type errors
"""

__author__ = "e17646fa"
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

import cv2
import sys

from vision_tasks_base import VisionTasksBase


#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

class VisionTasks(VisionTasksBase):
    def __init__(self, *params):
        """Initialise instance by passing arguments to super class"""
        super().__init__(*params)

    def dt(self, des1, des2, threshold):
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(des1, des2, k=1500)

        l = []
        i = 0
        while i < len(matches):
            mymatches = matches[i]
            s = []
            j = 0
            while j < len(mymatches):
                dm = mymatches[j]
                if dm.distance <= threshold:
                    s.append(dm)
                j += 1
            l.append(s)
            i += 1

        return l
 

    def nn(self, des1, des2, threshold=None):
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(des1, des2, k=1)

        l = []  
        i = 0
        while i < len(matches):
            mymatches = matches[i][0]
            s = []  
            if threshold is None or (threshold < 0) or (threshold > 0 and mymatches.distance < threshold):
                s.append(mymatches)
            l.append(s)
            i += 1
            
        return l
        return []

    def nndr(self, des1, des2, threshold):
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(des1, des2, k=2)
       
        l = []  
        for i in range(len(matches)):
            mymatches = matches[i]  
            s = []  
            if mymatches[0].distance / mymatches[1].distance  < threshold:
                s.append(mymatches[0])
            l.append(s)
        
        return l
        return []

  
    def matching_info(self, kp1, kp2, feature_matches):
        if not feature_matches or not kp1 or not kp2:
            return (0,0), [], []

        query_coords = []
        train_coords = []
        distances = []

        query_idx = feature_matches[0].queryIdx 
        query_keypoint = kp1[query_idx]




        for match in feature_matches:
        # Extracting the matched keypoints
            
            train_idx = match.trainIdx

            distances.append(match.distance)
            train_keypoint = kp2[train_idx]

        # Coordinates of keypoints

            train_coords.append((int(train_keypoint.pt[0]), int(train_keypoint.pt[1])))

        # Optional: calculate distance or other metric
        # ...

        
        return (int(query_keypoint.pt[0]),int(query_keypoint.pt[1]) ) , train_coords,distances 
        return query_coords[0] if query_coords else (0, 0), train_coords, distances
     

       
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

if __name__ == '__main__':
    import run_odometry
    run_odometry.main(sys.argv[1:])

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# vim:set et sw=4 ts=4:
