from copy import deepcopy
from typing import Any

import cv2
import numpy as np


class LabelsRecognition:
    def __init__(self):
        self.capture_device_url = "https://192.168.1.153:8080/video"
        self.config_capture_device()

    def config_capture_device(self) -> None:
        self.cap = cv2.VideoCapture(self.capture_device_url)

    def process_frame(self,
                      frame: cv2.typing.MatLike
                      | cv2.cuda.GpuMat
                      | cv2.UMat
                      | Any) -> Any:
        processed_frame = deepcopy(frame)
        processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2GRAY)
        ret, thresh = cv2.threshold(processed_frame, 0, 255,
                                    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        processed_frame = cv2.GaussianBlur(processed_frame, (21, 21), 0)
        # thresh_low = np.mean(processed_frame)
        # thresh_high = 255
        # processed_frame = cv2.threshold(processed_frame,
        #                                 thresh_low,
        #                                 thresh_high,
        #                                 cv2.THRESH_BINARY_INV)[1]
        # processed_frame = cv2.adaptiveThreshold(processed_frame,
        #                                         255,
        #                                         cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        #                                         cv2.THRESH_BINARY,
        #                                         15, 2)
        processed_frame = self.watershed_processing(frame=frame)

        processed_frame = cv2.rectangle(processed_frame, (5, 45), (280, 5),
                                        (0, 0, 0), -1)
        processed_frame = cv2.putText(processed_frame,
                                      "Press 'q' to quit", (10, 30),
                                      cv2.FONT_HERSHEY_SIMPLEX,
                                      1, (255, 255, 255), 2,
                                      cv2.LINE_AA)

        return processed_frame  # type: ignore

    def watershed_processing(self,
                             frame: cv2.typing.MatLike
                             | cv2.cuda.GpuMat
                             | cv2.UMat
                             | Any) -> Any:

        processed_frame = deepcopy(frame)
        gray = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2GRAY)
        # gray = cv2.GaussianBlur(gray, (15, 15), 0)
        ret, thresh = cv2.threshold(gray, 127, 255,
                                    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # noise removal
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(
            thresh,
            cv2.MORPH_OPEN,
            kernel,
            iterations=3)
        # sure background area
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        # Finding sure foreground area
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        ret, sure_fg = cv2.threshold(
            dist_transform, 0.7 * dist_transform.max(), 255, 0)
        # Finding unknown region
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        # Marker labelling
        ret, markers = cv2.connectedComponents(sure_fg)
        # Add one to all the labels to distinguish sure
        # regions and unknown region
        markers = markers + 1
        # Now, mark the region of unknown with zero
        markers[unknown == 255] = 0
        markers = cv2.watershed(processed_frame, markers)
        processed_frame[markers == -1] = [255, 0, 0]
        # return processed_frame  # type: ignore
        return processed_frame  # type: ignore

    # def show_frame(self,
    #                frame: cv2.typing.MatLike |
    #                cv2.cuda.GpuMat |
    #                cv2.UMat) -> None:
    #     if not ret:
    #         print("Error: failed to capture image")
    #     else:
    #         cv2.imshow("Capture", frame)

    def clouse_capture_device(self, ret: bool) -> None:
        if not ret:
            print("Error: failed to capture image")
        print("Clousing capture device...")
        self.cap.release()
        cv2.destroyAllWindows()

    def main_loop(self) -> None:
        while True:

            ret, frame = self.cap.read()

            if cv2.waitKey(10) == ord('q') or not ret:
                self.clouse_capture_device(ret)
                return
            else:
                processed_frame = self.process_frame(frame)

                cv2.imshow("Capture", processed_frame)
                # self.show_frame(processed_frame)

    def run(self):

        print("Running labels recognition...")
        self.main_loop()
