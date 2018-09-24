/**
 * Copyright (c) 2018 Idiap Research Institute, http://www.idiap.ch/
 * Written by Olivier Canévet <olivier.canevet@idiap.ch>
 * and Yuanzhouhan Cao <yuanzhouhan.cao@idiap.ch>
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above
 * copyright notice, this list of conditions and the following
 * disclaimer in the documentation and/or other materials provided
 * with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived
 * from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 * FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 * COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
 * INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
 * STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
 * OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include <tclap/CmdLine.h>

#include <openpose/core/headers.hpp>
#include <openpose/filestream/headers.hpp>
#include <openpose/gui/headers.hpp>
#include <openpose/pose/headers.hpp>
#include <openpose/utilities/headers.hpp>

#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>

#include "openheadpose/Config.h"
#include "openheadpose/Utils.h"
#include "openheadpose/PoseEstimator.h"

const std::string WINDOW_NAME = "OpenHeadPose demo";
const std::string description = "OpenHeadPose demo";

std::vector<std::string> fileNames;
int cameraIndex = 0;
std::string pwd;
std::string poseModel;
std::string openposeModelFolder;
std::string openheadposeModelFolder;
std::string netResolution;
bool drawOpenPose = false;
bool drawHeadPose = false;

int main(int argc, char *argv[])
{
  try
    {
      TCLAP::CmdLine parser(description, ' ', "1", true);

      TCLAP::UnlabeledMultiArg<std::string> fileNamesA
        ("names",
         "Input image file names to apply head pose estimator",
         false, "string", parser);

      TCLAP::ValueArg<std::string> pwdA
        ("", "pwd",
         "Output directory to save images/frames (when set)",
         false, "", "string", parser);

      TCLAP::SwitchArg drawOpenPoseA
        ("", "draw-openpose-limbs",
         "Whether to draw OpenPose limbs", parser, drawOpenPose);

      TCLAP::SwitchArg drawHeadPoseA
        ("", "draw-head-pose",
         "Whether to draw head pose estimation", parser, drawHeadPose);

      TCLAP::ValueArg<int> cameraIndexA
        ("i", "camera",
         "Camera index to use",
         false, cameraIndex, "int", parser);

      TCLAP::ValueArg<std::string> poseModelA
        ("P", "pose-model",
         "Openpose model (COCO, BODY_25)",
         false, "COCO", "string", parser);

      TCLAP::ValueArg<std::string> openposeModelFolderA
        ("M", "openpose-model-folder",
         "Path to OpenPose model folder",
         true, "", "string", parser);

      TCLAP::ValueArg<std::string> netResolutionA
        ("r", "net-resolution",
         "Resolution of OpenPose network",
         false, "-1x368", "string", parser);

      TCLAP::ValueArg<std::string> openheadposeModelFolderA
        ("E", "openheadpose-model-folder",
         "Path to OpenHeadPose models",
         true, "", "string", parser);

      parser.parse(argc, argv);

      pwd = pwdA.getValue();
      cameraIndex = cameraIndexA.getValue();
      fileNames = fileNamesA.getValue();
      drawOpenPose = drawOpenPoseA.getValue();
      drawHeadPose = drawHeadPoseA.getValue();
      openposeModelFolder = openposeModelFolderA.getValue();
      poseModel = poseModelA.getValue();
      netResolution = netResolutionA.getValue();
      openheadposeModelFolder = openheadposeModelFolderA.getValue();

    }
  catch (TCLAP::ArgException &e)
    {
      std::cerr << "error: " << e.error()
                << " for arg " << e.argId() << std::endl;
      return 1;
    }

  ohp::Config config;
  config.openheadposeModelFolder = openheadposeModelFolder;
  config.openposeModelFolder = openposeModelFolder;
  config.netInputSize = netResolution;
  config.poseModel = poseModel;
  config.drawOpenPose = drawOpenPose;
  config.drawHeadPose = drawHeadPose;

  ohp::PoseEstimator pose_estimator(config);

  cv::Mat inputImage;
  size_t imageIndex = 0;

  bool useWebcam = fileNames.empty() ? true : false;

  cv::VideoCapture cam;
  if(useWebcam)
    {
      cam.open(cameraIndex);
      cv::namedWindow(WINDOW_NAME, cv::WINDOW_NORMAL);
    }

  time_t tic = ohp::get_time_now_ns();
  while(1)
    {
      std::string imageName;
      if(useWebcam)
        {
          cam.read(inputImage);
          cv::flip(inputImage, inputImage, 1);
          std::ostringstream oss;
          oss << ohp::get_time_now_ns() << ".jpg";
          imageName = oss.str();
        }
      else
        {
          imageName = fileNames[imageIndex];
          inputImage = cv::imread(imageName);
          size_t last = imageName.find_last_of('/');
          if(last != std::string::npos)
            imageName = imageName.substr(last + 1);
        }

      pose_estimator.estimate(inputImage);

      std::vector<ohp::Pose> poses = pose_estimator.getPoses();
      const int nb_persons = static_cast<int>(poses.size());

      cv::Mat display = pose_estimator.getRenderOutput();

      if(useWebcam)
        {
          time_t toc = ohp::get_time_now_ns();
          double delta = static_cast<double>(toc - tic)/1e9;
          std::ostringstream oss;
          oss << std::setprecision(2)
              << static_cast<double>(imageIndex)/delta << " fps";
          cv::putText(display, oss.str(), cv::Point(10,30),
                      cv::FONT_HERSHEY_SIMPLEX,
                      1.0, cv::Scalar(0, 0, 255), 2);
        }

      if(!pwd.empty())
        {
          std::ostringstream oss;
          oss << pwd << "/" << imageName;
          std::cout << "Saving " << oss.str() << std::endl;
          cv::imwrite(oss.str(), display);
        }

      imageIndex++;

      if(useWebcam)
        {
          cv::imshow(WINDOW_NAME, display);
          char key = static_cast<char>(cv::waitKey(30));
          if(key == 'q') break;
        }
      else
        {
          if(imageIndex >= fileNames.size()) break;
        }
    }
}
