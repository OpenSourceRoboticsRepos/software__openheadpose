/**
 * Copyright (c) 2018 Idiap Research Institute, http://www.idiap.ch/
 * Written by Olivier Canévet <olivier.canevet@idiap.ch>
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

#include "openheadpose/Utils.h"

#include <iostream>
#include <sys/types.h>
#include <sys/stat.h>

namespace ohp {

cv::Matx21d
project_plane_yz(const cv::Matx31f& vec)
{
  return cv::Matx21d(vec(1), -vec(2));
}

cv::Matx33d
rotation_matrix(double rad_x, double rad_y, double rad_z)
{
  double cosx = std::cos(rad_x);
  double cosy = std::cos(rad_y);
  double cosz = std::cos(rad_z);
  double sinx = std::sin(rad_x);
  double siny = std::sin(rad_y);
  double sinz = std::sin(rad_z);

  cv::Matx33d rotz(cosz, -sinz, 0.0,
                   sinz,  cosz, 0.0,
                   0.0,   0.0,  1.0);

  cv::Matx33d roty(cosy,  0.0, siny,
                   0.0,   1.0, 0.0,
                   -siny, 0.0, cosy);

  cv::Matx33d rotx(1.0,  0.0, 0.0,
                   0.0,  cosx, -sinx,
                   0.0,  sinx, cosx);

  return rotx*roty*rotz;
}

void
draw_head_pose(cv::Mat& display,
               const std::vector<double>& pose,
               const std::vector<double>& bb,
               int size0)
{
  draw_head_pose(display,
                 pose[0], pose[1], pose[2],
                 static_cast<int>(bb[0]), static_cast<int>(bb[1]),
                 static_cast<int>(bb[2]), static_cast<int>(bb[3]),
                 size0);
}

void
draw_head_pose(cv::Mat& display,
               const ohp::Pose& pose,
               int size0)
{
  draw_head_pose(display,
                 pose.yaw(), pose.pitch(), pose.roll(),
                 pose.headX(), pose.headY(),
<<<<<<< HEAD
                 pose.headWidth(), pose.headHeight());
=======
                 pose.headWidth(), pose.headHeight(),
                 size0);
>>>>>>> check-before-crop
}

void
draw_head_pose(cv::Mat& display,
               double yaw, double pitch, double roll,
               int x, int y, int width, int height,
               int size0)
{
  double size = (size0 == 0) ? width/2.0 : static_cast<double>(size0);

  cv::Matx33d rotmat = rotation_matrix(roll, -pitch, -yaw);

  cv::Matx31d zvec(0, 0, 1);
  cv::Matx31d yvec(0, 1, 0);
  cv::Matx31d xvec(1, 0, 0);

  cv::Matx21d zvec2 = project_plane_yz(rotmat*zvec);
  cv::Matx21d yvec2 = project_plane_yz(rotmat*yvec);
  cv::Matx21d xvec2 = project_plane_yz(rotmat*xvec);


  std::vector<double> origin;
  origin.push_back(x + width/2.0);
  origin.push_back(y + height/2.0);

  cv::rectangle(display,
                cv::Point(x, y),
                cv::Point(x + width, y + height),
                cv::Scalar(255, 0, 255),
                2);


  cv::line(display,
           cv::Point(static_cast<int>(origin[0]),
                     static_cast<int>(origin[1])),
           cv::Point(static_cast<int>(origin[0] + zvec2(0)*size),
                     static_cast<int>(origin[1] + zvec2(1)*size)),
           cv::Scalar(255, 0, 0),
           2);


  cv::line(display,
           cv::Point(static_cast<int>(origin[0]),
                     static_cast<int>(origin[1])),
           cv::Point(static_cast<int>(origin[0] + yvec2(0)*size),
                     static_cast<int>(origin[1] + yvec2(1)*size)),
           cv::Scalar(0, 255, 0),
           2);

  cv::line(display,
           cv::Point(static_cast<int>(origin[0]),
                     static_cast<int>(origin[1])),
           cv::Point(static_cast<int>(origin[0] + xvec2(0)*size),
                     static_cast<int>(origin[1] + xvec2(1)*size)),
           cv::Scalar(0, 0, 255),
           2);

}

void
draw_pose(cv::Mat& image,
          const ohp::Pose& pose,
          int index,
          int ratio)
{
  const std::vector<float>& kpts = pose.keypoints();
  const size_t nb_parts = kpts.size()/3;
  const cv::Scalar color = ohp::getColor(index);

<<<<<<< HEAD
  for(int p=0 ; p<nb_parts ; ++p)
=======
  for(size_t p=0 ; p<nb_parts ; ++p)
>>>>>>> check-before-crop
    {
      int x = static_cast<int>(kpts[3*p]);
      int y = static_cast<int>(kpts[3*p+1]);
      float c = kpts[3*p+2];
<<<<<<< HEAD
      if(c>1e-3)
=======
      if(c>static_cast<float>(1e-3))
>>>>>>> check-before-crop
        cv::circle(image, cv::Point(x, y),
                   image.cols/ratio, color, -1);
    }

  draw_head_pose(image,
                 pose.yaw(), pose.pitch(), pose.roll(),
                 pose.headX(), pose.headY(),
                 pose.headWidth(), pose.headHeight());

}

void
mkdir(const std::string& dir_name)
{
  struct stat st;

  // If directory does not exist
  if(stat(dir_name.c_str(), &st)!=0)
    {
      if(::mkdir(dir_name.c_str(), S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH)!=0)
        {
          std::cerr << "Cannot create <" << dir_name << ">" << std::endl;
        }
    }

}

cv::Scalar
getColor(int i)
{
  i += 1; // Don't start with black = (0,0,0)
  i %= 8;
  size_t r = i/4;
  size_t g = (i/2) % 2;
  size_t b = (i % 2);
<<<<<<< HEAD
  return 255*cv::Scalar(r, g, b);
=======
  return 255*cv::Scalar(static_cast<double>(r),
                        static_cast<double>(g),
                        static_cast<double>(b));
>>>>>>> check-before-crop
}

} // namespace ohp
