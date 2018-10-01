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

#ifndef _Utils_h_
#define _Utils_h_

#include <sys/time.h>

#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs/imgcodecs.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include "openheadpose/Pose.h"

namespace ohp {

/**
 * Project vector in plane (yz)
 */
cv::Matx21d
project_plane_yz(const cv::Matx31f& vec);

/**
 * Get a rotation matrix from Euler angles
 */
cv::Matx33d
rotation_matrix(double rad_x,
                double rad_y,
                double rad_z);

/**
 * @param display : Input image
 * @param pose    : yaw, pitch, roll
 * @param bb      : Bounding box
 * @param size    : Size of arrow. If 0, then bbsize/2
 */
void
draw_head_pose(cv::Mat& display,
          const std::vector<double>& pose,
          const std::vector<double>& bb,
          int size=0);

/**
 * Draw head pose and face bounding box.
 */
void
draw_head_pose(cv::Mat& display,
               double yaw, double pitch, double roll,
               int x, int y, int width, int height,
               int size=0);

void
draw_head_pose(cv::Mat& display,
               const ohp::Pose& pose,
               int size0=0);

/**
 * Draw body joints and head pose on input image.
 *
 * @param index  : Defines the color of the dots with getColor
 * @param ratio  : Size of dots wrt image width
 */
void
draw_pose(cv::Mat& image, const ohp::Pose& pose,
          int index=0, int ratio=50);

/**
 * Create a directory
 */
void mkdir(const std::string& dir_name);

/**
 * Return a color based on index.
 *
 * Circle around this order:
 *
 * ~~~~~
 * (  0,   0, 255)
 * (  0, 255,   0)
 * (255,   0,   0)
 * (255, 255,   0)
 * (255,   0, 255)
 * (  0, 255, 255)
 * (255, 255, 255)
 * (  0,   0,   0)
 * ~~~~~
 */
cv::Scalar getColor(int index);

/**
 * Return the current time in nanoseconds from Unix timestamps.
 */
inline
time_t
get_time_now_ns()
{
  timeval now;
  gettimeofday(&now, 0);
  time_t ts = 1000000000*now.tv_sec + 1000*now.tv_usec;
  return ts;
}

} // namespace ohp

#endif /* _Utils_h_ */
