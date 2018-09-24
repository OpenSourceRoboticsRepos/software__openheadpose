# OpenHeadPose estimates the head pose of a person from the heat maps
# of the OpenPose output.
#
# Copyright (c) 2018 Idiap Research Institute, http://www.idiap.ch/
# Written by Olivier Canévet <olivier.canevet@idiap.ch>
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

FILE(GLOB files "*.cpp")

FOREACH(f ${files})
  GET_FILENAME_COMPONENT(g ${f} NAME_WE)

  MESSAGE(STATUS "  Adding file ${f} as ${g}")

  ADD_EXECUTABLE(${g} ${f})
  TARGET_LINK_LIBRARIES(${g} ${OPENHEADPOSE_DEP_LIBS} openheadpose)

  ADD_TEST(NAME ${g} COMMAND ${g})
  SET_TESTS_PROPERTIES(${g} PROPERTIES PASS_REGULAR_EXPRESSION "ok")
ENDFOREACH()
