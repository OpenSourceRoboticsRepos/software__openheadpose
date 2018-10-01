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

#include <tclap/CmdLine.h>

const std::string description = "Test TCLAP";

int main(int argc, char* argv[])
{
  std::string pwd;
  int seed = 10;
  std::vector<std::string> names;
  std::vector<std::string> options;
  bool gpu = false;
  try
    {
      TCLAP::CmdLine parser(description, ' ', "1", true);

      TCLAP::ValueArg<std::string> pwdA
        ("", "pwd", "Output directory to save",
         false, "/tmp", "string", parser);

      TCLAP::ValueArg<int> seedA
        ("", "seed", "Seed",
         false, seed, "int", parser);

      TCLAP::UnlabeledMultiArg<std::string> namesA
        ("names", "Input files",
         false, "string", parser);

      TCLAP::MultiArg<std::string> optionsA
        ("o", "option", "Some options",
         false, "string", parser);

      TCLAP::SwitchArg gpuA
        ("", "gpu", "Save features as .svm file", parser, gpu);

      // Parse the argv array
      parser.parse(argc, argv);

      pwd = pwdA.getValue();
      seed = seedA.getValue();
      names = namesA.getValue();
      options = optionsA.getValue();
      gpu = gpuA.getValue();

    }
  catch (TCLAP::ArgException &e)
    {
      std::cerr << "error: " << e.error()
                << " for arg " << e.argId() << std::endl;
      return 1;
    }

  std::cout << "pwd " << pwd << std::endl;
  std::cout << "seed " << seed << std::endl;

  std::cout << "gpu " << gpu << std::endl;

  for(size_t i=0 ; i<options.size() ; ++i)
    std::cout << "Option " << options[i] << std::endl;

  for(size_t i=0 ; i<names.size() ; ++i)
    std::cout << "File " << names[i] << std::endl;

  std::cout << "ok" << std::endl;

  return 0;

}
