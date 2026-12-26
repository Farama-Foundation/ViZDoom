/*
 Copyright (C) 2016 by Wojciech Jaśkowski, Michał Kempka, Grzegorz Runc, Jakub Toczek, Marek Wydmuch
 Copyright (C) 2017 - 2022 by Marek Wydmuch, Michał Kempka, Wojciech Jaśkowski, and the respective contributors
 Copyright (C) 2023 - 2024 by Marek Wydmuch, Michał Kempka, Wojciech Jaśkowski, and the respective contributors

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in
 all copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 THE SOFTWARE.
*/

#ifndef VIZDOOM_PATHHELPERS_H_
#define VIZDOOM_PATHHELPERS_H_

#include <string>

/* OSes */
#ifdef __linux__
#define OS_LINUX
#elif _WIN32
#define OS_WIN
#elif __APPLE__
#define OS_OSX
#endif

namespace vizdoom {

    std::string fileExtension(const std::string &filePath);

    bool hasExtension(const std::string &filePath);

    bool fileExists(const std::string &filePath);

    bool fileExistsAndCanBeRead(const std::string &filePath);

    std::string relativePath(const std::string &relativePath, const std::string &basePath = "");

    std::string checkFile(std::string filePath, const std::string &expectedExt = "");

    std::string prepareFilePathArg(std::string filePath);

    std::string prepareFilePathCmd(std::string filePath);

    std::string prepareExeFilePath(std::string filePath);

    std::string prepareWadFilePath(std::string filePath);

    std::string prepareLmpFilePath(std::string filePath);

    std::string getThisSharedObjectPath();
} // namespace vizdoom

#endif