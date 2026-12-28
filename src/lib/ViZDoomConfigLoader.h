/*
 Copyright (C) 2016 by Wojciech Jaśkowski, Michał Kempka, Grzegorz Runc, Jakub Toczek, Marek Wydmuch
 Copyright (C) 2017 - 2022 by Marek Wydmuch, Michał Kempka, Wojciech Jaśkowski, and the respective contributors
 Copyright (C) 2023 - 2026 by Marek Wydmuch, Farama Foundation, and the respective contributors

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

#ifndef VIZDOOM_CONFIGLOADER_H_
#define VIZDOOM_CONFIGLOADER_H_

#include "ViZDoomTypes.h"
#include "ViZDoomGame.h"

#include <string>

namespace vizdoom {

    class ConfigLoader {
    public:
        ConfigLoader(DoomGame *game);

        ~ConfigLoader();

        bool load(const std::string &filePath);

        bool set(const std::string &configStr);

    protected:
        /* Load config helpers */
        /*------------------------------------------------------------------------------------------------------------*/

        static bool stringToBool(const std::string &boolString);

        static int stringToInt(const std::string &str);

        static unsigned int stringToUint(const std::string &str);

        static ScreenResolution stringToResolution(const std::string &str);

        static ScreenFormat stringToFormat(const std::string &str);

        static SamplingRate stringToSamplingRate(const std::string &str);

        static Button stringToButton(const std::string &str);

        static GameVariable stringToGameVariable(const std::string &str);

        static bool parseListProperty(int &line_number, std::string &value, std::istream &input,
                                      std::vector<std::string> &output);

    private:
        bool parseConfig(std::istream &input, const std::string &sourceDesc, const std::string &configFilePath);

        DoomGame *game;
    };
} // namespace vizdoom

#endif
