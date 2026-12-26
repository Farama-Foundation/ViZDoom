/*
 Copyright (C) 2016 by Wojciech Jaśkowski, Michał Kempka, Grzegorz Runc, Jakub Toczek, Marek Wydmuch
 Copyright (C) 2017 - 2022 by Marek Wydmuch, Michał Kempka, Wojciech Jaśkowski, and the respective contributors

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

#ifndef VIZDOOM_UTILITIES_H_
#define VIZDOOM_UTILITIES_H_

#include "ViZDoomConsts.h"
#include "ViZDoomTypes.h"
#include <vector>
#include <string>

namespace vizdoom {


    /* Time helpers */
    /*----------------------------------------------------------------------------------------------------------------*/

    double doomTicsToMs(double tics, unsigned int ticrate = DEFAULT_TICRATE);
    double msToDoomTics(double ms, unsigned int ticrate = DEFAULT_TICRATE);
    double doomTicsToSec(double tics, unsigned int ticrate = DEFAULT_TICRATE);
    double secToDoomTics(double sec, unsigned int ticrate = DEFAULT_TICRATE);


    /* DoomFixed helpers */
    /*----------------------------------------------------------------------------------------------------------------*/

    template<typename T>
    inline T doomFixedToReal(int fixed){
        return static_cast<T>(fixed) / 65536.0;
    }
    template<typename T, typename U>
    inline T doomFixedToReal(U fixed){
        return static_cast<T>(fixed) / 65536.0;
    }
    float doomFixedToFloat(int doomFixed);
    float doomFixedToFloat(float doomFixed);
    double doomFixedToDouble(int doomFixed);
    double doomFixedToDouble(double doomFixed);


    /* Types helpers */
    /*----------------------------------------------------------------------------------------------------------------*/

    std::string modeToString(Mode mode);
    std::string screenToString(ScreenFormat screenFormat);
    std::string automapModeToString(AutomapMode mode);
    std::string gameVariableToString(GameVariable gameVariable);
    std::string buttonToString(Button button);

    bool isBinaryButton(Button button);
    bool isDeltaButton(Button button);

    /* Category helpers */
    /*----------------------------------------------------------------------------------------------------------------*/

    std::vector<std::string> getDefaultCategories();

}

#endif
