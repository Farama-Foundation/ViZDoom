#include "ViZDoom.h"
#include <exception>
#include <iostream>
#include <random>
#include <vector>
#include <chrono>
#include <thread>

using namespace std::chrono;
using namespace vizdoom;

// Rendering options:
ScreenResolution resolution = RES_320X240;
ScreenFormat screenFormat = CRCGCB;
bool depthBuffer = false;
bool labelsBuffer = false;
bool automapBuffer = false;
bool audioBuffer = false;
bool objectsInfo = false;
bool sectorsInfo = false;
int iterations = 10000;

int main() try {

    std::cout << "\n\nFPS TEST\n\n";

    DoomGame game;
    game.setViZDoomPath("../../bin/vizdoom");
    game.setDoomGamePath("../../bin/freedoom2.wad");

    game.loadConfig("../../scenarios/basic.cfg");

    game.setScreenResolution(resolution);
    game.setScreenFormat(screenFormat);
    game.setDepthBufferEnabled(depthBuffer);
    game.setLabelsBufferEnabled(labelsBuffer);
    game.setAutomapBufferEnabled(automapBuffer);
    game.setAudioBufferEnabled(audioBuffer);
    game.setObjectsInfoEnabled(objectsInfo);
    game.setSectorsInfoEnabled(sectorsInfo);

    game.setWindowVisible(false);

    std::vector<double> actions[3];
    actions[0] = {1, 0, 0};
    actions[1] = {0, 1, 0};
    actions[2] = {0, 0, 1};

    std::mt19937 rng(std::random_device{}());
    std::uniform_int_distribution<int> chooseAction(0, 2);

    game.init();

    std::cout << "Checking FPS with selected features. It may take some time. Be patient.\n";

    auto start = high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        if (game.isEpisodeFinished()) game.newEpisode();

        GameStatePtr state = game.getState();
        game.makeAction(actions[chooseAction(rng)]);
    }
    auto stop = high_resolution_clock::now();
    auto duration = duration_cast<milliseconds>(stop - start);

    game.close();

    std::cout << "Results:\n";
    std::cout << "Iterations: " << iterations << '\n';
    std::cout << "Duration: " << static_cast<double>(duration.count()) / 1000 << "s" << '\n';
    std::cout << "FPS: " << static_cast<double>(iterations) / duration.count() * 1000 << '\n';
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
