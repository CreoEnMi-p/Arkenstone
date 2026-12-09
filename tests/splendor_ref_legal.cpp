// Test-only adapter to Splendor-Ref's native legal move generator.
#include "game_logic.h"
#include <cstdlib>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    GameState state;
    initializeGame(state, std::strtoul(argv[1], nullptr, 10));
    for (std::string command; std::getline(std::cin, command);) {
        for (const auto& move : findAllValidMoves(state)) {
            std::cout << moveToString(move) << '\t';
        }
        std::cout << '\n';
        const auto parsed = parseMove(command, state.current_player);
        if (!parsed.second.valid || !validateMove(state, parsed.first).valid
            || !applyMove(state, parsed.first).valid) return 2;
    }
    return isGameOver(state) ? 0 : 3;
}
