#pragma once

#include <functional>
#include <memory>

namespace pathtracer::platform {

// A View menu of ticked Toggle HUD and Performance Monitor items, before the Window menu, once a Window exists; Cocoa main thread only.
class WindowMenu {
public:
    // Each item runs its toggle when chosen; the items have no key equivalents, so a key never toggles twice.
    WindowMenu(std::function<void()> toggleHud, std::function<void()> toggleMonitor);
    ~WindowMenu();
    WindowMenu(const WindowMenu&) = delete;
    WindowMenu& operator=(const WindowMenu&) = delete;
    WindowMenu(WindowMenu&&) = delete;
    WindowMenu& operator=(WindowMenu&&) = delete;

    // Once per frame: the ticks follow whichever path, menu or key, changed the state.
    void setTicks(bool hud, bool monitor);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace pathtracer::platform
