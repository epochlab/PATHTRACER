#include "pathtracer/platform/window_menu.h"

#import <AppKit/AppKit.h>

@interface PathtracerMenuTarget : NSObject
- (instancetype)initWithHud:(std::function<void()>)hud monitor:(std::function<void()>)monitor;
- (void)toggleHud:(id)sender;
- (void)toggleMonitor:(id)sender;
@end

@implementation PathtracerMenuTarget {
    std::function<void()> hud_;
    std::function<void()> monitor_;
}

- (instancetype)initWithHud:(std::function<void()>)hud monitor:(std::function<void()>)monitor {
    if ((self = [super init])) {
        hud_ = std::move(hud);
        monitor_ = std::move(monitor);
    }
    return self;
}

- (void)toggleHud:(id)sender {
    hud_();
}

- (void)toggleMonitor:(id)sender {
    monitor_();
}

@end

struct pathtracer::platform::WindowMenu::State {
    PathtracerMenuTarget* target = nil;
    NSMenuItem* view = nil;  // the View menu's own entry in the menu bar
    NSMenuItem* hud = nil;
    NSMenuItem* monitor = nil;
};

namespace pathtracer::platform {

namespace {

NSMenuItem* addItem(NSMenu* menu, NSString* title, SEL action, PathtracerMenuTarget* target) {
    NSMenuItem* item = [[NSMenuItem alloc] initWithTitle:title action:action keyEquivalent:@""];
    item.target = target;
    [menu addItem:item];
    return item;
}

}  // namespace

WindowMenu::WindowMenu(std::function<void()> toggleHud, std::function<void()> toggleMonitor) : state_(std::make_unique<State>()) {
    state_->target = [[PathtracerMenuTarget alloc] initWithHud:std::move(toggleHud) monitor:std::move(toggleMonitor)];
    NSMenu* menu = [[NSMenu alloc] initWithTitle:@"View"];
    state_->hud = addItem(menu, @"Toggle HUD", @selector(toggleHud:), state_->target);
    state_->monitor = addItem(menu, @"Performance Monitor", @selector(toggleMonitor:), state_->target);
    state_->view = [[NSMenuItem alloc] initWithTitle:@"View" action:nil keyEquivalent:@""];
    state_->view.submenu = menu;
    // Before GLFW's Window menu, where the macOS menu bar convention puts View; last when the app has none.
    NSMenu* bar = NSApp.mainMenu;
    const NSInteger window = NSApp.windowsMenu != nil ? [bar indexOfItemWithSubmenu:NSApp.windowsMenu] : -1;
    [bar insertItem:state_->view atIndex:window >= 0 ? window : bar.numberOfItems];
}

WindowMenu::~WindowMenu() {
    [NSApp.mainMenu removeItem:state_->view];
}

void WindowMenu::setTicks(bool hud, bool monitor) {
    state_->hud.state = hud ? NSControlStateValueOn : NSControlStateValueOff;
    state_->monitor.state = monitor ? NSControlStateValueOn : NSControlStateValueOff;
}

}  // namespace pathtracer::platform
